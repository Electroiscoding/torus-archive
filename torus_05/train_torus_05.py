import glob
import math
import os
import re
import time
import tiktoken
import torch

from dataset import MemmapBatcher
from models.torus_05 import Torus05LM

torch.set_float32_matmul_precision("high")


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step <= warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model: Torus05LM, val_batches, active_loops: int) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    for x, y in val_batches:
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y, active_loops=active_loops)
        total_loss += float(loss.item())
    model.train()
    mean_loss = total_loss / max(1, len(val_batches))
    return mean_loss, math.exp(min(mean_loss, 20.0))


def find_latest_checkpoint(ckpt_dir: str) -> str | None:
    paths = glob.glob(os.path.join(ckpt_dir, "torus_05_step*.pt"))
    if not paths:
        return None
    paths.sort(key=lambda p: int(re.search(r"step(\d+)\.pt$", p).group(1)))
    return paths[-1]


def main():
    device = "cuda"
    batch_size = 64
    seq_len = 1024
    tokens_per_step = batch_size * seq_len  # 65,536
    max_steps = 305175       # 20.0B tokens
    warmup_steps = 1500
    loop1_steps = 45776      # first 15% (3.0B tokens) at 1-loop (~135k tok/s)
    steps_per_shard = 15258  # ~1.0B tokens per shard
    num_shards = 20
    max_lr = 3.0e-4
    min_lr = 1.5e-5

    shard_dir = "/root/ipc_lab/data_05_20b"
    ckpt_dir = "/root/ipc_lab/checkpoints_05"
    val_path = "/root/ipc_lab/data/val.bin"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("/root/ipc_lab/results", exist_ok=True)

    model = Torus05LM().to(device=device, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Torus05LM initialized | params={n_params:,} | max_steps={max_steps:,} | loop1_steps={loop1_steps:,}", flush=True)

    for i in range(len(model.blocks)):
        model.blocks[i] = torch.compile(model.blocks[i], dynamic=False)
    print("Compiled all 8 unique Torus05 blocks", flush=True)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    opt = torch.optim.AdamW(
        [{"params": decay_params, "weight_decay": 0.1}, {"params": nodecay_params, "weight_decay": 0.0}],
        lr=max_lr, betas=(0.9, 0.95), eps=1e-8, fused=True,
    )

    start_step = 1
    best_val_loss = float("inf")
    latest = find_latest_checkpoint(ckpt_dir)
    if latest:
        ckpt = torch.load(latest, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        opt.load_state_dict(ckpt["optimizer_state_dict"])
        start_step = int(ckpt["step"]) + 1
        best_val_loss = float(ckpt.get("best_val_loss", float("inf")))
        print(f"Resumed from {latest} at step {start_step}", flush=True)

    val_loader = MemmapBatcher(val_path, batch_size=16, seq_len=seq_len, seed=123)
    val_batches = list(val_loader.val_batches(20, device=device))
    enc = tiktoken.get_encoding("gpt2")

    current_shard = -1
    train_loader = None
    t_win = time.time()
    win_tokens = 0

    for step in range(start_step, max_steps + 1):
        shard_idx = min(num_shards - 1, (step - 1) // steps_per_shard)
        if shard_idx != current_shard or train_loader is None:
            path = os.path.join(shard_dir, f"shard_{shard_idx}.bin")
            while not os.path.exists(path):
                print(f"Waiting for {path}...", flush=True)
                time.sleep(15)
            train_loader = MemmapBatcher(path, batch_size=batch_size, seq_len=seq_len, seed=42 + shard_idx)
            current_shard = shard_idx
            print(f"Switched to {path} at step {step}", flush=True)

        active_loops = 1 if step <= loop1_steps else 2
        if step == loop1_steps + 1:
            print(f"=== Progressive Warmup done at step {step}: switching active_loops 1 -> 2 ===", flush=True)
            t_win = time.time()
            win_tokens = 0

        lr = get_lr(step, max_steps, warmup_steps, max_lr, min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = train_loader.next_batch(device=device)
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            _, loss = model(x, y, active_loops=active_loops)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

        win_tokens += tokens_per_step
        if step == start_step or step % 50 == 0:
            now = time.time()
            dt = max(1e-6, now - t_win)
            tok_s = win_tokens / dt
            eta_h = (max_steps - step) * tokens_per_step / max(1.0, tok_s) / 3600.0
            lv = float(loss.item())
            print(
                f"step {step}/{max_steps} | loops {active_loops} | shard {shard_idx} | "
                f"loss {lv:.4f} | ppl {math.exp(min(lv, 20.0)):.2f} | lr {lr:.2e} | {tok_s:,.0f} tok/s | eta {eta_h:.1f}h",
                flush=True,
            )
            if dt > 30.0 or step == start_step:
                t_win = now
                win_tokens = 0

        if step == start_step or step % 1000 == 0:
            val_loss, val_ppl = evaluate(model, val_batches, active_loops=active_loops)
            print(f"[val] step {step} | loops {active_loops} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}", flush=True)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                clean_sd = {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in model.state_dict().items()}
                torch.save({"step": step, "best_val_loss": best_val_loss, "model_state_dict": clean_sd}, os.path.join(ckpt_dir, "torus_05_best.pt"))

        if step % 2000 == 0:
            model.eval()
            p_ids = torch.tensor([enc.encode("In modern physics, symmetry plays a fundamental role because")], dtype=torch.long, device=device)
            with torch.no_grad():
                out_ids, _, _ = model.generate(p_ids, max_new_tokens=48, temperature=0.55, top_k=35)
            model.train()
            print(f"[sample] {enc.decode(out_ids[0].tolist()).replace(chr(10), ' ')}", flush=True)

        if step % 10000 == 0 or step == max_steps:
            cp = os.path.join(ckpt_dir, f"torus_05_step{step}.pt")
            torch.save(
                {"step": step, "best_val_loss": best_val_loss, "model_state_dict": model.state_dict(), "optimizer_state_dict": opt.state_dict()},
                cp,
            )
            print(f"[ckpt] Saved {cp}", flush=True)


if __name__ == "__main__":
    main()
