import glob
import math
import os
import re
import time
import tiktoken
import torch

from dataset import MemmapBatcher
from models.torus_03 import Torus03LM

torch.set_float32_matmul_precision("high")


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step <= warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return min_lr + coeff * (max_lr - min_lr)


@torch.no_grad()
def evaluate(model: Torus03LM, val_batches, active_loops: int) -> tuple[float, float]:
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
    paths = glob.glob(os.path.join(ckpt_dir, "torus_03_step*.pt"))
    if not paths:
        return None
    def step_num(p: str) -> int:
        m = re.search(r"step(\d+)\.pt$", p)
        return int(m.group(1)) if m else -1
    paths.sort(key=step_num)
    return paths[-1]


def main():
    device = "cuda"
    batch_size = 32
    seq_len = 2048
    tokens_per_step = batch_size * seq_len
    max_steps = 183105
    warmup_steps = 1000
    loop1_steps = 27465
    steps_per_shard = 15258
    num_shards = 12
    max_lr = 2.5e-4
    min_lr = 1.5e-5

    shard_dir = "/root/ipc_lab/data_12b"
    ckpt_dir = "/root/ipc_lab/checkpoints_03"
    val_path = "/root/ipc_lab/data/val.bin"
    os.makedirs(ckpt_dir, exist_ok=True)
    os.makedirs("/root/ipc_lab/results", exist_ok=True)

    model = Torus03LM().to(device=device, dtype=torch.bfloat16)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Torus03LM initialized | params={n_params:,} | max_steps={max_steps:,} | loop1_steps={loop1_steps:,}", flush=True)

    for i in range(len(model.blocks)):
        model.blocks[i] = torch.compile(model.blocks[i], dynamic=False)
    print("Compiled all 12 unique Torus03 blocks", flush=True)

    decay_params = [p for p in model.parameters() if p.requires_grad and p.ndim >= 2]
    nodecay_params = [p for p in model.parameters() if p.requires_grad and p.ndim < 2]
    optim_groups = [
        {"params": decay_params, "weight_decay": 0.1},
        {"params": nodecay_params, "weight_decay": 0.0},
    ]
    try:
        opt = torch.optim.AdamW(optim_groups, lr=max_lr, betas=(0.9, 0.95), eps=1e-8, fused=True)
    except Exception:
        opt = torch.optim.AdamW(optim_groups, lr=max_lr, betas=(0.9, 0.95), eps=1e-8)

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

    val_loader = MemmapBatcher(val_path, batch_size=8, seq_len=seq_len, seed=123)
    val_batches = list(val_loader.val_batches(20, device=device))
    enc = tiktoken.get_encoding("gpt2")

    current_shard = -1
    train_loader = None

    def load_shard(shard_idx: int) -> MemmapBatcher:
        path = os.path.join(shard_dir, f"shard_{shard_idx}.bin")
        while not os.path.exists(path):
            print(f"Waiting for {path}...", flush=True)
            time.sleep(15)
        return MemmapBatcher(path, batch_size=batch_size, seq_len=seq_len, seed=42 + shard_idx)

    t_win = time.time()
    win_tokens = 0

    for step in range(start_step, max_steps + 1):
        shard_idx = min(num_shards - 1, (step - 1) // steps_per_shard)
        if shard_idx != current_shard or train_loader is None:
            train_loader = load_shard(shard_idx)
            current_shard = shard_idx
            print(f"Switched to shard_{shard_idx}.bin at step {step}", flush=True)

        active_loops = 1 if step <= loop1_steps else 2
        if step == loop1_steps + 1:
            print(f"=== Progressive Circular Warmup complete at step {step}: switching active_loops 1 -> 2 ===", flush=True)
            t_win = time.time()
            win_tokens = 0

        lr = get_lr(step, max_steps, warmup_steps, max_lr, min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        x, y = train_loader.next_batch(device=device)
        loss_val = model.ipc_step(x, y, opt, active_loops=active_loops)
        win_tokens += tokens_per_step

        if step == start_step or step % 25 == 0:
            now = time.time()
            dt = max(1e-6, now - t_win)
            tok_s = win_tokens / dt
            rem_tokens = (max_steps - step) * tokens_per_step
            eta_h = rem_tokens / max(1.0, tok_s) / 3600.0
            print(
                f"step {step}/{max_steps} | loops {active_loops} | shard {shard_idx} | "
                f"loss {loss_val:.4f} | lr {lr:.2e} | {tok_s:,.0f} tok/s | eta {eta_h:.1f}h",
                flush=True,
            )
            if dt > 30.0 or step == start_step:
                t_win = now
                win_tokens = 0

        if step == start_step or step % 500 == 0:
            val_loss, val_ppl = evaluate(model, val_batches, active_loops=active_loops)
            print(f"[val] step {step} | loops {active_loops} | val_loss {val_loss:.4f} | val_ppl {val_ppl:.2f}", flush=True)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                torch.save(
                    {
                        "step": step,
                        "best_val_loss": best_val_loss,
                        "model_state_dict": model.state_dict(),
                    },
                    os.path.join(ckpt_dir, "torus_03_best.pt"),
                )

        if step % 2000 == 0:
            model.eval()
            prompt_ids = torch.tensor([enc.encode("In modern physics, symmetry plays a fundamental role because")], dtype=torch.long, device=device)
            with torch.no_grad():
                out_ids, _, _ = model.generate(prompt_ids, max_new_tokens=64, temperature=0.6, top_k=40)
            model.train()
            text = enc.decode(out_ids[0].tolist()).replace("\n", " ")
            print(f"[sample] {text}", flush=True)

        if step % 5000 == 0 or step == max_steps:
            ckpt_path = os.path.join(ckpt_dir, f"torus_03_step{step}.pt")
            torch.save(
                {
                    "step": step,
                    "best_val_loss": best_val_loss,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": opt.state_dict(),
                },
                ckpt_path,
            )
            print(f"[ckpt] Saved {ckpt_path}", flush=True)


if __name__ == "__main__":
    main()
