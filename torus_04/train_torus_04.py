import argparse
import json
import math
import os
import random
import time
import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from models.torus_04 import SPECIAL_ID, Torus04LM

torch.set_float32_matmul_precision("high")


class QuadModalDataset(Dataset):
    def __init__(self, data_dir: str, max_len: int = 1024):
        self.data_dir = data_dir
        self.max_len = max_len
        self.rows = []
        with open(os.path.join(data_dir, "train.jsonl"), "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.rows.append(json.loads(line))
        random.Random(42).shuffle(self.rows)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, idx):
        r = self.rows[idx]
        p_ids = r["prompt_ids"]
        a_ids = r["ans_ids"]
        full = (p_ids + a_ids)[: self.max_len + 1]
        if len(full) < 2:
            full = [SPECIAL_ID["<|pad|>"], 50256]
        inp = full[:-1]
        tgt = full[1:]
        prompt_cut = max(0, len(p_ids) - 1)
        tgt = [-100 if i < prompt_cut else t for i, t in enumerate(tgt)]

        has_img = r["img"] is not None and r["img_pos"] >= 0
        if has_img:
            img = Image.open(os.path.join(self.data_dir, r["img"])).convert("RGB")
            arr = (np.asarray(img, dtype=np.float32) / 127.5) - 1.0  # SigLIP [-1, 1]
            pv = torch.from_numpy(arr).permute(2, 0, 1)  # (3, 384, 384)
            img_pos = int(r["img_pos"])
        else:
            pv = torch.zeros(3, 384, 384, dtype=torch.float32)
            img_pos = -1

        return inp, tgt, pv, img_pos


def collate_fn(batch):
    max_l = max(len(b[0]) for b in batch)
    pad_id = SPECIAL_ID["<|pad|>"]
    bsz = len(batch)
    inps = torch.full((bsz, max_l), pad_id, dtype=torch.long)
    tgts = torch.full((bsz, max_l), -100, dtype=torch.long)
    pvs = torch.stack([b[2] for b in batch], dim=0)
    img_pos = torch.tensor([b[3] for b in batch], dtype=torch.long)
    for i, (inp, tgt, _, _) in enumerate(batch):
        inps[i, : len(inp)] = torch.tensor(inp, dtype=torch.long)
        tgts[i, : len(tgt)] = torch.tensor(tgt, dtype=torch.long)
    return inps, tgts, pvs, img_pos


def get_lr(step: int, max_steps: int, warmup_steps: int, max_lr: float, min_lr: float) -> float:
    if step <= warmup_steps:
        return max_lr * step / max(1, warmup_steps)
    if step >= max_steps:
        return min_lr
    ratio = (step - warmup_steps) / max(1, max_steps - warmup_steps)
    return min_lr + 0.5 * (1.0 + math.cos(math.pi * ratio)) * (max_lr - min_lr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", type=int, choices=[1, 2], required=True)
    args = ap.parse_args()

    data_dir = "/root/ipc_lab/data_04_mm"
    ckpt_dir = "/root/ipc_lab/checkpoints_04"
    os.makedirs(ckpt_dir, exist_ok=True)

    model = Torus04LM(
        init_backbone_ckpt="/root/ipc_lab/checkpoints_380m/circ_360m_final.pt" if args.stage == 1 else None
    ).to(device="cuda", dtype=torch.bfloat16)
    model.audio_codec = model.audio_codec.float()

    if args.stage == 2:
        s1 = torch.load(os.path.join(ckpt_dir, "stage1_final.pt"), map_location="cpu", weights_only=False)
        model.load_state_dict(s1["model_state_dict"], strict=True)
        print("Loaded stage1_final.pt for Stage 2", flush=True)

    # Freeze/unfreeze by stage
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.vision_proj.parameters():
        p.requires_grad_(True)
    for p in model.backbone.tok_emb.parameters():
        p.requires_grad_(True)
    for p in model.backbone.norm_f.parameters():
        p.requires_grad_(True)
    model.backbone.loop_gates.requires_grad_(True)

    if args.stage == 1:
        max_steps, warmup, max_lr, min_lr = 3000, 200, 2.0e-4, 2.0e-5
    else:
        max_steps, warmup, max_lr, min_lr = 25000, 500, 1.0e-4, 8.0e-6
        for p in model.backbone.blocks.parameters():
            p.requires_grad_(True)
        for name, p in model.vision_encoder.named_parameters():
            if any(f"layers.{i}." in name for i in (8, 9, 10, 11)):
                p.requires_grad_(True)

    trainable = [p for p in model.parameters() if p.requires_grad]
    print(f"Stage {args.stage} | trainable_params={sum(p.numel() for p in trainable):,} | max_steps={max_steps}", flush=True)

    opt = torch.optim.AdamW(trainable, lr=max_lr, betas=(0.9, 0.95), weight_decay=0.05)
    ds = QuadModalDataset(data_dir, max_len=1024)
    dl = DataLoader(ds, batch_size=16, shuffle=True, num_workers=4, pin_memory=True, collate_fn=collate_fn, drop_last=True)
    dl_iter = iter(dl)
    grad_accum = 2

    model.train()
    t0 = time.time()
    loss_ema = None
    for step in range(1, max_steps + 1):
        lr = get_lr(step, max_steps, warmup, max_lr, min_lr)
        for pg in opt.param_groups:
            pg["lr"] = lr

        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(grad_accum):
            try:
                inps, tgts, pvs, img_pos = next(dl_iter)
            except StopIteration:
                dl_iter = iter(dl)
                inps, tgts, pvs, img_pos = next(dl_iter)
            inps = inps.cuda(non_blocking=True)
            tgts = tgts.cuda(non_blocking=True)
            pvs = pvs.to(device="cuda", dtype=torch.bfloat16, non_blocking=True)
            img_pos = img_pos.cuda(non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                _, loss = model(inps, pixel_values=pvs, img_pos=img_pos, targets=tgts, active_loops=2)
                (loss / grad_accum).backward()
            step_loss += float(loss.item()) / grad_accum

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        opt.step()
        loss_ema = step_loss if loss_ema is None else 0.95 * loss_ema + 0.05 * step_loss

        if step == 1 or step % 50 == 0:
            elapsed_h = (time.time() - t0) / 3600.0
            eta_h = elapsed_h * (max_steps - step) / max(1, step)
            print(f"stage={args.stage} step {step}/{max_steps} | loss {step_loss:.4f} | ema {loss_ema:.4f} | lr {lr:.2e} | eta {eta_h:.1f}h", flush=True)

        if args.stage == 2 and step % 2500 == 0:
            cp = os.path.join(ckpt_dir, f"stage2_step{step}.pt")
            torch.save({"step": step, "model_state_dict": model.state_dict()}, cp)
            print(f"[ckpt] Saved {cp}", flush=True)

    final_name = f"stage{args.stage}_final.pt"
    out_p = os.path.join(ckpt_dir, final_name)
    torch.save({"step": max_steps, "model_state_dict": model.state_dict()}, out_p)
    print(f"SAVED {out_p}", flush=True)


if __name__ == "__main__":
    main()
