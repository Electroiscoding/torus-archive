import json
import math
import time
import numpy as np
import tiktoken
import torch
from datasets import load_dataset
from models.torus_03 import Torus03LM

torch.set_float32_matmul_precision("high")


def main():
    torch.manual_seed(42)
    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    ds = load_dataset("yahma/alpaca-cleaned", split="train")
    all_tokens = []
    for row in ds:
        instr, inp, out = row["instruction"].strip(), row["input"].strip(), row["output"].strip()
        text = f"{instr}\n{inp}\n\n{out}" if inp else f"{instr}\n\n{out}"
        toks = enc.encode_ordinary(text)
        toks.append(eot)
        all_tokens.extend(toks)
    arr = np.asarray(all_tokens, dtype=np.uint16)

    batch_size, seq_len = 32, 1024
    max_steps = 600
    lr = 2.5e-5
    min_lr = 2.5e-6
    rng = np.random.default_rng(42)
    max_start = len(arr) - seq_len - 1

    model = Torus03LM().to(device="cuda", dtype=torch.bfloat16)
    ckpt = torch.load("/root/ipc_lab/checkpoints_03/torus_03_step183105.pt", map_location="cpu", weights_only=False)
    sd = {k.replace("_orig_mod.", ""): v for k, v in ckpt["model_state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    for i in range(len(model.blocks)):
        model.blocks[i] = torch.compile(model.blocks[i], dynamic=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05)
    t0 = time.perf_counter()
    losses = {}
    for step in range(1, max_steps + 1):
        prog = step / max_steps
        cur_lr = min_lr + (lr - min_lr) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        ix = rng.integers(0, max_start, size=batch_size)
        x = torch.from_numpy(np.stack([arr[i : i + seq_len].astype(np.int64) for i in ix])).cuda()
        y = torch.from_numpy(np.stack([arr[i + 1 : i + 1 + seq_len].astype(np.int64) for i in ix])).cuda()
        loss = model.ipc_step(x, y, opt, active_loops=2)
        if step in (1, 150, 300, 450, 600):
            losses[str(step)] = round(float(loss), 4)
            print(f"Torus 0.3 SFT step {step:3d}/{max_steps} | loss={loss:.4f} | ({time.perf_counter()-t0:.1f}s)", flush=True)

    clean_sd = {k.replace("_orig_mod.", ""): v.detach().cpu() for k, v in model.state_dict().items()}
    out_path = "/root/ipc_lab/checkpoints_03/torus_03_sft.pt"
    torch.save({"model_state_dict": clean_sd, "step": max_steps, "losses": losses}, out_path)
    print(f"SAVED {out_path}", flush=True)

    model.eval()
    for p in [
        "Explain why the sky appears blue during the day.\n\n",
        "Write a Python function binary_search(arr, target) that returns the index of target in sorted arr or -1.\n\n",
        "What is symmetry in modern physics?\n\n",
    ]:
        ids = torch.tensor([enc.encode_ordinary(p)], dtype=torch.long, device="cuda")
        with torch.no_grad():
            out, ee, gen = model.generate(ids, max_new_tokens=64, temperature=0.55, top_k=35, rep_penalty=1.15, early_exit_conf=0.0)
        print(f"=== SFT SAMPLE ===\n{enc.decode(out[0].tolist())}\n", flush=True)


if __name__ == "__main__":
    main()
