import json
import math
import time
import numpy as np
import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset
import sys
sys.path.insert(0, '/root/ipc_lab')
from models.torus_05 import Torus05LM

torch.set_float32_matmul_precision('high')

@torch.no_grad()
def sample_text(model, enc, prompt, max_new_tokens=128, temperature=0.45, top_k=30, rep_penalty=1.15):
    model.eval()
    idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device='cuda')
    eot = enc.eot_token
    for _ in range(max_new_tokens):
        idx_cond = idx[:, -model.max_seq_len:]
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            logits, _ = model(idx_cond)
        logits = logits[:, -1, :].float()
        if rep_penalty != 1.0 and idx.size(1) > 1:
            recent = idx[0, -64:].unique()
            logits[0, recent] = torch.where(logits[0, recent] > 0, logits[0, recent] / rep_penalty, logits[0, recent] * rep_penalty)
        logits = logits / max(temperature, 1e-5)
        if top_k > 0:
            v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
            logits[logits < v[:, [-1]]] = -float('inf')
        probs = F.softmax(logits, dim=-1)
        next_tok = torch.multinomial(probs, num_samples=1)
        if next_tok.item() == eot:
            break
        idx = torch.cat((idx, next_tok), dim=1)
    model.train()
    return enc.decode(idx[0].tolist())

def main():
    torch.manual_seed(42)
    enc = tiktoken.get_encoding('gpt2')
    eot = enc.eot_token

    ds = load_dataset('yahma/alpaca-cleaned', split='train')
    all_tokens = []
    for row in ds:
        instr, inp, out = row['instruction'].strip(), row['input'].strip(), row['output'].strip()
        text = f'{instr}\n{inp}\n\n{out}' if inp else f'{instr}\n\n{out}'
        toks = enc.encode_ordinary(text)
        toks.append(eot)
        all_tokens.extend(toks)
    arr = np.asarray(all_tokens, dtype=np.uint16)

    batch_size, seq_len = 32, 1024
    max_steps = 400
    lr = 2e-5
    rng = np.random.default_rng(42)
    max_start = len(arr) - seq_len - 1

    model = Torus05LM().cuda()
    raw = torch.load('/root/ipc_lab/checkpoints_05/torus_05_step305175.pt', map_location='cpu', weights_only=False)
    sd = raw['model_state_dict'] if 'model_state_dict' in raw else raw
    clean_sd = {k.replace('_orig_mod.', ''): v for k, v in sd.items()}
    model.load_state_dict(clean_sd, strict=True)
    for i in range(len(model.blocks)):
        model.blocks[i] = torch.compile(model.blocks[i], dynamic=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.05, fused=True)
    t0 = time.perf_counter()
    for step in range(1, max_steps + 1):
        prog = step / max_steps
        cur_lr = 2e-6 + (lr - 2e-6) * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg['lr'] = cur_lr
        ix = rng.integers(0, max_start, size=batch_size)
        x = torch.from_numpy(np.stack([arr[i:i+seq_len].astype(np.int64) for i in ix])).cuda()
        y = torch.from_numpy(np.stack([arr[i+1:i+1+seq_len].astype(np.int64) for i in ix])).cuda()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            _, loss = model(x, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step in (1, 100, 200, 300, 400):
            print(f'Torus 0.5 SFT step {step:3d}/{max_steps} | loss={loss.item():.4f} | ({time.perf_counter()-t0:.1f}s)', flush=True)

    clean_out = {k.replace('_orig_mod.', ''): v.detach().cpu() for k, v in model.state_dict().items()}
    torch.save(clean_out, '/root/ipc_lab/checkpoints_05/torus_05_sft.pt')
    print('Saved /root/ipc_lab/checkpoints_05/torus_05_sft.pt', flush=True)

    prompts = [
        'Explain why photosynthesis is essential for life on Earth:',
        'What is the capital of France, and what language is spoken there?',
        'If Alice has 3 apples and gives 1 to Bob, how many apples does Alice have?',
        'Write a Python function is_prime(n) that returns True if n is prime:',
        'The main difference between RAM and a hard drive is that'
    ]
    samples = []
    for p in prompts:
        out = sample_text(model, enc, p)
        samples.append({'prompt': p, 'output': out})
        print(f'\n[Prompt] {p}\n-> {out}', flush=True)

    with open('/root/ipc_lab/results/torus_05_sft.json', 'w') as f:
        json.dump({'sft_steps': max_steps, 'sft_tokens': len(arr), 'samples': samples}, f, indent=2)

if __name__ == '__main__':
    main()
