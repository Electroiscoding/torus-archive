import json
import subprocess
import time
import torch
import torch.nn.functional as F
from datasets import load_dataset
import tiktoken
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import sys
sys.path.insert(0, '/root/ipc_lab')
from models.torus_05 import Torus05LM

def get_gpu_power():
    try:
        out = subprocess.check_output(['amd-smi', 'metric', '-p', '-u'], text=True)
        for line in out.splitlines():
            if 'SOCKET_POWER' in line:
                return float(line.split(':')[1].strip().split()[0])
    except Exception:
        pass
    return 0.0

def load_m(ckpt_path):
    m = Torus05LM().cuda()
    raw = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    sd = raw['model_state_dict'] if isinstance(raw, dict) and 'model_state_dict' in raw else raw
    m.load_state_dict({k.replace('_orig_mod.', ''): v for k, v in sd.items()}, strict=True)
    return m.to(dtype=torch.bfloat16).eval()

@torch.no_grad()
def bench_speed_and_power(m, enc, conf=0.0, n_tokens=128, n_runs=8):
    prompt = torch.tensor([enc.encode('In modern physics, symmetry plays a fundamental role because')], dtype=torch.long, device='cuda')
    # warmup
    m.generate(prompt, max_new_tokens=16, temperature=0.0, top_k=0, early_exit_conf=conf)
    torch.cuda.synchronize()
    powers = []
    ee_total, tok_total = 0, 0
    t0 = time.perf_counter()
    for i in range(n_runs):
        _, ee, tot = m.generate(prompt, max_new_tokens=n_tokens, temperature=0.0, top_k=0, early_exit_conf=conf)
        ee_total += ee
        tok_total += tot
        if i % 2 == 0:
            powers.append(get_gpu_power())
    torch.cuda.synchronize()
    dt = time.perf_counter() - t0
    return {
        'tok_per_s': round(tok_total / dt, 1),
        'ms_per_tok': round(1000.0 * dt / tok_total, 2),
        'early_exit_pct': round(100.0 * ee_total / max(tok_total, 1), 1),
        'avg_power_w': round(sum(powers) / max(len(powers), 1), 1),
    }

@torch.no_grad()
def eval_ee_lambada(m, enc, rows, conf=0.35):
    correct, ee_cnt, tot_cnt = 0, 0, 0
    for r in rows:
        parts = r['text'].strip().rsplit(' ', 1)
        if len(parts) != 2:
            continue
        c_ids = enc.encode_ordinary(parts[0])
        t_ids = enc.encode_ordinary(' ' + parts[1])
        if not t_ids:
            continue
        if len(c_ids) + len(t_ids) > m.max_seq_len:
            c_ids = c_ids[-(m.max_seq_len - len(t_ids)):]
        cur = torch.tensor([c_ids], dtype=torch.long, device='cuda')
        ok = True
        for tid in t_ids:
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                x = m.tok_emb(cur)
                for bi, blk in enumerate(m.blocks):
                    x = blk(x, m.rope_cos, m.rope_sin) * m.loop_gates[0, bi]
                l1 = m.lm_head(m.norm_f(x))[:, -1, :].float()
                tot_cnt += 1
                if F.softmax(l1, dim=-1).max().item() >= conf:
                    logits = l1
                    ee_cnt += 1
                else:
                    for lp in range(1, m.n_loops):
                        for bi, blk in enumerate(m.blocks):
                            x = blk(x, m.rope_cos, m.rope_sin) * m.loop_gates[lp, bi]
                    logits = m.lm_head(m.norm_f(x))[:, -1, :].float()
            pred = int(logits.argmax(dim=-1).item())
            if pred != tid:
                ok = False
                break
            cur = torch.cat([cur, torch.tensor([[pred]], device='cuda')], dim=1)
        if ok:
            correct += 1
    return round(100.0 * correct / len(rows), 2), round(100.0 * ee_cnt / max(tot_cnt, 1), 1)

def main():
    enc = tiktoken.get_encoding('gpt2')
    m = load_m('/root/ipc_lab/checkpoints_05/torus_05_step305175.pt')
    print('Benchmarking Full Pass-2 vs Early-Exit (conf=0.35)...', flush=True)
    full_stats = bench_speed_and_power(m, enc, conf=0.0)
    ee_stats = bench_speed_and_power(m, enc, conf=0.35)
    lambada_rows = list(load_dataset('EleutherAI/lambada_openai', split='test').select(range(1000)))
    ee_acc, ee_rate = eval_ee_lambada(m, enc, lambada_rows, conf=0.35)
    telem = {
        'full_pass2': full_stats,
        'early_exit_035': ee_stats,
        'lambada_1000_ee_acc_pct': ee_acc,
        'lambada_1000_ee_rate_pct': ee_rate,
    }
    with open('/root/ipc_lab/results/telemetry_05.json', 'w') as f:
        json.dump(telem, f, indent=2)
    print(json.dumps(telem, indent=2), flush=True)

    # Charts (excluding SmolLM2-360M, Pythia-410M Final 300B, and 7B+ monsters)
    with open('/root/ipc_lab/results/lm_eval_results.json') as f:
        prev = json.load(f)
    with open('/root/ipc_lab/results/lm_eval_05.json') as f:
        cur = json.load(f)

    models = [
        ('Torus 0.1\n(128M)', prev['Torus 0.1 (128M)']),
        ('Torus 0.2\n(360M Base)', prev['Torus 0.2 (360M Base)']),
        ('GPT-2 Med\n(355M)', prev['GPT-2 Medium (355M)']),
        ('Torus 0.5\n(464M Base)', cur['Torus 0.5 (464M Base)']),
        ('Torus 0.5\n(464M SFT)', cur['Torus 0.5 (464M SFT)']),
    ]

    # Chart 1: Benchmark Accuracy Comparison
    fig, ax = plt.subplots(figsize=(10, 5.5), dpi=160)
    fig.patch.set_facecolor('#0b0f17')
    ax.set_facecolor('#111827')
    x = np.arange(len(models))
    w = 0.20
    arc = [m[1]['arc_easy']['acc,none'] * 100 for m in models]
    hs = [m[1]['hellaswag']['acc_norm,none'] * 100 for m in models]
    piqa = [m[1]['piqa']['acc_norm,none'] * 100 for m in models]
    lam = [m[1]['lambada_openai']['acc,none'] * 100 for m in models]
    bars = [
        ax.bar(x - 1.5*w, arc, w, label='ARC-Easy (acc)', color='#38bdf8'),
        ax.bar(x - 0.5*w, hs, w, label='HellaSwag (acc_norm)', color='#818cf8'),
        ax.bar(x + 0.5*w, piqa, w, label='PIQA (acc_norm)', color='#34d399'),
        ax.bar(x + 1.5*w, lam, w, label='LAMBADA (acc)', color='#fbbf24'),
    ]
    for bgrp in bars:
        for b in bgrp:
            h = b.get_height()
            ax.text(b.get_x() + b.get_width()/2, h + 0.8, f'{h:.1f}', ha='center', va='bottom', color='#e5e7eb', fontsize=7.5)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], color='#e5e7eb', fontsize=9.5)
    ax.set_ylabel('Accuracy (%)', color='#e5e7eb')
    ax.set_ylim(0, 80)
    ax.set_title('Torus 0.5 vs Torus Family & GPT-2 Medium (lm-eval 0.4.13)', color='#f9fafb', fontsize=12, fontweight='bold', pad=12)
    ax.tick_params(colors='#9ca3af')
    ax.grid(axis='y', color='#1f2937', linestyle='--', alpha=0.7)
    ax.legend(facecolor='#111827', edgecolor='#374151', labelcolor='#e5e7eb', fontsize=8.5)
    plt.tight_layout()
    plt.savefig('/root/ipc_lab/results/torus_05_benchmarks.png', dpi=160)
    plt.close()

    # Chart 2: WikiText & LAMBADA Perplexity (Lower is Better)
    fig, ax = plt.subplots(figsize=(9, 4.8), dpi=160)
    fig.patch.set_facecolor('#0b0f17')
    ax.set_facecolor('#111827')
    wt = [m[1]['wikitext']['word_perplexity,none'] for m in models]
    b = ax.bar(x, wt, 0.52, color=['#64748b', '#38bdf8', '#94a3b8', '#22d3ee', '#34d399'])
    for bar in b:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 1.0, f'{h:.2f}', ha='center', va='bottom', color='#f9fafb', fontsize=9)
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], color='#e5e7eb', fontsize=9.5)
    ax.set_ylabel('Word Perplexity (lower is better)', color='#e5e7eb')
    ax.set_ylim(0, max(wt) * 1.15)
    ax.set_title('WikiText Word Perplexity Comparison', color='#f9fafb', fontsize=12, fontweight='bold', pad=12)
    ax.tick_params(colors='#9ca3af')
    ax.grid(axis='y', color='#1f2937', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig('/root/ipc_lab/results/torus_05_wikitext_ppl.png', dpi=160)
    plt.close()
    print('Charts saved!', flush=True)

if __name__ == '__main__':
    main()
