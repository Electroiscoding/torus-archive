---
language:
- en
license: apache-2.0
library_name: pytorch
tags:
- torus
- circular-predictive-coding
- predictive-coding
- language-model
- text-generation
- early-exit
- continual-learning
- mi300x
- rocm
datasets:
- HuggingFaceFW/fineweb-edu
- yahma/alpaca-cleaned
---

![Torus 0.2 Banner](./charts/torus_banner.jpg)

# Torus 0.2

**`360,445,440` unique parameters | `20` effective layers (`10 × 2` circular recurrence) | `7.21B` FineWeb-Edu tokens + Alpaca SFT**

`Torus 0.2` is the second-generation from-scratch language model by **Xerv AI**, scaling our circular recurrent Transformer + detached local `ipc_step` architecture from `Torus 0.1` (`128.6M`, `1.05B` tokens) to `360.4M` unique parameters (`d_model = 1536`, `24` heads, `d_ff = 4096`, `seq_len = 1024`) trained on `7.21 Billion` tokens of `HuggingFaceFW/fineweb-edu` (`sample-10BT`) on a single **AMD Instinct MI300X** (`25.02h`, `80,035.5 tok/s`).

All benchmarks below were executed on the exact same MI300X (`bfloat16`). Raw JSON logs are included in [`results/`](./results).

---

## 1. Primary Capability Benchmark (`EleutherAI lm-evaluation-harness`)

Evaluated on the full official test/validation splits using **EleutherAI `lm-eval==0.4.13`** (`wikitext` rolling log-likelihood, `lambada_openai` 5,153 samples, `arc_easy` 2,376 samples, `hellaswag` 10,042 samples, `piqa` 1,838 samples). Includes **size-matched (`124M–405M`)** and **token-matched (`Pythia-410M @ step4000`, `~8.4B` tokens)** comparisons:

![lm-eval Benchmarks](./charts/chart_lm_eval.png)

| Model | Params | Train Tokens | WikiText Word PPL ↓ | WikiText BPB ↓ | LAMBADA Acc ↑ | ARC-Easy (`acc_norm`) ↑ | HellaSwag (`acc_norm`) ↑ | PIQA (`acc_norm`) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Torus 0.1` (Base) | 128.6M | 1.05B | 71.52 | 1.1520 | 17.87% | 43.06% | 28.68% | 59.58% |
| `GPT-2 Small` | 124.4M | ~40B | 37.79 | 0.9799 | 30.80% | 39.90% | 31.23% | 62.73% |
| `Pythia-160M` | 162.3M | 300B | 59.75 | 1.1035 | 12.34% | 37.29% | 30.80% | 57.78% |
| **`Torus 0.2` (Base)** | **360.4M** | **7.21B** | 35.18 | 0.9606 | 30.45% | **52.74%** | 39.37% | 66.76% |
| **`Torus 0.2` (SFT)** | **360.4M** | **7.21B + SFT** | 37.17 | 0.9755 | 29.63% | 51.56% | **39.63%** | 66.21% |
| `Pythia-410M @ step4000` *(token-matched)* | 405.3M | ~8.4B | 39.92 | 0.9947 | 28.55% | 38.76% | 29.19% | 60.77% |
| `GPT-2 Medium` | 354.8M | ~40B | 27.07 | 0.8899 | 41.45% | 43.35% | 39.32% | 66.16% |
| `OPT-350M` | 331.2M | 180B | 25.48 | 0.8736 | 46.75% | 40.28% | 36.83% | 64.04% |
| `Pythia-410M` (Final) | 405.3M | 300B | **20.79** | **0.8187** | **47.29%** | 45.62% | **40.04%** | **66.81%** |

- **Token-matched win (`7.21B` vs `~8.4B`):** At comparable tokens, `Torus 0.2` beats `Pythia-410M @ step4000` across **every benchmark**: `WikiText` (`35.18` vs `39.92`), `LAMBADA` (`30.45%` vs `28.55%`), `ARC-Easy` (`52.74%` vs `38.76%`, `+13.98%`), `HellaSwag` (`39.37%` vs `29.19%`, `+10.18%`), and `PIQA` (`66.76%` vs `60.77%`, `+5.99%`).
- **vs. Full-Trained Legacy Models (`40B–300B` tokens):** `Torus 0.2` still beats `GPT-2 Medium`, `OPT-350M`, and `Pythia-410M` on **`ARC-Easy` (`52.74%`)**, beats `GPT-2 Medium` and `OPT-350M` on **`HellaSwag`** and **`PIQA`**, while `GPT-2 Medium`, `OPT-350M`, and `Pythia-410M` (`300B`) lead on Wikipedia perplexity and LAMBADA because `Torus 0.2` trained solely on FineWeb-Edu without Wikipedia or fiction books.
- **`Torus 0.1` (`128.6M`, `1.05B` tokens):** Beats `Pythia-160M` (`300B` tokens) on `LAMBADA`, `ARC-Easy`, and `PIQA`, and beats `GPT-2 Small` (`124M`) on `ARC-Easy` (`43.06%` vs `39.90%`).

---

## 2. Systems & Efficiency Benchmark (MI300X `amd-smi`, `batch_size = 1`)

Measured solo on MI300X (`bfloat16`) generating `256` tokens (`4` prompts × `64` tokens) with live socket power from `amd-smi metric -p`:

![Inference Speed and Energy](./charts/chart_inference_energy.png)

| Model / Mode | Throughput (`batch=1`) ↑ | Mean Power | Energy / 1M Tok ↓ | Unbatched Cost (`$1.99/hr`, `bs=1`) | Early-Exit Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Torus 0.1` (Full 12L) | 139.7 tok/s | 248.1 W | 1,775.8 kJ | $3.96 | 0.0% |
| `Torus 0.1` (Early-Exit, `conf ≥ 0.35`) | **182.1 tok/s** | 251.4 W | **1,380.4 kJ** | $3.04 | 51.6% |
| `GPT-2 Small` (12L) | 166.4 tok/s | 218.7 W | 1,314.8 kJ | $3.32 | 0.0% |
| `Pythia-160M` (12L) | **189.0 tok/s** | 220.7 W | **1,167.6 kJ** | $2.92 | 0.0% |
| `Torus 0.2` Base (Full 20L) | 96.8 tok/s | 285.6 W | 2,952.0 kJ | $5.71 | 0.0% |
| **`Torus 0.2` Base (Early-Exit, `conf ≥ 0.35`)** | **113.2 tok/s** | 288.8 W | **2,551.6 kJ** | $4.88 | 37.9% |
| `Torus 0.2` SFT (Early-Exit, `conf ≥ 0.35`) | 109.2 tok/s | 282.5 W | 2,587.5 kJ | $5.06 | 45.3% |
| `Pythia-410M @ step4000` (24L) | 107.2 tok/s | 231.3 W | 2,157.6 kJ | $5.16 | 0.0% |
| `GPT-2 Medium` (24L) | 100.3 tok/s | 231.7 W | 2,310.4 kJ | $5.51 | 0.0% |
| `OPT-350M` (24L) | **122.3 tok/s** | 233.3 W | **1,907.2 kJ** | $4.52 | 0.0% |
| `Pythia-410M` Final (24L) | 97.4 tok/s | 230.7 W | 2,367.8 kJ | $5.67 | 0.0% |

- **Early-Exit Accuracy Check (`LAMBADA`, 1,000 samples on `Torus 0.2 Base`):** Full 20-layer depth = **`29.8%`** vs. `early_exit_conf = 0.35` = **`26.3%`** (`20.9%` early-exit rate)—a transparent `-3.5%` accuracy trade-off for faster generation.
- **Note on Cost:** Dollar figures reflect unbatched `batch_size = 1` Python generation at `$1.990/hr`; batched serving reduces $/1M tokens proportionally.

---

## Pretraining & SFT Summary

- **Pretraining (`circ_360m_24h.json`):** `7,208,960,000` tokens in `90,072s` (`25.02h`), `val_loss: 11.1230 → 2.8738` (`val_ppl: 67,713.75 → 17.70`), `80,035.5 tok/s`, `749.09 W` mean, `9.36 kJ / 1M tok`, `125.81 GB` peak VRAM.
- **SFT Polish (`torus_02_sft.json`):** `600` steps on `yahma/alpaca-cleaned` (`seq = 1024`, `258.9s`), training loss `2.4470 → 1.5400`.

---

## Quickstart (Colab & Local)

```bash
pip install torch tiktoken safetensors huggingface_hub
```

```python
import os, sys, tiktoken, torch
from huggingface_hub import hf_hub_download

model_py = hf_hub_download("Xerv-AI/Torus-0.2", "modeling_torus.py")
sys.path.insert(0, os.path.dirname(model_py))
from modeling_torus import CircFlashIPCLM

model = CircFlashIPCLM.from_pretrained("Xerv-AI/Torus-0.2")
model.eval()
enc = tiktoken.get_encoding("gpt2")

prompt = "Explain why photosynthesis is essential for life on Earth:"
idx = torch.tensor([enc.encode_ordinary(prompt)], dtype=torch.long, device=next(model.parameters()).device)

out, ee, g = model.generate(idx, max_new_tokens=128, temperature=0.55, top_k=35, rep_penalty=1.15, early_exit_conf=0.0)
print(enc.decode(out[0].tolist()))
```
