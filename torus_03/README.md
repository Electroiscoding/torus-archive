---
license: apache-2.0
language:
- en
tags:
- torus
- circular-transformer
- ipc
- gqa
- early-exit
- pretraining
datasets:
- HuggingFaceFW/fineweb-edu
- wikimedia/wikipedia
- HuggingFaceTB/smollm-corpus
- codeparrot/codeparrot-clean
- manu/project_gutenberg
- yahma/alpaca-cleaned
---

# Torus 0.3 (500.4M · 12B Tokens)

![Torus 0.3 Banner](./charts/torus_banner.jpg)

**Torus 0.3** is a `500.4M`-parameter (`~910M` effective capacity) weight-tied circular language model pretrained from scratch on **`12.0B` mixed tokens** with a **`2048`-token context window**, **Grouped-Query Attention (GQA)**, **Progressive Circular Warmup**, and **detached local error updates (`ipc_step`, `γ_x = 0.90`)**.

---

## 1. Architecture & Pretraining

- **Unique Parameters:** `500,356,864`
- **Circular Structure:** `12` unique Transformer blocks × `2` circular loops = `24` effective layers (`d_model = 1792`, `n_heads = 28`, `n_kv_heads = 7` GQA, `d_ff = 4864` SwiGLU, `RMSNorm`, `RoPE θ = 50,000`, `max_seq_len = 2048`).
- **Learning Rule (`ipc_step`):** Block boundaries are detached (`h.detach().requires_grad_(True)`) and local damped error updates (`γ_x = 0.90`) are applied per block, preserving Pass-1 early-exit capability without separate auxiliary heads.
- **Progressive Circular Warmup:**
  - Steps `1 – 27,465` (`1.8B` tokens, ~15%): `active_loops = 1` (`~97,300 tok/s` on 1× AMD MI300X)
  - Steps `27,466 – 183,105` (`10.2B` tokens, ~85%): `active_loops = 2` (`~52,500 tok/s` on 1× AMD MI300X)
- **Dataset Mix (`12.0B` tokens, 12 shards):** `50%` FineWeb-Edu, `15%` Wikipedia (`20231101.en`), `15%` Cosmopedia-v2, `10%` CodeParrot-clean, `10%` Project Gutenberg (`en`).
- **SFT Polish:** `600` steps on `yahma/alpaca-cleaned` (`seq = 1024`, `batch = 32`, loss `2.6494 → 2.4214`).

---

## 2. Capability Benchmarks (`EleutherAI lm-eval==0.4.13`)

Evaluated on full official splits (`wikitext`, `lambada_openai`, `arc_easy`, `hellaswag`, `piqa`) against size- and token-matched baselines:

![lm-eval Benchmarks](./charts/chart_lm_eval.png)

| Model | Params | Train Tokens | WikiText Word PPL ↓ | WikiText BPB ↓ | LAMBADA Acc ↑ | ARC-Easy (`acc_norm`) ↑ | HellaSwag (`acc_norm`) ↑ | PIQA (`acc_norm`) ↑ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `Torus 0.1` (Base) | 128.6M | 1.05B | 71.52 | 1.1520 | 17.87% | 43.06% | 28.68% | 59.58% |
| `GPT-2 Small` | 124.4M | ~40B | 37.79 | 0.9799 | 30.80% | 39.90% | 31.23% | 62.73% |
| `Torus 0.2` (Base) | 360.4M | 7.21B | 35.18 | 0.9606 | 30.45% | **52.74%** | 39.37% | **66.76%** |
| `Torus 0.2` (SFT) | 360.4M | 7.21B + SFT | 37.17 | 0.9755 | 29.63% | 51.56% | **39.63%** | 66.21% |
| **`Torus 0.3` (Base)** | **500.4M** | **12.0B** | 46.30 | 1.0347 | 31.30% | 38.13% | 29.11% | 57.78% |
| **`Torus 0.3` (SFT)** | **500.4M** | **12.0B + SFT** | 47.74 | 1.0429 | **33.94%** | 38.22% | 29.36% | 58.11% |
| `Pythia-410M @ step4000` *(token-matched)* | 405.3M | ~8.4B | 39.92 | 0.9947 | 28.55% | 38.76% | 29.19% | 60.77% |
| `GPT-2 Medium` | 354.8M | ~40B | 27.07 | 0.8899 | 41.45% | 43.35% | 39.32% | 66.16% |
| `OPT-350M` | 331.2M | 180B | **25.48** | **0.8736** | **46.75%** | 40.28% | 36.83% | 64.04% |

### Honest Empirical Findings (`0.3` vs. `0.2`)
- **LAMBADA Gain (`33.94%`):** `Torus 0.3 (SFT)` sets a new high for the Torus family on `LAMBADA` (`33.94%` vs `30.45%` on `0.2` and `28.55%` on `Pythia-410M @ step4000`), reflecting stronger long-context narrative prediction from the `2048` window and multi-domain mix.
- **Where `0.2` Still Leads (`ARC-Easy`, `HellaSwag`, `PIQA`, `WikiText`):** Despite `500.4M` params and `12B` tokens, `Torus 0.3` trails `Torus 0.2` (`360.4M`, `7.21B` 100% FineWeb-Edu) on `ARC-Easy` (`38.22%` vs `52.74%`) and `WikiText` (`46.30` vs `35.18`). Two factors explain this:
  1. **Detached `ipc_step` Depth Limit:** Propagating damped local updates (`γ_x = 0.90`) across `12` detached circular blocks (vs `10` in `0.2`) plus spending the first `1.8B` tokens in `1`-loop warmup reduced multi-hop reasoning sharpness.
  2. **Curriculum Dilution:** Splitting `12B` tokens across 5 heterogeneous corpora (including `10%` 19th-century Gutenberg fiction and `10%` raw CodeParrot) left only `6.0B` FineWeb-Edu tokens compared to `7.21B` pure FineWeb-Edu in `0.2`.

---

## 3. Systems & Energy Benchmark (`MI300X amd-smi`, `batch_size = 1`)

![Inference Speed and Energy](./charts/chart_inference_energy.png)

| Model / Mode | Throughput (`batch=1`) ↑ | Mean Power | Energy / 1M Tok ↓ | Unbatched Cost (`$1.99/hr`, `bs=1`) | Early-Exit Rate |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Torus 0.3` Base (Full 24L) | 71.2 tok/s | 259.0 W | 3,635.2 kJ | $7.76 | 0.0% |
| **`Torus 0.3` Base (Early-Exit, `conf ≥ 0.35`)** | **83.0 tok/s** | 260.7 W | **3,139.2 kJ** | $6.66 | 31.6% |
| `Torus 0.3` SFT (Early-Exit, `conf ≥ 0.35`) | 82.7 tok/s | 257.6 W | 3,114.6 kJ | $6.68 | 36.7% |

---

## 4. Prompt Demos (Observed `Torus 0.3 SFT`, `early_exit_conf = 0.0`)

- **Narrative Continuation:**
  - *Prompt:* `At the edge of the quiet harbor, the old lighthouse`
  - *Output:* `At the edge of the quiet harbor, the old lighthouse stood out, its white walls gleaming in the sun. The place was very still. A soft breeze was blowing through the air, and the sea was smooth as a mirror. The old man sat on`
- **Physics Continuation:**
  - *Prompt:* `In modern physics, symmetry plays a fundamental role because`
  - *Output:* `In modern physics, symmetry plays a fundamental role because it enables the formation of small and symmetric bodies. This allows for the creation of symmetries that are stable and consistent. One example of symmetry is the C-equation, which is defined by the relation between the number`
- **Known Limitations (Science & Code):** On zero-shot factual QA and algorithmic Python, the `500M` `ipc_step` checkpoint remains prone to hallucination (e.g., conflating atmospheric CO₂ with photosynthesis, or returning `(arr[0], target)` instead of binary search). Treat `Torus 0.3` as a research artifact, not a production assistant.

---

## 5. Quickstart

```bash
git clone https://huggingface.co/Xerv-AI/Torus-0.3
cd Torus-0.3
pip install -r requirements.txt
python3 inference.py
```
