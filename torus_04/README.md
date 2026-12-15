---
license: apache-2.0
language:
- en
tags:
- torus
- multimodal
- circular-transformer
- siglip
- snac
- set-of-marks
- early-exit
datasets:
- detection-datasets/coco
- HuggingFaceM4/the_cauldron
- openslr/librispeech_asr
- yahma/alpaca-cleaned
---

# Torus 0.4 (495.9M · Quad-Modal Edge Preview)

![Torus 0.4 Banner](./charts/torus_banner.jpg)

**Torus 0.4** is a unified **495.9M-parameter** (`~1.03 GB` `BF16` single `model.safetensors`) quad-modal research model built on **Torus 0.2 (`360.4M`, `10×2` circular blocks, `1024` ctx)** + **`google/siglip-base-patch16-384`** (`2×2` pooled → `144` visual tokens) + **`hubertsiuzdak/snac_24khz`** (`3` RVQ codebooks → `12,288` discrete audio tokens) inside a single `62,608`-token vocabulary.

---

## 1. Modalities & Capabilities

- **Text + Mode Routing (`<|mode_text|>`, `<|mode_annotate|>`, `<|mode_audio|>`, `<|mode_dual|>`, `<|mode_doc|>`):** Supports Pass-1 confidence-gated early exit (`early_exit_conf=0.35`).
- **Visual Detection / Set-of-Marks (SoM):** Takes `384×384` images and outputs `[box: x1, y1, x2, y2 | label]` coordinates (`0..1000` normalized) drawn directly onto the input image via `annotate_image()` (does **not** synthesize new image pixels).
- **Document I/O (`<|mode_doc|>`):** Single-page OCR/Chart/Doc QA inside `1024` tokens, compiled into `.pdf`, `.docx`, or `.csv` via `compile_doc()`.
- **Acoustic I/O (`SNAC-24kHz`):** Generates real `24 kHz` speech waveforms (`mode_audio`) and simultaneous text+audio (`mode_dual`).

---

## 2. Training Summary (MI300X)

- **Dataset (`138,521` cached examples):** `35,000` COCO detection (`[box: ...]`), `33,521` `the_cauldron` (`DocVQA` / `OCRVQA` / `TextVQA`), `25,000` `LibriSpeech` `24 kHz` `SNAC` clips (`ASR` / `TTS` / `Dual`), `45,000` `Alpaca` text SFT.
- **Stage 1 Alignment (`3,000` steps):** Trained `vision_proj` + `tok_emb` + `norm_f` + `loop_gates` (`loss 4.54 → ema 4.40`).
- **Stage 2 Joint Quad-Modal Tuning (`25,000` steps, `~2.3h`):** Full-gradient backprop across `Torus 0.2` (`10×2` circular blocks) + `vision_proj` + `tok_emb` + top `4` `SigLIP` layers (`ema 4.20 → 3.15`).

---

## 3. Verified Evaluation Results

### A. Text & Reasoning (`lm-eval==0.4.13`)

![lm-eval Benchmarks](./charts/chart_lm_eval.png)

| Model | Params | `ARC-Easy` (`acc_norm`) ↑ | `HellaSwag` (`acc_norm`) ↑ | `PIQA` (`acc_norm`) ↑ | `LAMBADA` Acc ↑ | `WikiText` PPL ↓ |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Torus 0.1` (Base) | 128.6M | 43.06% | 28.68% | 59.58% | 17.87% | 71.52 |
| `GPT-2 Small` | 124.4M | 39.90% | 31.23% | 62.73% | 30.80% | 37.79 |
| `Torus 0.2` (Base) | 360.4M | **52.74%** | 39.37% | **66.76%** | 30.45% | **35.18** |
| `Torus 0.3` (SFT) | 500.4M | 38.22% | 29.36% | 58.11% | **33.94%** | 47.74 |
| **`Torus 0.4` (Quad-Modal)** | **495.9M** | **44.44%** | **36.09%** | **59.96%** | 15.51% | 161.88 |
| `Pythia-410M @ step4000` *(~8.4B)* | 405.3M | 38.76% | 29.19% | 60.77% | 28.55% | 39.92 |
| `GPT-2 Medium` *(~40B)* | 354.8M | 43.35% | **39.32%** | 66.16% | 41.45% | 27.07 |
| `OPT-350M` *(180B)* | 331.2M | 40.28% | 36.83% | 64.04% | **46.75%** | **25.48** |

*(Honest note: `Stage 2` trained strictly on masked prompt→answer multimodal pairs + discrete audio tokens without raw document continuation, which improved `ARC-Easy` & `HellaSwag` over `Torus 0.3` while degrading `WikiText` and `LAMBADA`.)*

### B. Multimodal Task Benchmarks (Unseen Splits)

- **Visual SoM Detection (`COCO val`, `60` images):** `100.0%` box parse rate, `0.2591` mean best IoU, `15.48%` Recall@0.5.
- **Document / Chart QA (`the_cauldron/chartqa` unseen, `60` pages):** `15.0%` relaxed exact-answer accuracy + verified `.pdf`, `.docx`, `.csv` export.
- **Audio (`LibriSpeech test-clean`, `30` clips):**
  - **TTS & Dual Mode:** Generates real non-silent `24 kHz` waveforms (`195–228` SNAC tokens, `rms = 0.0505–0.0540` Dual, `0.0114` TTS).
  - **ASR (`mean_wer = 1.5639`):** Limited by `25k` mixed audio clips (`~8k` ASR) in `25k` steps — outputs fluent English rather than exact verbatim transcription.

### C. Systems & Early-Exit Telemetry (`MI300X amd-smi`, `batch_size = 1`)

![Inference Speed and Energy](./charts/chart_inference_energy.png)

| Mode | Speed (`bs=1`) ↑ | Mean Power | Energy / 1M Tok ↓ | Early-Exit Rate |
| :--- | ---: | ---: | ---: | ---: |
| `Torus 0.4` (Full `20L`) | 112.5 tok/s | 266.7 W | 2,370.2 kJ | 0.0% |
| **`Torus 0.4` (Early-Exit `≥ 0.35`)** | **122.5 tok/s** | 259.9 W | **2,122.3 kJ (-10.5%)** | **25.78%** |

---

## 4. Quickstart

```bash
git clone https://huggingface.co/Xerv-AI/Torus-0.4
cd Torus-0.4
pip install -r requirements.txt
python3 inference.py
```
