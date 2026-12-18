---
license: apache-2.0
language:
- en
tags:
- torus
- circular-transformer
- early-exit
- gqa
- swiglu
- rocm
- mi300x
pipeline_tag: text-generation
---

![Torus 0.5](banner.jpg)

# Torus 0.5 (463.8M Circular Dense LM)

**Torus 0.5** is a `463.8M`-parameter weight-tied circular dense Transformer trained **from scratch on `20.0B` tokens** on a single AMD Instinct MI300X (`ROCm`).

Unlike Torus 0.3/0.4 (which used detached local-IPC updates), **Torus 0.5** is trained **100% end-to-end with full-gradient backpropagation**, isolating the core architectural thesis cleanly: **8 unique GQA + SwiGLU blocks looped 2x (`16` effective layers, `~848M` effective capacity) with Pass-1 confidence-gated early-exit**.

## Architecture & Training Summary
- **Unique Parameters:** `463,800,320` (`d_model=2048`, `n_unique=8`, `n_loops=2`, `16` effective layers, `n_heads=32`, `n_kv_heads=8`, `d_ff=5632`, `max_seq_len=1024`, `rope_theta=50000.0`)
- **Pretraining (`20.0B` tokens, `305,175` steps):** `75%` FineWeb-Edu, `15%` Cosmopedia-v2, `10%` CodeParrot
  - **Phase 1 (Loop 1, steps `1–45,776`):** `~129.3k tok/s`
  - **Phase 2 (Loop 2, steps `45,777–305,175`):** `~71.9k–73.4k tok/s`
  - **Best Validation Loss:** `2.8794` (`val_ppl 17.81` on internal `val.bin`)
- **SFT Polish:** `400` steps on `yahma/alpaca-cleaned` (`loss 1.9551 -> 1.5550`)
- **Checkpoints included:**
  - `model.safetensors`: `Torus 0.5 SFT` (`bf16`)
  - `torus_05_base.safetensors`: `Torus 0.5 Base` (`step 305,175`, `bf16`)

## Benchmarks (`lm-eval==0.4.13`)

| Model | WikiText PPL ↓ | LAMBADA Acc ↑ | ARC-Easy (acc / norm) ↑ | HellaSwag (acc / norm) ↑ | PIQA (acc / norm) ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Torus 0.1 (128M)** | `71.52` | `17.87%` | `48.61%` / `43.06%` | `27.75%` / `28.68%` | `60.94%` / `59.58%` |
| **Torus 0.2 (360M Base)** | `35.18` | `30.45%` | `58.42%` / `52.74%` | `33.35%` / `39.37%` | `66.65%` / `66.76%` |
| **Torus 0.3 (500M Base)** | `46.30` | `31.30%` | `42.26%` / `38.13%` | `27.55%` / `29.11%` | `59.19%` / `57.78%` |
| **Torus 0.4 (496M MM)** | `161.88` | `15.51%` | `46.84%` / `44.44%` | `31.76%` / `36.09%` | `61.15%` / `59.96%` |
| **GPT-2 Medium (355M)** | `27.07` | `41.45%` | `49.58%` / `43.35%` | `33.30%` / `39.32%` | `67.14%` / `66.16%` |
| **Torus 0.5 (464M Base)** | `35.43` | `29.90%` | `56.61%` / `50.34%` | `32.48%` / `38.25%` | `65.89%` / `66.16%` |
| **Torus 0.5 (464M SFT)** | `37.05` | `30.33%` | `55.01%` / `48.74%` | `33.13%` / `38.35%` | **`66.81%` / `66.81%`** |

![Torus Family Benchmarks](charts/torus_05_benchmarks.png)
![Torus Progression and WikiText Perplexity](charts/torus_05_wikitext_ppl.png)

## MI300X Inference & Early-Exit Telemetry (`amd-smi`)
- **Full Pass-2 (`16` effective layers):** `106.3 tok/s` (`9.41 ms/tok`), `261.5 W`
- **Pass-1 Early-Exit (`early_exit_conf=0.35`, `8` layers):** `186.6 tok/s` (`5.36 ms/tok`, **`1.76x` speedup**), `261.2 W`

![MI300X Early-Exit Telemetry](charts/torus_05_early_exit.png)

## Run in Google Colab / Anywhere (GPU or CPU)

```python
# !pip install -q torch safetensors tiktoken huggingface_hub
import importlib.util, torch, tiktoken
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file

repo_id = "Xerv-AI/Torus-0.5"
code_path = hf_hub_download(repo_id, "modeling_torus.py")
weights_path = hf_hub_download(repo_id, "model.safetensors")  # or "torus_05_base.safetensors"

spec = importlib.util.spec_from_file_location("modeling_torus", code_path)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)

device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.bfloat16 if device == "cuda" else torch.float32

model = mod.Torus05LM().to(device=device, dtype=dtype).eval()
model.load_state_dict(load_file(weights_path))

enc = tiktoken.get_encoding("gpt2")
prompt = "Explain why photosynthesis is essential for life on Earth:"
ids = torch.tensor([enc.encode(prompt)], dtype=torch.long, device=device)

out, early_exits, total = model.generate(
    ids, max_new_tokens=96, temperature=0.45, top_k=30, early_exit_conf=0.35
)
print(enc.decode(out[0].tolist()))
print(f"Early-exited tokens: {early_exits}/{total}")
```
