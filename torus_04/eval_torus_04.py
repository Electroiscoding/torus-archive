import io
import json
import os
import re
import time
import numpy as np
import soundfile as sf
import tiktoken
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from PIL import Image
from tqdm import tqdm
import lm_eval
from lm_eval.api.model import TemplateLM
from lm_eval.api.registry import register_model

from models.torus_04 import AUDIO_OFFSET, BASE_VOCAB, SPECIAL_ID, TOTAL_VOCAB, Torus04LM, annotate_image, compile_doc
from telemetry import PowerMonitor

torch.set_float32_matmul_precision("high")
OUT_DIR = "/root/ipc_lab/results/torus04_eval"
os.makedirs(OUT_DIR, exist_ok=True)


def iou(b1, b2):
    x1, y1 = max(b1[0], b2[0]), max(b1[1], b2[1])
    x2, y2 = min(b1[2], b2[2]), min(b1[3], b2[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    a1 = max(0, b1[2] - b1[0]) * max(0, b1[3] - b1[1])
    a2 = max(0, b2[2] - b2[0]) * max(0, b2[3] - b2[1])
    return inter / max(1e-6, a1 + a2 - inter)


def wer(ref: str, hyp: str) -> float:
    r = re.sub(r"[^a-z0-9 ]+", "", ref.lower()).split()
    h = re.sub(r"[^a-z0-9 ]+", "", hyp.lower()).split()
    if not r:
        return 0.0 if not h else 1.0
    dp = np.zeros((len(r) + 1, len(h) + 1), dtype=np.int32)
    for i in range(len(r) + 1):
        dp[i, 0] = i
    for j in range(len(h) + 1):
        dp[0, j] = j
    for i in range(1, len(r) + 1):
        for j in range(1, len(h) + 1):
            cost = 0 if r[i - 1] == h[j - 1] else 1
            dp[i, j] = min(dp[i - 1, j] + 1, dp[i, j - 1] + 1, dp[i - 1, j - 1] + cost)
    return float(dp[len(r), len(h)]) / len(r)


@register_model("torus04")
class Torus04EvalLM(TemplateLM):
    def __init__(self, model: Torus04LM, batch_size: int = 32, **kwargs):
        super().__init__()
        self.model = model
        self.enc = tiktoken.get_encoding("gpt2")
        self._batch_size = int(batch_size)

    @property
    def eot_token_id(self):
        return self.enc.eot_token

    @property
    def max_length(self):
        return 1024

    @property
    def max_gen_toks(self):
        return 128

    @property
    def batch_size(self):
        return self._batch_size

    @property
    def device(self):
        return torch.device("cuda")

    def tok_encode(self, string: str, **kwargs):
        return self.enc.encode_ordinary(string)

    def tok_decode(self, tokens, skip_special_tokens=True):
        return self.enc.decode([t for t in tokens if t < BASE_VOCAB])

    def _loglikelihood_tokens(self, requests, disable_tqdm=False):
        indexed = list(enumerate(requests))
        indexed.sort(key=lambda x: len(x[1][1]) + len(x[1][2]))
        results = [None] * len(requests)
        for start in tqdm(range(0, len(indexed), self._batch_size), disable=disable_tqdm):
            batch = indexed[start : start + self._batch_size]
            seqs, cont_lens, max_l = [], [], 0
            for _, (_, ctx_enc, cont_enc) in batch:
                inp = (ctx_enc + cont_enc)[-(self.max_length + 1) :][:-1]
                if not inp:
                    inp = [self.eot_token_id]
                seqs.append((inp, cont_enc))
                cont_lens.append(min(len(cont_enc), len(inp)))
                max_l = max(max_l, len(inp))
            inps = torch.full((len(batch), max_l), self.eot_token_id, dtype=torch.long, device="cuda")
            for bi, (inp, _) in enumerate(seqs):
                inps[bi, : len(inp)] = torch.tensor(inp, dtype=torch.long, device="cuda")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = self.model(inps, active_loops=2)
                logits = logits[:, :, :BASE_VOCAB]
            for bi, ((orig_idx, _), (inp, cont_enc), clen) in enumerate(zip(batch, seqs, cont_lens)):
                sl = len(inp)
                lp = F.log_softmax(logits[bi, sl - clen : sl, :].float(), dim=-1)
                ct = torch.tensor(cont_enc[-clen:], dtype=torch.long, device="cuda")
                tok_lps = lp.gather(1, ct.unsqueeze(1)).squeeze(1)
                greedy = bool((lp.argmax(dim=-1) == ct).all().item())
                results[orig_idx] = (float(tok_lps.sum().item()), greedy)
        return results

    def loglikelihood_rolling(self, requests, disable_tqdm=False):
        res = []
        for req in tqdm(requests, disable=disable_tqdm):
            (string,) = req.args
            windows = list(
                map(
                    lm_eval.utils.make_disjoint_window,
                    lm_eval.utils.get_rolling_token_windows(
                        token_list=self.tok_encode(string),
                        prefix_token=self.eot_token_id,
                        max_seq_len=self.max_length,
                        context_len=1,
                    ),
                )
            )
            total_ll = 0.0
            for prefix, pred in windows:
                full = prefix + pred
                inps = torch.tensor([full[:-1]], dtype=torch.long, device="cuda")
                targets = torch.tensor(full[1:], dtype=torch.long, device="cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = self.model(inps, active_loops=2)
                    lp = F.log_softmax(logits[0, :, :BASE_VOCAB].float(), dim=-1)
                n_pred = len(pred)
                tok_lps = lp[-n_pred:].gather(1, targets[-n_pred:].unsqueeze(1)).squeeze(1)
                total_ll += float(tok_lps.sum().item())
            res.append(total_ll)
        return res

    def generate_until(self, requests, disable_tqdm=False):
        return [""] * len(requests)


def prep_pv(img: Image.Image) -> torch.Tensor:
    arr = (np.asarray(img.convert("RGB").resize((384, 384), Image.BICUBIC), dtype=np.float32) / 127.5) - 1.0
    return torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0).to(device="cuda", dtype=torch.bfloat16)


def main():
    enc = tiktoken.get_encoding("gpt2")
    model = Torus04LM().to(device="cuda", dtype=torch.bfloat16)
    model.audio_codec = model.audio_codec.float()
    ckpt = torch.load("/root/ipc_lab/checkpoints_04/stage2_final.pt", map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=True)
    model.eval()
    report = {}

    # 1. Text lm-eval
    print("=== 1. lm-eval==0.4.13 ===", flush=True)
    lm_obj = Torus04EvalLM(model, batch_size=32)
    lm_res = lm_eval.simple_evaluate(model=lm_obj, tasks=["wikitext", "lambada_openai", "arc_easy", "hellaswag", "piqa"], batch_size=32, device="cuda")
    report["lm_eval"] = lm_res["results"]

    # 2. SoM Detection (COCO val2017, 60 images)
    print("=== 2. COCO val SoM Detection ===", flush=True)
    coco_val = load_dataset("detection-datasets/coco", split="val", streaming=True)
    cat_names = coco_val.features["objects"]["category"].feature.names
    parsed_cnt, iou_list, rec_hits, rec_total = 0, [], 0, 0
    som_samples = []
    for idx_i, row in enumerate(coco_val):
        if idx_i >= 60:
            break
        objs = row["objects"]
        if not objs["bbox"]:
            continue
        w, h = float(row["width"]), float(row["height"])
        gt_boxes = []
        for bb, cid in zip(objs["bbox"][:10], objs["category"][:10]):
            x, y, bw, bh = bb
            gt_boxes.append(([x / w * 1000, y / h * 1000, (x + bw) / w * 1000, (y + bh) / h * 1000], cat_names[cid]))
        pv = prep_pv(row["image"])
        p_ids = [SPECIAL_ID["<|mode_annotate|>"], SPECIAL_ID["<|img_start|>"]] + [SPECIAL_ID["<|pad|>"]] * 144 + [SPECIAL_ID["<|img_end|>"]] + enc.encode_ordinary("\nDetect objects:\n")
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
        out, _, _ = model.generate_multimodal(inp, pixel_values=pv, img_pos=2, max_new_tokens=96, temperature=0.0, early_exit_conf=0.0)
        txt = enc.decode([t for t in out[0, len(p_ids):].tolist() if t < BASE_VOCAB])
        preds = []
        for m in re.finditer(r"\[box:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\|\s*([^\]]+)\]", txt):
            preds.append(([int(m.group(k)) for k in range(1, 5)], m.group(5).strip()))
        if preds:
            parsed_cnt += 1
        for gb, _ in gt_boxes:
            rec_total += 1
            best_i = max([iou(gb, pb) for pb, _ in preds], default=0.0)
            iou_list.append(best_i)
            if best_i >= 0.5:
                rec_hits += 1
        if len(som_samples) < 3 and preds:
            ann = annotate_image(row["image"], txt)
            sp = os.path.join(OUT_DIR, f"som_sample_{len(som_samples)}.jpg")
            ann.save(sp)
            som_samples.append({"img": sp, "pred": txt})
    del coco_val
    report["som"] = {
        "images": 60,
        "parse_rate_pct": round(100.0 * parsed_cnt / 60, 2),
        "mean_best_iou": round(float(np.mean(iou_list)) if iou_list else 0.0, 4),
        "recall_at_0_5_pct": round(100.0 * rec_hits / max(1, rec_total), 2),
        "samples": som_samples,
    }

    # 3. Document OCR / DocVQA (60 unseen val pages) + PDF/DOCX/CSV compile
    print("=== 3. DocVQA / OCR + Doc Compile ===", flush=True)
    doc_ds = load_dataset("HuggingFaceM4/the_cauldron", "docvqa", split="train", streaming=True).skip(10200)
    doc_hits, doc_n = 0, 0
    doc_samples = []
    for row in doc_ds:
        if doc_n >= 60:
            break
        imgs, txts = row.get("images") or [], row.get("texts") or []
        if not imgs or not txts:
            continue
        q = str(txts[0].get("user", "")).strip()
        a = str(txts[0].get("assistant", "")).strip()
        if not q or not a:
            continue
        pv = prep_pv(imgs[0])
        p_ids = [SPECIAL_ID["<|mode_doc|>"], SPECIAL_ID["<|doc_start|>"]] + [SPECIAL_ID["<|pad|>"]] * 144 + [SPECIAL_ID["<|doc_end|>"]] + enc.encode_ordinary(f"\n{q}\n")
        inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
        out, _, _ = model.generate_multimodal(inp, pixel_values=pv, img_pos=2, max_new_tokens=48, temperature=0.0, early_exit_conf=0.0)
        pred = enc.decode([t for t in out[0, len(p_ids):].tolist() if t < BASE_VOCAB]).strip()
        if a.lower() in pred.lower() or pred.lower() in a.lower():
            doc_hits += 1
        doc_n += 1
        if len(doc_samples) < 3:
            doc_samples.append({"q": q, "gt": a, "pred": pred})
    del doc_ds
    compile_doc("# Document Report\n" + "\n".join([f"- Q: {s['q']} -> {s['pred']}" for s in doc_samples]), os.path.join(OUT_DIR, "doc_out.pdf"))
    compile_doc("# Document Report\n" + "\n".join([f"- Q: {s['q']} -> {s['pred']}" for s in doc_samples]), os.path.join(OUT_DIR, "doc_out.docx"))
    compile_doc("question,pred\n" + "\n".join([f"\"{s['q']}\",\"{s['pred']}\"" for s in doc_samples]), os.path.join(OUT_DIR, "doc_out.csv"))
    report["doc"] = {"samples": doc_n, "relaxed_acc_pct": round(100.0 * doc_hits / max(1, doc_n), 2), "examples": doc_samples}

    # 4. Audio ASR + TTS + Dual (LibriSpeech test-clean)
    print("=== 4. Audio ASR / TTS / Dual ===", flush=True)
    ls_test = load_dataset("openslr/librispeech_asr", "clean", split="test", streaming=True).cast_column("audio", Audio(decode=False))
    wers, asr_samples = [], []
    tts_rms, dual_samples = [], []
    for idx_a, row in enumerate(ls_test):
        if idx_a >= 30:
            break
        wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
        t = torch.from_numpy(wav).float()
        if sr != 24000:
            t = F.interpolate(t.view(1, 1, -1), size=int(t.numel() * 24000 / sr), mode="linear", align_corners=False).view(-1)
        t = t[: 24000 * 6]
        aud_toks = model.encode_audio(t.view(1, 1, -1).cuda())
        gt_txt = row["text"].strip().capitalize()
        p_ids = [SPECIAL_ID["<|mode_text|>"], SPECIAL_ID["<|aud_start|>"]] + aud_toks + [SPECIAL_ID["<|aud_end|>"]] + enc.encode_ordinary("\nTranscribe audio:\n")
        if len(p_ids) < 900:
            inp = torch.tensor([p_ids], dtype=torch.long, device="cuda")
            out, _, _ = model.generate_multimodal(inp, max_new_tokens=64, temperature=0.0, early_exit_conf=0.0)
            hyp = enc.decode([tk for tk in out[0, len(p_ids):].tolist() if tk < BASE_VOCAB]).strip()
            wers.append(wer(gt_txt, hyp))
            if len(asr_samples) < 3:
                asr_samples.append({"gt": gt_txt, "pred": hyp})
        if idx_a < 3:
            # TTS check
            tts_p = [SPECIAL_ID["<|mode_audio|>"], SPECIAL_ID["<|txt|>"]] + enc.encode_ordinary(f"Speak: {gt_txt}") + [SPECIAL_ID["<|/txt|>"], SPECIAL_ID["<|aud_start|>"]]
            out_t, _, _ = model.generate_multimodal(torch.tensor([tts_p], dtype=torch.long, device="cuda"), max_new_tokens=210, temperature=0.6, top_k=35, early_exit_conf=0.0, eos_token_id=SPECIAL_ID["<|aud_end|>"])
            gen_aud = out_t[0, len(tts_p):].tolist()
            w_gen = model.decode_audio(gen_aud, device="cuda").squeeze().cpu().numpy()
            sf.write(os.path.join(OUT_DIR, f"tts_{idx_a}.wav"), w_gen, 24000)
            tts_rms.append(float(np.sqrt(np.mean(w_gen**2))))
            # Dual check
            dual_p = [SPECIAL_ID["<|mode_dual|>"]] + enc.encode_ordinary(f"Say aloud: {gt_txt}\n") + [SPECIAL_ID["<|txt|>"]]
            out_d, _, _ = model.generate_multimodal(torch.tensor([dual_p], dtype=torch.long, device="cuda"), max_new_tokens=240, temperature=0.55, top_k=35, early_exit_conf=0.0, eos_token_id=SPECIAL_ID["<|aud_end|>"])
            d_toks = out_d[0, len(dual_p):].tolist()
            d_txt = enc.decode([tk for tk in d_toks if tk < BASE_VOCAB])
            d_wav = model.decode_audio(d_toks, device="cuda").squeeze().cpu().numpy()
            sf.write(os.path.join(OUT_DIR, f"dual_{idx_a}.wav"), d_wav, 24000)
            dual_samples.append({"txt": d_txt, "audio_toks": sum(1 for tk in d_toks if AUDIO_OFFSET <= tk < TOTAL_VOCAB), "rms": round(float(np.sqrt(np.mean(d_wav**2))), 4)})
    del ls_test
    report["audio"] = {
        "asr_clips": len(wers),
        "mean_wer": round(float(np.mean(wers)) if wers else 1.0, 4),
        "asr_samples": asr_samples,
        "tts_mean_rms": round(float(np.mean(tts_rms)) if tts_rms else 0.0, 4),
        "dual_samples": dual_samples,
    }

    # 5. Systems & Early-Exit Efficiency (batch_size=1)
    print("=== 5. MI300X Systems & Early-Exit ===", flush=True)
    sys_res = []
    prompts = ["Explain why photosynthesis is important:", "Summarize how solar panels work:", "Write a short paragraph on ocean currents:", "Describe the structure of an atom:"]
    for label, ee_c in [("Torus 0.4 (Full 20L)", 0.0), ("Torus 0.4 (Early-Exit, conf >= 0.35)", 0.35)]:
        tot_g, tot_ee = 0, 0
        with PowerMonitor(interval_s=0.1) as pm:
            for p in prompts:
                inp = torch.tensor([[SPECIAL_ID["<|mode_text|>"]] + enc.encode_ordinary(p)], dtype=torch.long, device="cuda")
                _, ee, gn = model.generate_multimodal(inp, max_new_tokens=64, temperature=0.55, top_k=35, early_exit_conf=ee_c)
                tot_ee += ee
                tot_g += gn
            torch.cuda.synchronize()
        sm = pm.summary(tot_g)
        sm["label"] = label
        sm["early_exit_rate_pct"] = round(100.0 * tot_ee / max(1, tot_g), 2)
        sys_res.append(sm)
    report["systems"] = sys_res

    with open("/root/ipc_lab/results/eval_04_all.json", "w") as f:
        json.dump(report, f, indent=2)
    print("=== EVAL_04_ALL_DONE ===", flush=True)
    os._exit(0)


if __name__ == "__main__":
    main()
