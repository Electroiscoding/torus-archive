import argparse
import io
import json
import os
import time
import numpy as np
import soundfile as sf
import tiktoken
import torch
import torch.nn.functional as F
from datasets import Audio, load_dataset
from PIL import Image
from snac import SNAC

from models.torus_04 import AUDIO_OFFSET, SNAC_CODEBOOK_SIZE, SPECIAL_ID

OUT_DIR = "/root/ipc_lab/data_04_mm"
IMG_DIR = os.path.join(OUT_DIR, "images")
os.makedirs(IMG_DIR, exist_ok=True)


def encode_snac(codec: SNAC, wav_np: np.ndarray, sr: int, device: str = "cuda") -> list[int]:
    t = torch.from_numpy(wav_np).float()
    if t.ndim > 1:
        t = t.mean(dim=-1)
    if sr != 24000:
        t = F.interpolate(t.view(1, 1, -1), size=int(t.numel() * 24000 / sr), mode='linear', align_corners=False).view(-1)
    t = t[: 24000 * 6]  # cap at 6 seconds (~510 SNAC tokens) so it fits easily in 1024 ctx
    if t.numel() < 4800:
        return []
    with torch.no_grad():
        codes = codec.encode(t.view(1, 1, -1).to(device))
    c0, c1, c2 = codes[0][0].tolist(), codes[1][0].tolist(), codes[2][0].tolist()
    toks = []
    for i in range(len(c0)):
        toks.append(AUDIO_OFFSET + c0[i])
        toks.append(AUDIO_OFFSET + SNAC_CODEBOOK_SIZE + c1[2 * i])
        toks.append(AUDIO_OFFSET + SNAC_CODEBOOK_SIZE + c1[2 * i + 1])
        for j in range(4):
            toks.append(AUDIO_OFFSET + 2 * SNAC_CODEBOOK_SIZE + c2[4 * i + j])
    return toks


def save_img(pil_img: Image.Image, name: str) -> str:
    rel = os.path.join("images", name)
    pil_img.convert("RGB").resize((384, 384), Image.BICUBIC).save(os.path.join(OUT_DIR, rel), format="JPEG", quality=90)
    return rel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--coco_limit", type=int, default=35000)
    ap.add_argument("--doc_limit", type=int, default=35000)
    ap.add_argument("--audio_limit", type=int, default=25000)
    ap.add_argument("--text_limit", type=int, default=45000)
    args = ap.parse_args()

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token
    codec = SNAC.from_pretrained("hubertsiuzdak/snac_24khz").cuda().eval()
    manifest_path = os.path.join(OUT_DIR, "train.jsonl")
    t0 = time.time()
    records = 0

    with open(manifest_path, "w", encoding="utf-8") as mf:
        # 1. COCO Detection (Set-of-Marks / Bounding Boxes)
        coco = load_dataset("detection-datasets/coco", split="train", streaming=True)
        cat_names = coco.features["objects"]["category"].feature.names
        cnt = 0
        for row in coco:
            if cnt >= args.coco_limit:
                break
            objs = row["objects"]
            if not objs["bbox"]:
                continue
            w, h = float(row["width"]), float(row["height"])
            boxes = []
            for bb, cid in zip(objs["bbox"][:10], objs["category"][:10]):
                x, y, bw, bh = bb
                x1 = max(0, min(999, int(round(x / w * 1000))))
                y1 = max(0, min(999, int(round(y / h * 1000))))
                x2 = max(0, min(999, int(round((x + bw) / w * 1000))))
                y2 = max(0, min(999, int(round((y + bh) / h * 1000))))
                lbl = cat_names[cid] if 0 <= cid < len(cat_names) else str(cid)
                boxes.append(f"[box: {x1}, {y1}, {x2}, {y2} | {lbl}]")
            if not boxes:
                continue
            img_rel = save_img(row["image"], f"coco_{cnt:06d}.jpg")
            prompt_ids = [SPECIAL_ID["<|mode_annotate|>"], SPECIAL_ID["<|img_start|>"]] + [SPECIAL_ID["<|pad|>"]] * 144 + [SPECIAL_ID["<|img_end|>"]] + enc.encode_ordinary("\nDetect objects:\n")
            ans_ids = enc.encode_ordinary("\n".join(boxes)) + [eot]
            mf.write(json.dumps({"task": "som", "img": img_rel, "img_pos": 2, "prompt_ids": prompt_ids, "ans_ids": ans_ids}) + "\n")
            cnt += 1
            records += 1
            if cnt % 5000 == 0:
                print(f"[prep] coco={cnt} ({time.time()-t0:.1f}s)", flush=True)
        del coco
        print(f"[prep] coco DONE={cnt} ({time.time()-t0:.1f}s)", flush=True)

        # 2. Document / OCR / TextVQA (the_cauldron)
        per_sub = max(1, args.doc_limit // 3)
        for sub in ["docvqa", "ocrvqa", "textvqa"]:
            ds = load_dataset("HuggingFaceM4/the_cauldron", sub, split="train", streaming=True)
            sc = 0
            for row in ds:
                if sc >= per_sub:
                    break
                imgs = row.get("images") or []
                txts = row.get("texts") or []
                if not imgs or not txts:
                    continue
                img_rel = save_img(imgs[0], f"{sub}_{sc:06d}.jpg")
                qa = txts[0]
                q = str(qa.get("user", "")).strip()
                a = str(qa.get("assistant", "")).strip()
                if not q or not a:
                    continue
                mode_tok = SPECIAL_ID["<|mode_doc|>"] if sub in ("docvqa", "ocrvqa") else SPECIAL_ID["<|mode_text|>"]
                prompt_ids = [mode_tok, SPECIAL_ID["<|doc_start|>" if sub != "textvqa" else "<|img_start|>"]] + [SPECIAL_ID["<|pad|>"]] * 144 + [SPECIAL_ID["<|doc_end|>" if sub != "textvqa" else "<|img_end|>"]] + enc.encode_ordinary(f"\n{q}\n")
                ans_ids = enc.encode_ordinary(a) + [eot]
                mf.write(json.dumps({"task": sub, "img": img_rel, "img_pos": 2, "prompt_ids": prompt_ids, "ans_ids": ans_ids}) + "\n")
                sc += 1
                records += 1
                if sc % 4000 == 0:
                    print(f"[prep] {sub}={sc} ({time.time()-t0:.1f}s)", flush=True)
            del ds
            print(f"[prep] {sub} DONE={sc} ({time.time()-t0:.1f}s)", flush=True)

        # 3. Audio ASR + TTS + Dual (LibriSpeech)
        ls = load_dataset("openslr/librispeech_asr", "clean", split="train.100", streaming=True).cast_column("audio", Audio(decode=False))
        ac = 0
        for row in ls:
            if ac >= args.audio_limit:
                break
            wav, sr = sf.read(io.BytesIO(row["audio"]["bytes"]))
            aud_toks = encode_snac(codec, wav, sr)
            txt = row["text"].strip().capitalize()
            if not aud_toks or not txt:
                continue
            mode = ac % 3
            if mode == 0:  # ASR: Audio -> Text
                prompt_ids = [SPECIAL_ID["<|mode_text|>"], SPECIAL_ID["<|aud_start|>"]] + aud_toks + [SPECIAL_ID["<|aud_end|>"]] + enc.encode_ordinary("\nTranscribe audio:\n")
                ans_ids = enc.encode_ordinary(txt) + [eot]
                tname = "asr"
            elif mode == 1:  # TTS: Text -> Audio
                prompt_ids = [SPECIAL_ID["<|mode_audio|>"], SPECIAL_ID["<|txt|>"]] + enc.encode_ordinary(f"Speak: {txt}") + [SPECIAL_ID["<|/txt|>"], SPECIAL_ID["<|aud_start|>"]]
                ans_ids = aud_toks + [SPECIAL_ID["<|aud_end|>"], eot]
                tname = "tts"
            else:  # Dual: Prompt -> Text + Audio
                prompt_ids = [SPECIAL_ID["<|mode_dual|>"]] + enc.encode_ordinary(f"Say aloud: {txt}\n") + [SPECIAL_ID["<|txt|>"]]
                ans_ids = enc.encode_ordinary(txt) + [SPECIAL_ID["<|/txt|>"], SPECIAL_ID["<|aud_start|>"]] + aud_toks + [SPECIAL_ID["<|aud_end|>"], eot]
                tname = "dual"
            if len(prompt_ids) + len(ans_ids) <= 1024:
                mf.write(json.dumps({"task": tname, "img": None, "img_pos": -1, "prompt_ids": prompt_ids, "ans_ids": ans_ids}) + "\n")
                ac += 1
                records += 1
                if ac % 3000 == 0:
                    print(f"[prep] audio={ac} ({time.time()-t0:.1f}s)", flush=True)
        del ls
        print(f"[prep] audio DONE={ac} ({time.time()-t0:.1f}s)", flush=True)

        # 4. Text SFT (Alpaca)
        alp = load_dataset("yahma/alpaca-cleaned", split="train")
        tc = 0
        for row in alp:
            if tc >= args.text_limit:
                break
            instr, inp, out = row["instruction"].strip(), row["input"].strip(), row["output"].strip()
            q = f"{instr}\n{inp}" if inp else instr
            prompt_ids = [SPECIAL_ID["<|mode_text|>"]] + enc.encode_ordinary(f"{q}\n\n")
            ans_ids = enc.encode_ordinary(out) + [eot]
            if len(prompt_ids) + len(ans_ids) <= 1024:
                mf.write(json.dumps({"task": "text", "img": None, "img_pos": -1, "prompt_ids": prompt_ids, "ans_ids": ans_ids}) + "\n")
                tc += 1
                records += 1
        print(f"[prep] text DONE={tc} | TOTAL={records} ({time.time()-t0:.1f}s)", flush=True)

    os._exit(0)


if __name__ == "__main__":
    main()
