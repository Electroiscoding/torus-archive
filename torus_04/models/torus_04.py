import csv
import io
import json
import math
import os
import re
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw
from snac import SNAC
from transformers import SiglipVisionModel

from models.circ_flash_ipc import CircFlashIPCLM

BASE_VOCAB = 50304
SPECIAL_TOKENS = [
    "<|img_start|>", "<|img_end|>",
    "<|aud_start|>", "<|aud_end|>",
    "<|doc_start|>", "<|doc_end|>",
    "<|mode_text|>", "<|mode_annotate|>", "<|mode_audio|>", "<|mode_dual|>", "<|mode_doc|>",
    "<|box|>", "<|/box|>",
    "<|txt|>", "<|/txt|>",
    "<|pad|>",
]
SPECIAL_OFFSET = BASE_VOCAB  # 50304..50319
AUDIO_OFFSET = BASE_VOCAB + len(SPECIAL_TOKENS)  # 50320
SNAC_CODEBOOK_SIZE = 4096
SNAC_LEVELS = 3
TOTAL_VOCAB = AUDIO_OFFSET + SNAC_LEVELS * SNAC_CODEBOOK_SIZE  # 62608

SPECIAL_ID = {tok: SPECIAL_OFFSET + i for i, tok in enumerate(SPECIAL_TOKENS)}


class VisionProjector(nn.Module):
    def __init__(self, in_dim: int = 768, out_dim: int = 1536):
        super().__init__()
        self.fc1 = nn.Linear(in_dim, out_dim, bias=False)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(out_dim, out_dim, bias=False)
        self.norm = nn.LayerNorm(out_dim)

    def forward(self, x):
        return self.norm(self.fc2(self.act(self.fc1(x))))


class Torus04LM(nn.Module):
    """
    Torus 0.4 Unified Quad-Modal Model (~628M total params):
    - Vision/Doc encoder: SigLIP-Base-Patch16-384 (frozen or fine-tuned) + MLP projector
    - Audio codec: SNAC-24kHz RVQ (3 codebooks -> 12,288 discrete vocab tokens)
    - Circular Backbone: Torus 0.3/Stage-0 (500.4M GQA, 12x2 circular, 2048 ctx, early-exit)
    """
    def __init__(
        self,
        vision_model_name: str = "google/siglip-base-patch16-384",
        audio_model_name: str = "hubertsiuzdak/snac_24khz",
        init_backbone_ckpt: str | None = None,
    ):
        super().__init__()
        self.backbone = CircFlashIPCLM(vocab_size=TOTAL_VOCAB, d_model=1536, n_unique=10, n_loops=2, n_heads=24, d_ff=4096, max_seq_len=1024, gamma_x=0.90)
        self.vision_encoder = SiglipVisionModel.from_pretrained(vision_model_name)
        self.vision_proj = VisionProjector(in_dim=self.vision_encoder.config.hidden_size, out_dim=1536)
        self.audio_codec = SNAC.from_pretrained(audio_model_name)

        for p in self.audio_codec.parameters():
            p.requires_grad_(False)

        if init_backbone_ckpt:
            self.load_stage0_backbone(init_backbone_ckpt)

    def load_stage0_backbone(self, ckpt_path: str):
        raw = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        sd = raw["model_state_dict"] if "model_state_dict" in raw else raw
        clean = {k.replace("_orig_mod.", ""): v for k, v in sd.items()}
        own = self.backbone.state_dict()
        for k, v in clean.items():
            if k in ("tok_emb.weight", "lm_head.weight"):
                own["tok_emb.weight"][:BASE_VOCAB].copy_(v[:BASE_VOCAB])
                mean_vec = v[:BASE_VOCAB].float().mean(dim=0, keepdim=True).to(own["tok_emb.weight"].dtype)
                noise = torch.randn_like(own["tok_emb.weight"][BASE_VOCAB:]) * 0.01
                own["tok_emb.weight"][BASE_VOCAB:].copy_(mean_vec + noise)
            elif k in own:
                own[k].copy_(v)
        self.backbone.lm_head.weight = self.backbone.tok_emb.weight

    def encode_vision(self, pixel_values: torch.Tensor) -> torch.Tensor:
        out = self.vision_encoder(pixel_values=pixel_values)
        # Use 2x2 spatial pooling (576 -> 144 visual tokens) to keep 2048 context roomy for OCR/docs!
        feats = out.last_hidden_state  # (B, 576, 768)
        b, n, c = feats.shape
        g = int(math.isqrt(n))
        feats = feats.view(b, g // 2, 2, g // 2, 2, c).mean(dim=(2, 4)).reshape(b, (g // 2) ** 2, c)
        return self.vision_proj(feats)

    @torch.no_grad()
    def encode_audio(self, waveform_24k: torch.Tensor) -> list[int]:
        # waveform_24k: (1, 1, T) float32 on codec device
        codes = self.audio_codec.encode(waveform_24k)
        # codes: [c0 (1, F), c1 (1, 2F), c2 (1, 4F)]
        c0, c1, c2 = codes[0][0].tolist(), codes[1][0].tolist(), codes[2][0].tolist()
        toks = []
        for i in range(len(c0)):
            toks.append(AUDIO_OFFSET + c0[i])
            toks.append(AUDIO_OFFSET + SNAC_CODEBOOK_SIZE + c1[2 * i])
            toks.append(AUDIO_OFFSET + SNAC_CODEBOOK_SIZE + c1[2 * i + 1])
            for j in range(4):
                toks.append(AUDIO_OFFSET + 2 * SNAC_CODEBOOK_SIZE + c2[4 * i + j])
        return toks

    @torch.no_grad()
    def decode_audio(self, token_ids: list[int], device: str = "cuda") -> torch.Tensor:
        aud = [t - AUDIO_OFFSET for t in token_ids if AUDIO_OFFSET <= t < TOTAL_VOCAB]
        n_frames = len(aud) // 7
        if n_frames == 0:
            return torch.zeros(1, 1, 2400, device=device)
        c0, c1, c2 = [], [], []
        for f in range(n_frames):
            base = f * 7
            c0.append(max(0, min(SNAC_CODEBOOK_SIZE - 1, aud[base])))
            c1.append(max(0, min(SNAC_CODEBOOK_SIZE - 1, aud[base + 1] - SNAC_CODEBOOK_SIZE)))
            c1.append(max(0, min(SNAC_CODEBOOK_SIZE - 1, aud[base + 2] - SNAC_CODEBOOK_SIZE)))
            for j in range(4):
                c2.append(max(0, min(SNAC_CODEBOOK_SIZE - 1, aud[base + 3 + j] - 2 * SNAC_CODEBOOK_SIZE)))
        codes = [
            torch.tensor([c0], dtype=torch.long, device=device),
            torch.tensor([c1], dtype=torch.long, device=device),
            torch.tensor([c2], dtype=torch.long, device=device),
        ]
        return self.audio_codec.decode(codes)

    def forward(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        img_pos: torch.Tensor | None = None,
        targets: torch.Tensor | None = None,
        active_loops: int = 2,
    ):
        x = self.backbone.tok_emb(input_ids)
        if pixel_values is not None and img_pos is not None:
            vis = self.encode_vision(pixel_values).to(dtype=x.dtype)
            n_vis = vis.size(1)
            x = x.clone()
            for bi in range(x.size(0)):
                p0 = int(img_pos[bi].item())
                if p0 >= 0 and p0 + n_vis <= x.size(1):
                    x[bi, p0 : p0 + n_vis] = vis[bi]

        for lp in range(active_loops):
            for bi, blk in enumerate(self.backbone.blocks):
                x = blk(x, self.backbone.rope_cos, self.backbone.rope_sin) * self.backbone.loop_gates[lp, bi]
        x = self.backbone.norm_f(x)
        logits = self.backbone.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100) if targets is not None else None
        return logits, loss

    @torch.no_grad()
    def generate_multimodal(
        self,
        input_ids: torch.Tensor,
        pixel_values: torch.Tensor | None = None,
        img_pos: int = -1,
        max_new_tokens: int = 128,
        temperature: float = 0.55,
        top_k: int = 35,
        early_exit_conf: float = 0.35,
        eos_token_id: int = 50256,
    ):
        self.eval()
        idx = input_ids
        ee_cnt = 0
        gen_cnt = 0
        vis_feats = self.encode_vision(pixel_values) if pixel_values is not None else None
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.backbone.max_seq_len:]
            x = self.backbone.tok_emb(idx_cond)
            if vis_feats is not None and img_pos >= 0 and idx.size(1) - idx_cond.size(1) <= img_pos:
                rel = img_pos - (idx.size(1) - idx_cond.size(1))
                n_vis = min(vis_feats.size(1), x.size(1) - rel)
                if n_vis > 0:
                    x = x.clone()
                    x[:, rel : rel + n_vis] = vis_feats[:, :n_vis].to(dtype=x.dtype)

            h = x
            for bi, blk in enumerate(self.backbone.blocks):
                h = blk(h, self.backbone.rope_cos, self.backbone.rope_sin) * self.backbone.loop_gates[0, bi]

            exited = False
            if early_exit_conf > 0.0:
                l1 = self.backbone.lm_head(self.backbone.norm_f(h[:, -1:, :]))
                if F.softmax(l1.float(), dim=-1).max().item() >= early_exit_conf:
                    logits = l1[:, -1, :].float()
                    ee_cnt += 1
                    exited = True
            if not exited:
                for bi, blk in enumerate(self.backbone.blocks):
                    h = blk(h, self.backbone.rope_cos, self.backbone.rope_sin) * self.backbone.loop_gates[1, bi]
                logits = self.backbone.lm_head(self.backbone.norm_f(h[:, -1:, :]))[:, -1, :].float()

            if temperature <= 1e-5:
                next_tok = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k > 0:
                    v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                    logits[logits < v[:, [-1]]] = -float("inf")
                next_tok = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)

            gen_cnt += 1
            if next_tok.item() == eos_token_id:
                break
            idx = torch.cat((idx, next_tok), dim=1)
        return idx, ee_cnt, gen_cnt


def annotate_image(image: Image.Image, text_output: str) -> Image.Image:
    """Parse [box: x1, y1, x2, y2 | label] (0..1000 coords) and draw boxes onto image."""
    img = image.copy().convert("RGB")
    draw = ImageDraw.Draw(img)
    w, h = img.size
    for m in re.finditer(r"\[box:\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\|\s*([^\]]+)\]", text_output):
        x1, y1, x2, y2 = [int(m.group(i)) for i in range(1, 5)]
        label = m.group(5).strip()
        px1, py1, px2, py2 = x1 * w / 1000.0, y1 * h / 1000.0, x2 * w / 1000.0, y2 * h / 1000.0
        draw.rectangle([px1, py1, px2, py2], outline="#34D399", width=3)
        draw.text((px1 + 4, max(2, py1 - 12)), label, fill="#34D399")
    return img


def compile_doc(text_output: str, out_path: str) -> str:
    """Compile structured Markdown/JSON/CSV output into .pdf, .docx, or .csv."""
    ext = os.path.splitext(out_path)[1].lower()
    if ext == ".csv":
        with open(out_path, "w", newline="", encoding="utf-8") as f:
            f.write(text_output.strip() + "\n")
    elif ext == ".docx":
        import docx
        doc = docx.Document()
        for line in text_output.splitlines():
            if line.startswith("# "):
                doc.add_heading(line[2:].strip(), level=1)
            elif line.startswith("## "):
                doc.add_heading(line[3:].strip(), level=2)
            else:
                doc.add_paragraph(line)
        doc.save(out_path)
    elif ext == ".pdf":
        from reportlab.lib.pagesizes import letter
        from reportlab.pdfgen import canvas
        c = canvas.Canvas(out_path, pagesize=letter)
        y = 750
        for line in text_output.splitlines():
            c.drawString(50, y, line[:95])
            y -= 16
            if y < 50:
                c.showPage()
                y = 750
        c.save()
    return out_path
