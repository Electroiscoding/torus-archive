import json
import math
import os
import torch
import torch.nn as nn
import torch.nn.functional as F


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


def precompute_rope(dim: int, max_seq_len: int, theta: float = 10000.0, device: str = "cpu"):
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2, device=device).float() / dim))
    t = torch.arange(max_seq_len, device=device).float()
    freqs = torch.outer(t, freqs)
    return torch.cos(freqs), torch.sin(freqs)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    t = x.size(2)
    c = cos[:t].unsqueeze(0).unsqueeze(0)
    s = sin[:t].unsqueeze(0).unsqueeze(0)
    x1, x2 = x[..., ::2], x[..., 1::2]
    out1 = x1 * c - x2 * s
    out2 = x1 * s + x2 * c
    return torch.stack((out1, out2), dim=-1).flatten(-2)


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.proj._is_res_proj = True

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        b, t, c = x.shape
        qkv = self.qkv(x).view(b, t, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(b, t, c)
        return self.proj(out)


class SwiGLU(nn.Module):
    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.w12 = nn.Linear(d_model, 2 * d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d_model, bias=False)
        self.w3._is_res_proj = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(x1) * x2)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class CircFlashIPCLM(nn.Module):
    """
    Circular Flash Incremental Predictive Coding Language Model (CircFlash-iPC).
    - Weight-tied circular predictive coding recurrence (n_unique_blocks x n_loops).
    - Local per-block damped prediction-error updates (ipc_step) without global backprop.
    - Confidence-gated early-exit generation & online continual learning support.
    """

    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 1024,
        n_unique: int = 6,
        n_loops: int = 2,
        n_heads: int = 16,
        d_ff: int = 2816,
        max_seq_len: int = 512,
        gamma_x: float = 0.90,
    ):
        super().__init__()
        self.vocab_size = vocab_size
        self.max_seq_len = max_seq_len
        self.n_unique = n_unique
        self.n_loops = n_loops
        self.eff_layers = n_unique * n_loops
        self.gamma_x = gamma_x

        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff) for _ in range(n_unique)])
        self.loop_gates = nn.Parameter(torch.ones(n_loops, n_unique, d_model))
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(d_model // n_heads, max_seq_len, device="cpu")
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None, max_loops: int | None = None):
        loops = max_loops or self.n_loops
        x = self.tok_emb(idx)
        for lp in range(loops):
            for bi, blk in enumerate(self.blocks):
                x = blk(x, self.rope_cos, self.rope_sin) * self.loop_gates[lp, bi]
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def ipc_step(self, idx: torch.Tensor, targets: torch.Tensor, opt: torch.optim.Optimizer) -> float:
        """Single-pass local Incremental Predictive Coding update (no global backprop graph)."""
        device_type = idx.device.type
        amp_dtype = torch.bfloat16 if device_type == "cuda" else torch.float32
        with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
            emb_out = self.tok_emb(idx)

        block_ios = []
        h = emb_out
        for lp in range(self.n_loops):
            for bi, blk in enumerate(self.blocks):
                xl_in = h.detach().requires_grad_(True)
                with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
                    pred = blk(xl_in, self.rope_cos, self.rope_sin) * self.loop_gates[lp, bi]
                block_ios.append((lp, bi, xl_in, pred))
                h = pred

        xL_in = h.detach().requires_grad_(True)
        with torch.amp.autocast(device_type, dtype=amp_dtype, enabled=(device_type == "cuda")):
            logits = self.lm_head(self.norm_f(xL_in))
            ce_loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))

        head_params = list(self.norm_f.parameters()) + [self.lm_head.weight]
        grads = torch.autograd.grad(ce_loss, [xL_in] + head_params)
        e_cur = self.gamma_x * grads[0]
        for p, g in zip(head_params, grads[1:]):
            p.grad = g if p.grad is None else p.grad + g

        for lp, bi, xl_in, pred in reversed(block_ios):
            blk_params = list(self.blocks[bi].parameters()) + [self.loop_gates]
            l_grads = torch.autograd.grad(pred, [xl_in] + blk_params, grad_outputs=e_cur.to(pred.dtype))
            e_cur = self.gamma_x * l_grads[0]
            for p, g in zip(blk_params, l_grads[1:]):
                p.grad = g if p.grad is None else p.grad + g

        (g_emb,) = torch.autograd.grad(emb_out, [self.tok_emb.weight], grad_outputs=e_cur.to(emb_out.dtype))
        self.tok_emb.weight.grad = g_emb if self.tok_emb.weight.grad is None else self.tok_emb.weight.grad + g_emb

        torch.nn.utils.clip_grad_norm_(self.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        return float(ce_loss.item())

    @torch.no_grad()
    def generate(
        self,
        idx: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.55,
        top_k: int = 35,
        rep_penalty: float = 1.15,
        early_exit_conf: float = 0.0,
        eos_token_id: int | None = 50256,
    ):
        early_exits = 0
        generated = 0
        device_type = idx.device.type
        use_amp = device_type == "cuda"
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len :]
            with torch.amp.autocast(device_type, dtype=torch.bfloat16, enabled=use_amp):
                x = self.tok_emb(idx_cond)
                for bi, blk in enumerate(self.blocks):
                    x = blk(x, self.rope_cos, self.rope_sin) * self.loop_gates[0, bi]
                if early_exit_conf > 0.0:
                    logits_1 = self.lm_head(self.norm_f(x))[:, -1, :].float()
                    p1 = F.softmax(logits_1 / max(temperature, 1e-5), dim=-1)
                    if p1.max().item() >= early_exit_conf:
                        logits = logits_1
                        early_exits += 1
                    else:
                        for lp in range(1, self.n_loops):
                            for bi, blk in enumerate(self.blocks):
                                x = blk(x, self.rope_cos, self.rope_sin) * self.loop_gates[lp, bi]
                        logits = self.lm_head(self.norm_f(x))[:, -1, :].float()
                else:
                    for lp in range(1, self.n_loops):
                        for bi, blk in enumerate(self.blocks):
                            x = blk(x, self.rope_cos, self.rope_sin) * self.loop_gates[lp, bi]
                    logits = self.lm_head(self.norm_f(x))[:, -1, :].float()

            if rep_penalty != 1.0 and idx.size(1) > 1:
                recent = idx[0, -64:].unique()
                logits[0, recent] = torch.where(
                    logits[0, recent] > 0, logits[0, recent] / rep_penalty, logits[0, recent] * rep_penalty
                )
            logits = logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            probs = F.softmax(logits, dim=-1)
            next_tok = torch.multinomial(probs, num_samples=1)
            generated += 1
            if eos_token_id is not None and next_tok.item() == eos_token_id:
                break
            idx = torch.cat((idx, next_tok), dim=1)
        return idx, early_exits, generated

    @classmethod
    def from_pretrained(cls, repo_or_dir: str, device: str = "auto", dtype: torch.dtype = torch.bfloat16):
        from safetensors.torch import load_file
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        if os.path.isdir(repo_or_dir):
            cfg_path = os.path.join(repo_or_dir, "config.json")
            wt_path = os.path.join(repo_or_dir, "model.safetensors")
        else:
            from huggingface_hub import hf_hub_download
            cfg_path = hf_hub_download(repo_or_dir, "config.json")
            wt_path = hf_hub_download(repo_or_dir, "model.safetensors")
        with open(cfg_path) as f:
            cfg = json.load(f)
        model = cls(
            vocab_size=cfg["vocab_size"],
            d_model=cfg["d_model"],
            n_unique=cfg["n_unique_blocks"],
            n_loops=cfg["n_loops"],
            n_heads=cfg["n_heads"],
            d_ff=cfg["d_ff"],
            max_seq_len=cfg["max_seq_len"],
            gamma_x=cfg["gamma_x"],
        )
        state = load_file(wt_path)
        if "lm_head.weight" not in state and "tok_emb.weight" in state:
            state["lm_head.weight"] = state["tok_emb.weight"]
        model.load_state_dict(state, strict=True)
        return model.to(device=device, dtype=dtype if device == "cuda" else torch.float32)
