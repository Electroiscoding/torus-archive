import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.transformer import RMSNorm, SwiGLU, precompute_rope, apply_rope


class GQACausalAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int):
        super().__init__()
        assert d_model % n_heads == 0
        assert n_heads % n_kv_heads == 0
        self.n_heads = n_heads
        self.n_kv_heads = n_kv_heads
        self.n_rep = n_heads // n_kv_heads
        self.head_dim = d_model // n_heads

        self.wq = nn.Linear(d_model, n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(d_model, n_kv_heads * self.head_dim, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)
        self.proj._is_res_proj = True

    def forward(self, x, cos, sin):
        B, T, C = x.shape
        q = self.wq(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k = self.wk(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        v = self.wv(x).view(B, T, self.n_kv_heads, self.head_dim).transpose(1, 2)
        q = apply_rope(q, cos, sin)
        k = apply_rope(k, cos, sin)
        if self.n_rep > 1:
            k = k.repeat_interleave(self.n_rep, dim=1)
            v = v.repeat_interleave(self.n_rep, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out)


class Torus03Block(nn.Module):
    def __init__(self, d_model: int, n_heads: int, n_kv_heads: int, d_ff: int):
        super().__init__()
        self.norm1 = RMSNorm(d_model)
        self.attn = GQACausalAttention(d_model, n_heads, n_kv_heads)
        self.norm2 = RMSNorm(d_model)
        self.mlp = SwiGLU(d_model, d_ff)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        x = x + self.mlp(self.norm2(x))
        return x


class Torus03LM(nn.Module):
    """
    Torus 0.3 (~500M params, 24 effective layers):
    - 12 unique GQA+SwiGLU blocks looped 2x with learned loop_gates.
    - Supports progressive circular warmup (active_loops=1 then 2).
    - Detached block boundaries + damped local error updates (ipc_step, gamma_x=0.90).
    - Confidence-gated early exit after Loop 1 (12 layers).
    """
    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 1792,
        n_unique: int = 12,
        n_loops: int = 2,
        n_heads: int = 28,
        n_kv_heads: int = 7,
        d_ff: int = 4864,
        max_seq_len: int = 2048,
        rope_theta: float = 50000.0,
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
        self.blocks = nn.ModuleList([Torus03Block(d_model, n_heads, n_kv_heads, d_ff) for _ in range(n_unique)])
        self.loop_gates = nn.Parameter(torch.ones(n_loops, n_unique, d_model))
        self.norm_f = RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight

        cos, sin = precompute_rope(d_model // n_heads, max_seq_len, theta=rope_theta, device='cpu')
        self.register_buffer('rope_cos', cos, persistent=False)
        self.register_buffer('rope_sin', sin, persistent=False)
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            std = 0.02 / math.sqrt(2 * self.eff_layers) if getattr(m, '_is_res_proj', False) else 0.02
            nn.init.normal_(m.weight, mean=0.0, std=std)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None, active_loops: int | None = None):
        loops = active_loops or self.n_loops
        x = self.tok_emb(idx)
        for lp in range(loops):
            for bi, blk in enumerate(self.blocks):
                x = blk(x, self.rope_cos, self.rope_sin) * self.loop_gates[lp, bi]
        x = self.norm_f(x)
        logits = self.lm_head(x)
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss

    def ipc_step(self, idx, targets, opt, active_loops: int | None = None):
        loops = active_loops or self.n_loops
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
            emb_out = self.tok_emb(idx)

        block_ios = []
        h = emb_out
        for lp in range(loops):
            for bi, blk in enumerate(self.blocks):
                xl_in = h.detach().requires_grad_(True)
                with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                    pred = blk(xl_in, self.rope_cos, self.rope_sin) * self.loop_gates[lp, bi]
                block_ios.append((lp, bi, xl_in, pred))
                h = pred

        xL_in = h.detach().requires_grad_(True)
        with torch.amp.autocast('cuda', dtype=torch.bfloat16):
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
    def generate(self, idx, max_new_tokens=128, temperature=0.55, top_k=35, rep_penalty=1.15, early_exit_conf=0.0, eos_token_id=50256):
        ee_cnt = 0
        gen_cnt = 0
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.max_seq_len:]
            with torch.amp.autocast('cuda', dtype=torch.bfloat16):
                x = self.tok_emb(idx_cond)
                for bi, blk in enumerate(self.blocks):
                    x = blk(x, self.rope_cos, self.rope_sin) * self.loop_gates[0, bi]
                if early_exit_conf > 0.0:
                    l1 = self.lm_head(self.norm_f(x))[:, -1, :].float()
                    if F.softmax(l1 / max(temperature, 1e-5), dim=-1).max().item() >= early_exit_conf:
                        logits = l1
                        ee_cnt += 1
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
                logits[0, recent] = torch.where(logits[0, recent] > 0, logits[0, recent] / rep_penalty, logits[0, recent] * rep_penalty)
            logits = logits / max(temperature, 1e-5)
            if top_k > 0:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float('inf')
            nt = torch.multinomial(F.softmax(logits, dim=-1), num_samples=1)
            gen_cnt += 1
            if eos_token_id is not None and nt.item() == eos_token_id:
                break
            idx = torch.cat((idx, nt), dim=1)
        return idx, ee_cnt, gen_cnt
