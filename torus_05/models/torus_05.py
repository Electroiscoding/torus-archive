from models.torus_03 import Torus03LM


class Torus05LM(Torus03LM):
    """
    Torus 0.5 (~463.8M unique params, ~848M effective capacity):
    - 8 unique GQA+SwiGLU blocks x 2 circular loops = 16 effective layers.
    - d_model=2048, n_heads=32, n_kv_heads=8, d_ff=5632, max_seq_len=1024.
    - Trained 100% end-to-end with full-gradient backpropagation (no detached ipc_step),
      while preserving Pass-1 confidence-gated early exit at inference.
    """
    def __init__(
        self,
        vocab_size: int = 50304,
        d_model: int = 2048,
        n_unique: int = 8,
        n_loops: int = 2,
        n_heads: int = 32,
        n_kv_heads: int = 8,
        d_ff: int = 5632,
        max_seq_len: int = 1024,
        rope_theta: float = 50000.0,
        gamma_x: float = 0.90,
    ):
        super().__init__(
            vocab_size=vocab_size,
            d_model=d_model,
            n_unique=n_unique,
            n_loops=n_loops,
            n_heads=n_heads,
            n_kv_heads=n_kv_heads,
            d_ff=d_ff,
            max_seq_len=max_seq_len,
            rope_theta=rope_theta,
            gamma_x=gamma_x,
        )
