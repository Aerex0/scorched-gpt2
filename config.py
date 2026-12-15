"""
GPT-2 configurations.

PAPER_SIZES are the four models from "Language Models are Unsupervised Multitask Learners"
(Radford et al., 2019). They are for documentation and the parameter-count printout only. We
never instantiate them (the 1.5B model alone needs ~6 GB just for float32 weights).

TINY keeps the GPT-2 architecture but is small enough to train in minutes on a laptop GPU.
"""
from dataclasses import dataclass, asdict


@dataclass
class GPTConfig:
    # --- Model ---
    vocab_size: int = 4096      # our byte-level BPE vocabulary (GPT-2: 50257)
    context_len: int = 256      # GPT-2 doubled GPT-1's context to 1024
    n_layers: int = 4
    d_model: int = 256
    n_heads: int = 4
    d_ff: int = 1024            # 4 * d_model
    dropout: float = 0.1

    # --- Training ---
    batch_size: int = 32
    lr: float = 6e-4
    min_lr_ratio: float = 0.1
    warmup_steps: int = 100
    max_steps: int = 2000
    weight_decay: float = 0.01
    betas: tuple = (0.9, 0.999)
    grad_clip: float = 1.0
    stride: int = 128

    def to_dict(self):
        return asdict(self)


def _paper(n_layers, d_model, n_heads):
    return GPTConfig(vocab_size=50257, context_len=1024, n_layers=n_layers, d_model=d_model,
                     n_heads=n_heads, d_ff=4 * d_model, batch_size=512, lr=2.5e-4, stride=1024)


# The four sizes from the paper (Table 2). The paper lists 117M/345M/762M/1542M; those were
# miscounted, and the commonly quoted corrected numbers are 124M/355M/774M/1558M.
PAPER_SIZES = {
    "124M": _paper(12, 768, 12),
    "355M": _paper(24, 1024, 16),
    "774M": _paper(36, 1280, 20),
    "1.5B": _paper(48, 1600, 25),
}
PAPER = PAPER_SIZES["124M"]

# Laptop-sized: ~4.3M parameters
TINY = GPTConfig()

CONFIGS = {"paper": PAPER, "tiny": TINY}


if __name__ == "__main__":
    from model import count_parameters
    for name, cfg in PAPER_SIZES.items():
        print(f"GPT-2 PAPER {name:5s}: {count_parameters(cfg) / 1e6:8.1f}M parameters")
    print(f"GPT-2 TINY      : {count_parameters(TINY) / 1e6:8.2f}M parameters")
