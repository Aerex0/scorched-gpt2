# GPT-2 from scratch

A small, readable PyTorch implementation of GPT-2 ("Language Models are Unsupervised Multitask
Learners", Radford et al., 2019). Attention, LayerNorm, the byte-level BPE tokenizer and the
training loop are all written by hand, without `nn.MultiheadAttention`, `nn.TransformerDecoder`
or `nn.LayerNorm`.

The architecture matches the paper, but the default config is scaled down to train on a laptop. The four
paper sizes are in `config.py` only for their parameter counts.

## What changed from GPT-1, and why

| | GPT-1 | GPT-2 |
|---|---|---|
| LayerNorm placement | post-LN: `x = LN(x + f(x))` | **pre-LN**: `x = x + f(LN(x))` |
| Final LayerNorm | none | **one after the last block** |
| Residual init | N(0, 0.02) | residual projections **N(0, 0.02 / sqrt(2·n_layers))** |
| Tokenizer | character BPE + `</w>`, `<unk>` for unseen chars | **byte-level BPE**, lossless, no `<unk>` |
| Context | 512 | 1024 |
| Vocab | ~40k | 50,257 |
| Largest model | 117M | 1.5B |

- **Pre-LN**: with post-LN, every residual path passes through a LayerNorm, and deep stacks
  become hard to train without long warmups. With pre-LN, the input reaches the output through
  a plain sum, so gradients flow even through 48 layers.
- **Final LN**: in pre-LN the residual stream itself is never normalized, so it gets one last
  LayerNorm before the output layer.
- **Scaled residual init**: each block adds two outputs (attention and FFN) to the residual
  stream. Scaling those layers down by `1/sqrt(2·n_layers)` keeps the stream's variance from
  growing with depth.
- **Byte-level BPE**: the base vocabulary is the 256 byte values, so any string can be encoded
  and `decode(encode(text)) == text` always. A GPT-2 regex first splits text into
  words / numbers / punctuation / whitespace, and merges never cross those chunks.

Everything else (decoder-only blocks, GELU, learned positions, tied embeddings) is the same as in
GPT-1.

## Layout

```
common/
  attention.py      causal multi-head self-attention (causal + padding mask)
  feed_forward.py   Linear -> GELU -> Linear
  layer_norm.py     LayerNorm by hand
  embeddings.py     token + learned positional embeddings
  bpe_tokenizer.py  byte-level BPE (trainable) + optional tiktoken "gpt2" wrapper
  dataset.py        long token stream -> (input, target) windows
  lr_schedule.py    linear warmup + cosine decay
  optim.py          AdamW, no weight decay on biases / LayerNorm
  trainer.py        training loop (mixed precision, clipping, eval, checkpoints)
  generate.py       greedy / temperature / top-k / top-p sampling
  checkpoint.py     save / load, loss history CSV
config.py           PAPER_SIZES (124M ... 1.5B) and TINY
model.py            GPT-2 blocks + model, analytic parameter count
train.py / sample.py / plot_loss.py / download_data.py
tests/
```

## Configs

| config | layers | d_model | heads | context | vocab | parameters |
|---|---|---|---|---|---|---|
| 124M | 12 | 768 | 12 | 1024 | 50,257 | 124.4M |
| 355M | 24 | 1024 | 16 | 1024 | 50,257 | 354.8M |
| 774M | 36 | 1280 | 20 | 1024 | 50,257 | 774.0M |
| 1.5B | 48 | 1600 | 25 | 1024 | 50,257 | 1,557.6M |
| **TINY** (default) | 4 | 256 | 4 | 256 | 4,096 | 4.27M |

These counts come from `count_parameters` in `model.py`, which matches the corrected sizes
usually quoted for GPT-2; the paper's table listed 117M/345M/762M/1542M. None of the paper
sizes are ever built.

## Usage

```bash
uv sync
uv run python download_data.py
uv run python train.py                                  # our byte-level BPE, 4096 tokens
uv run python train.py --tokenizer tiktoken             # OpenAI's GPT-2 vocab (50,257) to compare
uv run python train.py --device cpu --max-steps 300
uv run python sample.py --prompt "JULIET:" --top-p 0.9
uv run python plot_loss.py
uv run pytest
```

`--tokenizer tiktoken` makes the embedding table about 12.9M parameters on its own at
d_model 256, so the model gets about 4x bigger. On TinyShakespeare, our own 4,096-token BPE comes
to about 3.2 characters per token.

Scaling up on a cloud GPU uses the same flags as GPT-1, e.g.
`--n-layers 12 --d-model 768 --n-heads 12 --d-ff 3072 --context-len 1024`.

## Training details

- Next-token prediction with cross-entropy; 90/10 train/val split by position
- The BPE is trained on the train split only and cached in `data/`
- AdamW (weight decay 0.01 on weights only), linear warmup then cosine decay to 10%
- Gradient clipping at 1.0, `torch.autocast` mixed precision, GradScaler for fp16
- Shuffled every epoch, LR stepped per optimizer step, best checkpoint + CSV history saved

## Tests

`tests/` covers:
- causality and padding invariance
- output shapes
- the scaled residual init
- paper parameter counts within 1% of the published sizes
- the byte-level BPE (exact round trip on unicode/emoji/odd whitespace, `<|endoftext|>` handling, save/load)
- the LR schedule
- generation
- overfitting one batch

## Status

Not run yet: the torch tests and the TINY training run. The tokenizer tests pass, and the BPE has been
trained on TinyShakespeare (4,096 tokens, about 3.2 chars per token, exact round trip).
