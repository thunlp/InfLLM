# InfLLM v2 — Transformers 5.0.0

A clean reimplementation of [InfLLM](https://arxiv.org/abs/2402.04617) that works with **Transformers ≥ 5.0.0**.

## What this does

InfLLM extends any causal LM to handle arbitrarily long contexts by replacing standard KV-cache attention with a two-component scheme:

```
┌──────────────────────────────────────────────────────────────────────┐
│  Sink tokens (n_init)   │  Global blocks (CPU)   │  Local window    │
│  first n_init tokens    │  older overflow tokens  │  last n_local    │
│  always on GPU          │  offloaded, top-k GPU  │  always on GPU   │
└──────────────────────────────────────────────────────────────────────┘
```

At each attention step the query retrieves:

> **effective KV = sink_KV ∪ top-k_global_KV ∪ local_window_KV**

### StreamLLM component
- Initial **sink tokens** (`n_init`) stabilise attention (attention-sink phenomenon).
- **Local sliding window** (`n_local`) maintains recency.

### InfLLM global memory
- Tokens that fall out of the local window are grouped into **blocks** (`block_size`) and offloaded to CPU.
- Each block stores a small set of **representative keys** (`repr_topk`) for scoring.
- At every forward step, the **top-k blocks** (`topk`) are loaded to GPU and concatenated with sink + local KV.
- A **LRU GPU cache** (`max_cached_block`) keeps recently used blocks warm.

## File structure

```
inf_llm_v2/
├── __init__.py       # Public API
├── config.py         # InfLLMConfig dataclass
├── memory.py         # MemoryBlock + InfLLMLayerCache (per-layer state)
├── cache.py          # InfLLMCache  (HF Cache subclass)
├── attention.py      # inf_llm_forward (replaces attention module forward)
├── patch.py          # patch_model() / load_and_patch()
├── generate.py       # InfLLMGenerator (chunked prefill + decode)
├── eval.py           # CLI evaluation driver (InfiniteBench / LongBench)
└── test_smoke.py     # CPU smoke test with GPT-2
```

## Requirements

```
transformers>=5.0.0
torch>=2.1
```

Optional:
```
faiss-gpu   # if use_faiss=True
datasets    # for eval.py
```

## Quick start

### 1. Load & patch

```python
from inf_llm_v2 import InfLLMConfig, load_and_patch

config = InfLLMConfig(
    n_init=128,
    n_local=4096,
    block_size=128,
    topk=16,
    repr_topk=4,
    max_cached_block=32,
    exc_block_size=512,
)

model, tokenizer = load_and_patch(
    "meta-llama/Llama-3.1-8B-Instruct",
    config,
    verbose=True,
)
```

### 2. Generate

```python
from inf_llm_v2 import InfLLMGenerator

gen = InfLLMGenerator(model, tokenizer, config)
answer = gen.generate(
    very_long_document + "\n\nQuestion: ...",
    max_new_tokens=256,
)
print(answer)
```

### 3. Use with model.generate() directly

The cache also works with HF's `model.generate()` for greedy / beam search:

```python
from inf_llm_v2 import InfLLMCache

cache = InfLLMCache.from_model(model, config)

# Chunked prefill
for chunk in chunks_of(input_ids, config.exc_block_size):
    model(input_ids=chunk, past_key_values=cache, use_cache=True)

# Decode
output = model.generate(
    input_ids[:, -1:],          # seed token
    past_key_values=cache,
    max_new_tokens=256,
    use_cache=True,
)
```

## Evaluation

```bash
# InfiniteBench – passkey retrieval
python -m inf_llm_v2.eval \
    --model  meta-llama/Llama-3.1-8B-Instruct \
    --bench  infinitebench \
    --task   passkey \
    --conv_type llama3-inst \
    --output results/llama3-passkey.jsonl \
    --n_local 4096 --topk 16

# LongBench
python -m inf_llm_v2.eval \
    --model  mistralai/Mistral-7B-Instruct-v0.3 \
    --bench  longbench \
    --task   qasper \
    --conv_type mistral-inst \
    --output results/mistral-qasper.jsonl
```

## Key design differences from the original repo

| | Original InfLLM | This repo |
|---|---|---|
| Transformers version | ~4.36 (patched internals) | ≥ 5.0.0 |
| Cache API | Tuple of tuples | `transformers.cache_utils.Cache` subclass |
| Attention override | `model.model.forward` monkey-patch + custom RoPE class | Per-layer `module.forward` bind |
| RoPE | Custom `RotaryEmbeddingESM` | Uses model's own RoPE via `position_embeddings` arg |
| Triton kernels | Optional Triton flash-attention | Pure PyTorch (drop-in Flash Attention 2 via `F.scaled_dot_product_attention` is straightforward to add) |
| Batch size | ≥ 1 | 1 (same as original for long-context inference) |

## Configuration reference

| Parameter | Default | Description |
|---|---|---|
| `n_init` | 128 | Sink tokens always kept on GPU |
| `n_local` | 4096 | Local sliding window size |
| `block_size` | 128 | Tokens per global memory block |
| `topk` | 16 | Blocks retrieved per step |
| `repr_topk` | 4 | Representative keys per block |
| `max_cached_block` | 32 | GPU block LRU cache capacity |
| `exc_block_size` | 512 | Prefill chunk size |
| `pin_memory` | True | Pin CPU tensors for async DMA |
| `use_faiss` | False | FAISS approximate retrieval |

## Smoke test

```bash
python -m inf_llm_v2.test_smoke
```

Runs on CPU with GPT-2 — no GPU required.
