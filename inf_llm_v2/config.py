"""
InfLLM Configuration for Transformers 5.0.0

Hyperparameters that control the StreamLLM + InfLLM memory-augmented attention.
"""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class InfLLMConfig:
    # ── StreamLLM ──────────────────────────────────────────────────────────────
    n_init: int = 128
    """Number of initial "sink" tokens always kept in the local KV cache.
    Empirically, attending to the first few tokens (attention sinks) is
    critical for model stability on long contexts (StreamLLM paper)."""

    n_local: int = 4096
    """Size of the sliding-window local attention over recent tokens."""

    # ── InfLLM global memory ───────────────────────────────────────────────────
    block_size: int = 128
    """Number of tokens per global memory block.  Older tokens are grouped
    into fixed-size blocks and offloaded to CPU after the local window fills."""

    topk: int = 16
    """Number of global memory blocks retrieved per forward step.
    Retrieved blocks are loaded to GPU for the duration of that step."""

    repr_topk: int = 4
    """Number of representative key vectors stored per block (used for
    top-k scoring).  Larger values are more accurate but use more CPU RAM."""

    max_cached_block: int = 32
    """Maximum number of global blocks kept warm in GPU memory (LRU eviction)."""

    # ── Processing ────────────────────────────────────────────────────────────
    exc_block_size: int = 512
    """Chunk size for prefill processing.  The input prompt is processed in
    chunks of this size so the GPU only materialises one chunk at a time.
    Must satisfy: exc_block_size <= n_local."""

    pin_memory: bool = True
    """Pin CPU tensors for faster async DMA to GPU."""

    # ── Retrieval backend ─────────────────────────────────────────────────────
    use_faiss: bool = False
    """Use FAISS for approximate top-k retrieval instead of brute-force
    inner-product.  Reduces retrieval cost when there are many blocks."""

    def __post_init__(self) -> None:
        if self.exc_block_size > self.n_local:
            raise ValueError(
                f"exc_block_size ({self.exc_block_size}) must be <= "
                f"n_local ({self.n_local})"
            )
        if self.repr_topk > self.block_size:
            raise ValueError(
                f"repr_topk ({self.repr_topk}) must be <= "
                f"block_size ({self.block_size})"
            )
