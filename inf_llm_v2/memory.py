"""
InfLLM per-layer memory: MemoryBlock + InfLLMLayerCache

The cache for each attention layer maintains three regions:

  ┌──────────────────────────────────────────────────────────────────────┐
  │  Sink tokens (n_init)   │  Global blocks (CPU)   │  Local window    │
  │  first n_init tokens    │  older overflow tokens  │  last n_local    │
  │  always on GPU          │  offloaded, top-k GPU  │  always on GPU   │
  └──────────────────────────────────────────────────────────────────────┘

During attention:
  effective KV = sink_KV  ∪  top-k_retrieved_global_KV  ∪  local_window_KV
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch


# ─────────────────────────────────────────────────────────────────────────────
# MemoryBlock
# ─────────────────────────────────────────────────────────────────────────────

class MemoryBlock:
    """
    A fixed-size block of KV pairs stored on CPU (with optional GPU copy).

    Shapes stored:
        key / value : (num_kv_heads, block_size, head_dim)  – CPU
        repr_key    : (num_kv_heads, repr_topk, head_dim)   – CPU, for scoring
    """

    def __init__(
        self,
        key: torch.Tensor,
        value: torch.Tensor,
        repr_key: torch.Tensor,
        pin_memory: bool = True,
    ) -> None:
        assert not key.is_cuda, "pass CPU tensors to MemoryBlock"
        if pin_memory:
            self.key_cpu = key.pin_memory()
            self.value_cpu = value.pin_memory()
        else:
            self.key_cpu = key
            self.value_cpu = value
        self.repr_key = repr_key  # stays on CPU; small enough to score there

        self._key_gpu: Optional[torch.Tensor] = None
        self._value_gpu: Optional[torch.Tensor] = None

    # ── GPU lifecycle ─────────────────────────────────────────────────────────

    @property
    def on_gpu(self) -> bool:
        return self._key_gpu is not None

    def to_gpu(self, device: torch.device, non_blocking: bool = True) -> None:
        if not self.on_gpu:
            self._key_gpu = self.key_cpu.to(device, non_blocking=non_blocking)
            self._value_gpu = self.value_cpu.to(device, non_blocking=non_blocking)

    def offload(self) -> None:
        self._key_gpu = None
        self._value_gpu = None

    def get_gpu_kv(self) -> Tuple[torch.Tensor, torch.Tensor]:
        assert self.on_gpu, "Block not loaded to GPU – call to_gpu() first"
        return self._key_gpu, self._value_gpu


# ─────────────────────────────────────────────────────────────────────────────
# InfLLMLayerCache
# ─────────────────────────────────────────────────────────────────────────────

class InfLLMLayerCache:
    """
    Per-layer InfLLM KV cache.

    Public API
    ----------
    store(key, value)
        Append new RoPE-encoded KV (1, num_kv_heads, q_len, head_dim) to
        the cache.  Manages sink tokens, overflow buffer, and global blocks.

    get_effective_kv(query) -> (eff_k, eff_v)
        Return the effective KV (1, num_kv_heads, eff_len, head_dim) that
        the query should attend to: sink + top-k global + local window.

    total_len : int
        Total number of tokens stored so far (= absolute sequence position).
    """

    def __init__(
        self,
        n_init: int,
        n_local: int,
        block_size: int,
        topk: int,
        repr_topk: int,
        max_cached_block: int,
        pin_memory: bool = True,
    ) -> None:
        self.n_init = n_init
        self.n_local = n_local
        self.block_size = block_size
        self.topk = topk
        self.repr_topk = repr_topk
        self.max_cached_block = max_cached_block
        self.pin_memory = pin_memory

        # ── Sink tokens (GPU, always present) ─────────────────────────────────
        self._sink_k: Optional[torch.Tensor] = None  # (1, nkv, <=n_init, d)
        self._sink_v: Optional[torch.Tensor] = None
        self._sink_len: int = 0

        # ── Local sliding window (GPU) ─────────────────────────────────────────
        self._local_k: Optional[torch.Tensor] = None  # (1, nkv, <=n_local, d)
        self._local_v: Optional[torch.Tensor] = None

        # ── Overflow buffer (CPU) – accumulates until block_size ──────────────
        self._overflow_k: Optional[torch.Tensor] = None  # CPU
        self._overflow_v: Optional[torch.Tensor] = None

        # ── Global memory blocks (CPU storage, partial GPU cache) ──────────────
        self.blocks: List[MemoryBlock] = []
        self._lru_clock: int = 0
        self._gpu_cache: Dict[int, int] = {}  # block_idx → last_access_clock

        self.total_len: int = 0

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _make_repr_key(self, key_block: torch.Tensor) -> torch.Tensor:
        """
        Pick representative keys from a block for top-k scoring.
        key_block : (num_kv_heads, block_size, head_dim)  – on CPU
        Returns   : (num_kv_heads, repr_topk, head_dim)   – on CPU
        """
        # Simple uniform stride sampling.  Could be replaced with
        # attention-score-guided selection for higher quality.
        n = key_block.size(1)
        indices = torch.linspace(0, n - 1, self.repr_topk, dtype=torch.long)
        return key_block[:, indices, :]

    def _score_blocks(self, query: torch.Tensor) -> List[float]:
        """
        Score all global blocks against query using mean inner-product of
        representative keys.
        query : (1, num_heads, q_len, head_dim) – GPU tensor
        Returns list of float scores, one per block.
        """
        # Mean-pool query over q_len and expand-heads dimension
        q_mean = query.squeeze(0).mean(dim=1)  # (num_heads, head_dim)

        # num_heads may be > num_kv_heads (GQA).  We average over the
        # grouped head dimension so scoring works with both MHA and GQA.
        num_heads = q_mean.size(0)
        scores: List[float] = []

        for block in self.blocks:
            # repr_key: (num_kv_heads, repr_topk, head_dim) – CPU
            repr = block.repr_key.to(query.device, non_blocking=False)
            nkv = repr.size(0)
            group = num_heads // nkv  # handles GQA

            # Expand repr_key to match num_heads: (num_heads, repr_topk, head_dim)
            repr_exp = repr.repeat_interleave(group, dim=0)

            # Score: max inner product over repr_topk, then mean over heads
            sim = torch.einsum("hd,hrd->hr", q_mean, repr_exp)  # (num_heads, repr_topk)
            scores.append(sim.max(dim=-1).values.mean().item())

        return scores

    def _select_topk(self, query: torch.Tensor) -> List[int]:
        """Return sorted list of top-k global block indices."""
        n = len(self.blocks)
        if n == 0:
            return []
        if n <= self.topk:
            return list(range(n))
        scores = self._score_blocks(query)
        top = sorted(range(n), key=lambda i: -scores[i])[: self.topk]
        return sorted(top)

    def _load_blocks_to_gpu(
        self, indices: List[int], device: torch.device
    ) -> None:
        """LRU-managed GPU block loading."""
        for idx in indices:
            if idx not in self._gpu_cache:
                # Evict until we have room
                while len(self._gpu_cache) >= self.max_cached_block:
                    lru = min(self._gpu_cache, key=self._gpu_cache.get)
                    self.blocks[lru].offload()
                    del self._gpu_cache[lru]
                self.blocks[idx].to_gpu(device)
            self._lru_clock += 1
            self._gpu_cache[idx] = self._lru_clock

    def _flush_overflow_to_blocks(self) -> None:
        """
        Drain complete block_size chunks from the CPU overflow buffer,
        creating MemoryBlock objects.
        """
        while (
            self._overflow_k is not None
            and self._overflow_k.size(2) >= self.block_size
        ):
            k_block = self._overflow_k[:, :, : self.block_size, :].squeeze(0)
            v_block = self._overflow_v[:, :, : self.block_size, :].squeeze(0)
            repr_key = self._make_repr_key(k_block)

            self.blocks.append(
                MemoryBlock(
                    k_block.contiguous(),
                    v_block.contiguous(),
                    repr_key.contiguous(),
                    pin_memory=self.pin_memory,
                )
            )

            self._overflow_k = self._overflow_k[:, :, self.block_size :, :]
            self._overflow_v = self._overflow_v[:, :, self.block_size :, :]

        # Free empty tensors
        if self._overflow_k is not None and self._overflow_k.size(2) == 0:
            self._overflow_k = None
            self._overflow_v = None

    # ── Public: store ─────────────────────────────────────────────────────────

    def store(self, key: torch.Tensor, value: torch.Tensor) -> None:
        """
        Append new KV tokens to the cache.

        key / value : (1, num_kv_heads, q_len, head_dim)  on GPU
        """
        device = key.device

        # ── Concatenate new tokens onto the local window ───────────────────────
        if self._local_k is not None:
            combined_k = torch.cat([self._local_k, key], dim=2)
            combined_v = torch.cat([self._local_v, value], dim=2)
        else:
            combined_k = key
            combined_v = value

        # ── Overflow: push oldest tokens out of the local window ──────────────
        overflow_len = max(0, combined_k.size(2) - self.n_local)
        if overflow_len > 0:
            overflow_k = combined_k[:, :, :overflow_len, :]
            overflow_v = combined_v[:, :, :overflow_len, :]
            self._local_k = combined_k[:, :, overflow_len:, :]
            self._local_v = combined_v[:, :, overflow_len:, :]
            self._process_overflow(overflow_k, overflow_v, device)
        else:
            self._local_k = combined_k
            self._local_v = combined_v

        self.total_len += key.size(2)

    def _process_overflow(
        self,
        overflow_k: torch.Tensor,
        overflow_v: torch.Tensor,
        device: torch.device,
    ) -> None:
        """
        Route overflowed tokens:
          1. Fill sink bucket first (if not yet full).
          2. Remaining goes to the CPU overflow buffer → global blocks.
        """
        # 1. Fill sink tokens
        need_sink = self.n_init - self._sink_len
        if need_sink > 0:
            take = min(need_sink, overflow_k.size(2))
            s_k = overflow_k[:, :, :take, :]
            s_v = overflow_v[:, :, :take, :]
            self._sink_k = (
                torch.cat([self._sink_k, s_k], dim=2)
                if self._sink_k is not None
                else s_k
            )
            self._sink_v = (
                torch.cat([self._sink_v, s_v], dim=2)
                if self._sink_v is not None
                else s_v
            )
            self._sink_len += take
            overflow_k = overflow_k[:, :, take:, :]
            overflow_v = overflow_v[:, :, take:, :]

        if overflow_k.size(2) == 0:
            return

        # 2. Move to CPU overflow buffer
        k_cpu = overflow_k.cpu()
        v_cpu = overflow_v.cpu()
        self._overflow_k = (
            torch.cat([self._overflow_k, k_cpu], dim=2)
            if self._overflow_k is not None
            else k_cpu
        )
        self._overflow_v = (
            torch.cat([self._overflow_v, v_cpu], dim=2)
            if self._overflow_v is not None
            else v_cpu
        )

        self._flush_overflow_to_blocks()

    # ── Public: get_effective_kv ──────────────────────────────────────────────

    def get_effective_kv(
        self, query: Optional[torch.Tensor]
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Build the effective KV the query should attend to:
            [sink_K, retrieved_global_K..., local_window_K]

        query : (1, num_heads, q_len, head_dim) or None
        Returns effective_k, effective_v  (1, num_kv_heads, eff_len, head_dim)
        """
        assert self._local_k is not None, "Cache is empty – call store() first"
        device = self._local_k.device
        parts_k: List[torch.Tensor] = []
        parts_v: List[torch.Tensor] = []

        # 1. Sink tokens
        if self._sink_k is not None:
            parts_k.append(self._sink_k)
            parts_v.append(self._sink_v)

        # 2. Top-k global blocks
        if self.blocks and query is not None:
            topk_ids = self._select_topk(query)
            if topk_ids:
                self._load_blocks_to_gpu(topk_ids, device)
                for idx in topk_ids:
                    gk, gv = self.blocks[idx].get_gpu_kv()
                    parts_k.append(gk.unsqueeze(0))
                    parts_v.append(gv.unsqueeze(0))

        # 3. Local window
        parts_k.append(self._local_k)
        parts_v.append(self._local_v)

        eff_k = torch.cat(parts_k, dim=2)  # (1, nkv, eff_len, d)
        eff_v = torch.cat(parts_v, dim=2)
        return eff_k, eff_v

    # ── Convenience ───────────────────────────────────────────────────────────

    def reset(self) -> None:
        """Clear all cached state (for a new sequence)."""
        self._sink_k = self._sink_v = None
        self._sink_len = 0
        self._local_k = self._local_v = None
        self._overflow_k = self._overflow_v = None
        for b in self.blocks:
            b.offload()
        self.blocks.clear()
        self._gpu_cache.clear()
        self._lru_clock = 0
        self.total_len = 0
