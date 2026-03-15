"""
InfLLMCache – a standalone KV-cache object compatible with Transformers 5.x
model forward methods.

In Transformers 5.0+, the model's forward calls:
    past_key_values.get_seq_length()   → int   (to compute position_ids)

Our custom inf_llm_forward (attention.py) also calls:
    past_key_value.get_layer(layer_idx) → InfLLMLayerCache
    past_key_value._seen_tokens         → int

We intentionally do NOT inherit from transformers.cache_utils.Cache because
the Transformers 5.3 Cache.__init__ requires an incompatible layer structure.
Instead we implement the duck-typed interface that the model forward expects.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from .config import InfLLMConfig
from .memory import InfLLMLayerCache


class InfLLMCache:
    """
    InfLLM KV cache – compatible with HF CausalLM model forwards.

    One InfLLMLayerCache is maintained per transformer layer.

    Usage
    -----
        cache = InfLLMCache.from_model(model, config)
        output = model(input_ids=ids, past_key_values=cache, use_cache=True)
    """

    def __init__(
        self,
        config: InfLLMConfig,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
    ) -> None:
        self.inf_config = config
        self.num_layers = num_layers

        self.layer_caches: List[InfLLMLayerCache] = [
            InfLLMLayerCache(
                n_init=config.n_init,
                n_local=config.n_local,
                block_size=config.block_size,
                topk=config.topk,
                repr_topk=config.repr_topk,
                max_cached_block=config.max_cached_block,
                pin_memory=config.pin_memory,
            )
            for _ in range(num_layers)
        ]

        # Tracks total tokens seen (used by model forward to build position_ids)
        self._seen_tokens: int = 0

    # ── Interface expected by HF model.forward() ──────────────────────────────

    def get_seq_length(self, layer_idx: int = 0) -> int:
        """Total tokens processed so far (used to set position_ids)."""
        if layer_idx >= len(self.layer_caches):
            return self._seen_tokens
        return self.layer_caches[layer_idx].total_len

    def get_max_cache_shape(self) -> Optional[int]:
        """Unbounded – InfLLM handles arbitrarily long sequences."""
        return None

    # Some HF internals check these attributes:
    @property
    def is_initialized(self) -> bool:
        return self._seen_tokens > 0

    # ── InfLLM-specific helpers ───────────────────────────────────────────────

    def get_layer(self, layer_idx: int) -> InfLLMLayerCache:
        return self.layer_caches[layer_idx]

    def reset(self) -> None:
        """Reset all layer caches (start a new sequence)."""
        for lc in self.layer_caches:
            lc.reset()
        self._seen_tokens = 0

    # ── Factory ───────────────────────────────────────────────────────────────

    @classmethod
    def from_model(
        cls,
        model: "torch.nn.Module",
        config: InfLLMConfig,
    ) -> "InfLLMCache":
        """
        Construct an InfLLMCache sized to match a HF CausalLM model.

        Reads num_hidden_layers, num_key_value_heads, and head_dim from
        model.config.  Works with LLaMA, Mistral, Qwen2, Phi-3, and any
        model that follows the same config convention.
        """
        cfg = model.config
        num_layers: int = cfg.num_hidden_layers

        if hasattr(cfg, "num_key_value_heads"):
            num_kv_heads = cfg.num_key_value_heads
        else:
            num_kv_heads = cfg.num_attention_heads

        if hasattr(cfg, "head_dim"):
            head_dim = cfg.head_dim
        else:
            head_dim = cfg.hidden_size // cfg.num_attention_heads

        return cls(config, num_layers, num_kv_heads, head_dim)
