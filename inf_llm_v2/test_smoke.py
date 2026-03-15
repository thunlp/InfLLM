"""
Smoke test – runs on CPU with a tiny synthetic LLaMA-style model.
No HF Hub download required.

    python -m inf_llm_v2.test_smoke

Validates:
  • Model patching detects and replaces attention layers
  • InfLLMCache integrates with model.forward()
  • Chunked prefill produces correct output shape
  • Decode produces new tokens without errors
  • Global block creation + LRU retrieval paths execute
"""

from __future__ import annotations

import sys
import math
import types
from typing import Optional, Tuple

import torch
import torch.nn as nn


# ─────────────────────────────────────────────────────────────────────────────
# Tiny synthetic LLaMA-style model (no HF download)
# ─────────────────────────────────────────────────────────────────────────────

class FakeConfig:
    num_hidden_layers = 2
    num_attention_heads = 4
    num_key_value_heads = 2     # GQA: 4 heads, 2 KV heads
    hidden_size = 64
    head_dim = 64 // 4          # = 16
    vocab_size = 256
    max_position_embeddings = 2048
    rope_theta = 10000.0


class FakeRotaryEmb(nn.Module):
    def __init__(self, head_dim: int, base: float = 10000.0) -> None:
        super().__init__()
        self.head_dim = head_dim
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq)

    def forward(self, x: torch.Tensor, position_ids: torch.Tensor):
        # x: (batch, heads, seq, head_dim)  – used for dtype/device only
        seq_len = position_ids.shape[-1]
        t = position_ids.float()                             # (1, seq)
        freqs = torch.outer(t.squeeze(0), self.inv_freq)    # (seq, head_dim//2)
        emb = torch.cat([freqs, freqs], dim=-1)             # (seq, head_dim)
        cos = emb.cos().unsqueeze(0)                        # (1, seq, head_dim)
        sin = emb.sin().unsqueeze(0)
        return cos.to(x.dtype), sin.to(x.dtype)


class FakeAttention(nn.Module):
    """Minimal LLaMA-style attention with separate Q/K/V/O projections."""

    def __init__(self, cfg: FakeConfig, layer_idx: int) -> None:
        super().__init__()
        self.num_heads          = cfg.num_attention_heads
        self.num_key_value_heads = cfg.num_key_value_heads
        self.head_dim           = cfg.head_dim
        self.hidden_size        = cfg.hidden_size
        self.layer_idx          = layer_idx

        self.q_proj = nn.Linear(cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim, bias=False)
        self.k_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.v_proj = nn.Linear(cfg.hidden_size, cfg.num_key_value_heads * cfg.head_dim, bias=False)
        self.o_proj = nn.Linear(cfg.num_attention_heads * cfg.head_dim, cfg.hidden_size, bias=False)

        self.rotary_emb = FakeRotaryEmb(cfg.head_dim)

    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions: bool = False,
        use_cache: bool = False,
        cache_position=None,
        position_embeddings=None,
        **kwargs,
    ):
        bsz, q_len, _ = hidden_states.shape
        nkv = self.num_key_value_heads
        nh  = self.num_heads
        d   = self.head_dim

        q = self.q_proj(hidden_states).view(bsz, q_len, nh,  d).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, q_len, nkv, d).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, q_len, nkv, d).transpose(1, 2)

        if position_embeddings is not None:
            cos, sin = position_embeddings
        else:
            cos, sin = self.rotary_emb(v, position_ids)

        # Minimal RoPE
        def rot(x, cos, sin):
            cos = cos.unsqueeze(1); sin = sin.unsqueeze(1)
            h = x.shape[-1]
            x1, x2 = x[..., :h//2], x[..., h//2:]
            return torch.cat((-x2, x1), dim=-1)
        q = q * cos.unsqueeze(1) + rot(q, cos, sin) * sin.unsqueeze(1)
        k = k * cos.unsqueeze(1) + rot(k, cos, sin) * sin.unsqueeze(1)

        # GQA expand
        ng = nh // nkv
        k_e = k.repeat_interleave(ng, dim=1)
        v_e = v.repeat_interleave(ng, dim=1)

        scores = torch.matmul(q, k_e.transpose(-2, -1)) / math.sqrt(d)
        mask = torch.ones(q_len, q_len, device=hidden_states.device).tril().bool()
        scores = scores.masked_fill(~mask.unsqueeze(0).unsqueeze(0), float("-inf"))
        out = torch.matmul(torch.softmax(scores, dim=-1), v_e)

        out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(out), None, past_key_value


class FakeDecoderLayer(nn.Module):
    def __init__(self, cfg: FakeConfig, layer_idx: int) -> None:
        super().__init__()
        self.self_attn = FakeAttention(cfg, layer_idx)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.hidden_size, cfg.hidden_size * 2, bias=False),
            nn.GELU(),
            nn.Linear(cfg.hidden_size * 2, cfg.hidden_size, bias=False),
        )
        self.input_layernorm  = nn.LayerNorm(cfg.hidden_size)
        self.post_attention_layernorm = nn.LayerNorm(cfg.hidden_size)

    def forward(self, hidden_states, past_key_value=None, use_cache=False, **kwargs):
        # position_ids / cache_position flow
        position_ids   = kwargs.get("position_ids", None)
        cache_position = kwargs.get("cache_position", None)

        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        attn_out, _, pkv = self.self_attn(
            hidden_states,
            position_ids=position_ids,
            past_key_value=past_key_value,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        hidden_states = residual + attn_out

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = residual + self.mlp(hidden_states)

        return (hidden_states, pkv)


class FakeModel(nn.Module):
    """Minimal autoregressive LM with LLaMA-like internal structure."""

    def __init__(self, cfg: FakeConfig) -> None:
        super().__init__()
        self.config = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.rotary_emb   = FakeRotaryEmb(cfg.head_dim)
        self.layers = nn.ModuleList(
            [FakeDecoderLayer(cfg, i) for i in range(cfg.num_hidden_layers)]
        )
        self.norm = nn.LayerNorm(cfg.hidden_size)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        bsz, seq_len = input_ids.shape

        # Position IDs: start after whatever is already in cache
        past_len = (
            past_key_values.get_seq_length()
            if past_key_values is not None
            else 0
        )
        position_ids = torch.arange(
            past_len, past_len + seq_len, device=input_ids.device
        ).unsqueeze(0)

        hidden_states = self.embed_tokens(input_ids)

        # Pre-compute position embeddings (passed to each layer)
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        position_embeddings = (cos, sin)

        new_pkv = []
        for i, layer in enumerate(self.layers):
            pkv_i = past_key_values.get_layer(i) if past_key_values is not None else None
            out = layer(
                hidden_states,
                past_key_value=pkv_i,
                use_cache=use_cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states, _ = out

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        class FakeOutput:
            pass
        result = FakeOutput()
        result.logits = logits
        return result


# ─────────────────────────────────────────────────────────────────────────────
# We need the custom attention forward to receive the InfLLMCache layer object
# The FakeDecoderLayer passes `past_key_value=pkv_i` (an InfLLMLayerCache).
# But inf_llm_forward expects `past_key_value` to be an InfLLMCache and calls
# past_key_value.get_layer(self.layer_idx).
# So we need to pass the *full* InfLLMCache to each layer.
# Let's fix FakeModel to pass the full cache and let the attention forward
# call get_layer() itself.
# ─────────────────────────────────────────────────────────────────────────────

class FakeModel2(FakeModel):
    """Same as FakeModel but passes the full cache to each layer."""

    def forward(
        self,
        input_ids: torch.Tensor,
        past_key_values=None,
        use_cache: bool = False,
        **kwargs,
    ):
        bsz, seq_len = input_ids.shape

        past_len = (
            past_key_values.get_seq_length()
            if past_key_values is not None
            else 0
        )
        position_ids = torch.arange(
            past_len, past_len + seq_len, device=input_ids.device
        ).unsqueeze(0)

        hidden_states = self.embed_tokens(input_ids)
        cos, sin = self.rotary_emb(hidden_states, position_ids)
        position_embeddings = (cos, sin)

        for layer in self.layers:
            out = layer(
                hidden_states,
                past_key_value=past_key_values,   # pass full cache
                use_cache=use_cache,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
            hidden_states, _ = out

        hidden_states = self.norm(hidden_states)
        logits = self.lm_head(hidden_states)

        class FakeOutput:
            pass
        result = FakeOutput()
        result.logits = logits
        return result


# ─────────────────────────────────────────────────────────────────────────────
# Smoke tests
# ─────────────────────────────────────────────────────────────────────────────

def run_smoke_test() -> None:
    from inf_llm_v2 import InfLLMConfig, InfLLMCache, patch_model, InfLLMGenerator

    # Very small config so the test runs fast
    cfg = InfLLMConfig(
        n_init=4,
        n_local=8,
        block_size=4,
        topk=1,
        repr_topk=2,
        max_cached_block=2,
        exc_block_size=4,
        pin_memory=False,   # CPU – no pinning
    )

    fake_model_cfg = FakeConfig()

    # ── Test 1: patching ──────────────────────────────────────────────────────
    print("[Test 1] Patch model …")
    model = FakeModel2(fake_model_cfg)
    model.eval()
    patch_model(model, cfg, verbose=True)
    print("  ✓ patch_model succeeded")

    # ── Test 2: short forward with InfLLMCache ────────────────────────────────
    print("\n[Test 2] Short-sequence forward …")
    cache = InfLLMCache.from_model(model, cfg)
    input_ids = torch.randint(0, fake_model_cfg.vocab_size, (1, 6))

    with torch.no_grad():
        out = model(input_ids=input_ids, past_key_values=cache, use_cache=True)

    assert out.logits.shape == (1, 6, fake_model_cfg.vocab_size), f"Shape mismatch: {out.logits.shape}"
    print(f"  logits shape: {out.logits.shape}  ✓")

    # ── Test 3: decode step ───────────────────────────────────────────────────
    print("\n[Test 3] Decode step …")
    next_id = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
    with torch.no_grad():
        out2 = model(input_ids=next_id, past_key_values=cache, use_cache=True)
    assert out2.logits.shape == (1, 1, fake_model_cfg.vocab_size)
    print(f"  logits shape: {out2.logits.shape}  ✓")

    # ── Test 4: long sequence (global block creation + retrieval) ─────────────
    print("\n[Test 4] Long sequence → global blocks …")
    cache2 = InfLLMCache.from_model(model, cfg)
    long_ids = torch.randint(0, fake_model_cfg.vocab_size, (1, 40))

    with torch.no_grad():
        # Chunked prefill
        for start in range(0, 39, cfg.exc_block_size):
            end = min(start + cfg.exc_block_size, 39)
            model(input_ids=long_ids[:, start:end], past_key_values=cache2, use_cache=True)
        # Decode
        model(input_ids=long_ids[:, -1:], past_key_values=cache2, use_cache=True)

    lc0 = cache2.get_layer(0)
    print(f"  total_len={lc0.total_len}, global blocks={len(lc0.blocks)}  ✓")
    assert lc0.total_len == 40, f"Expected 40, got {lc0.total_len}"
    assert len(lc0.blocks) > 0, "Should have created global memory blocks"

    # ── Test 5: multiple decode steps ─────────────────────────────────────────
    print("\n[Test 5] Multiple decode steps …")
    cache3 = InfLLMCache.from_model(model, cfg)
    seed_ids = torch.randint(0, fake_model_cfg.vocab_size, (1, 4))
    with torch.no_grad():
        model(input_ids=seed_ids, past_key_values=cache3, use_cache=True)

    prev_id = seed_ids[:, -1:]
    for step in range(10):
        with torch.no_grad():
            out_d = model(input_ids=prev_id, past_key_values=cache3, use_cache=True)
        prev_id = out_d.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    lc = cache3.get_layer(0)
    assert lc.total_len == 14, f"Expected 14 total, got {lc.total_len}"
    print(f"  total_len={lc.total_len}  ✓")

    print("\n=== All smoke tests passed ===")


if __name__ == "__main__":
    run_smoke_test()
