"""
InfLLM custom attention forward for Transformers 5.0.0.

Replaces the standard eager attention forward of every decoder layer.

Algorithm
---------
Prefill (q_len > 1, chunked by exc_block_size):
  For each chunk [s, e) of the prompt:
    1. Build effective_KV from cache state *before* this chunk:
         effective_KV = sink_KV ∪ top-k_global_KV ∪ local_window_KV
    2. Append chunk_KV to form full_KV = [effective_KV | chunk_KV]
    3. Attention with mask:
         - All queries attend to every token in effective_KV  (no mask)
         - Queries attend to chunk positions 0..i causally    (triangle mask)
    4. Store chunk KV into the InfLLM cache.

Decode (q_len == 1):
  1. Store new token KV → cache updates local window.
  2. Retrieve effective_KV (includes new token in local window).
  3. Full attention, no masking.

Position encoding
-----------------
RoPE is applied *before* calling this function (position_embeddings arg).
All stored KV tensors already carry their original RoPE, so retrieved
global blocks are correctly positioned via the dot-product inner product.
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn.functional as F

from .cache import InfLLMCache
from .config import InfLLMConfig


# ─────────────────────────────────────────────────────────────────────────────
# RoPE utility (self-contained so we don't depend on model internals)
# ─────────────────────────────────────────────────────────────────────────────

def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    q, k  : (batch, num_heads, seq_len, head_dim)
    cos, sin : (batch, seq_len, head_dim)  or  (1, seq_len, head_dim)
    """
    # Unsqueeze head dim: (batch, 1, seq_len, head_dim)
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    q_out = q * cos + _rotate_half(q) * sin
    k_out = k * cos + _rotate_half(k) * sin
    return q_out, k_out


# ─────────────────────────────────────────────────────────────────────────────
# GQA repeat utility
# ─────────────────────────────────────────────────────────────────────────────

def repeat_kv(x: torch.Tensor, n_rep: int) -> torch.Tensor:
    """
    Expand KV heads from num_kv_heads to num_heads for GQA.
    x : (batch, num_kv_heads, seq_len, head_dim)
    """
    if n_rep == 1:
        return x
    B, H, S, D = x.shape
    return (
        x[:, :, None, :, :]
        .expand(B, H, n_rep, S, D)
        .reshape(B, H * n_rep, S, D)
    )


# ─────────────────────────────────────────────────────────────────────────────
# Core attention kernel (plain PyTorch, numerically stable)
# ─────────────────────────────────────────────────────────────────────────────

def _sdp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    attn_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """
    Scaled dot-product attention.
    q, k, v   : (batch, num_heads, seq_q, head_dim)
    attn_mask : (1, 1, seq_q, seq_k)  bool or float; True = keep
    """
    scale = 1.0 / math.sqrt(q.size(-1))
    scores = torch.matmul(q, k.transpose(-2, -1)) * scale  # (..., sq, sk)

    if attn_mask is not None:
        if attn_mask.dtype == torch.bool:
            scores = scores.masked_fill(~attn_mask, float("-inf"))
        else:
            scores = scores + attn_mask

    probs = torch.softmax(scores, dim=-1, dtype=torch.float32).to(q.dtype)
    return torch.matmul(probs, v)


# ─────────────────────────────────────────────────────────────────────────────
# Prefill helpers
# ─────────────────────────────────────────────────────────────────────────────

def _prefill_chunk(
    q_chunk: torch.Tensor,
    k_chunk: torch.Tensor,
    v_chunk: torch.Tensor,
    layer_cache,        # InfLLMLayerCache
    num_kv_groups: int,
) -> torch.Tensor:
    """
    Compute attention for one prefill chunk and then store KV into cache.

    Effective KV = cache state BEFORE this chunk.
    Full KV      = [effective_KV | chunk_KV]
    Mask         : full attention on effective_KV part;
                   causal (lower-triangular) on chunk_KV part.
    """
    q_len = q_chunk.size(2)
    device = q_chunk.device

    # ── Get previous-context KV ───────────────────────────────────────────────
    if layer_cache.total_len > 0:
        eff_k, eff_v = layer_cache.get_effective_kv(q_chunk)
        eff_len = eff_k.size(2)

        # eff_k shape: (1, num_kv_heads, eff_len, d)
        full_k = torch.cat([eff_k, k_chunk], dim=2)  # (1, nkv, eff_len+q_len, d)
        full_v = torch.cat([eff_v, v_chunk], dim=2)
    else:
        eff_len = 0
        full_k = k_chunk
        full_v = v_chunk

    # ── Expand for GQA ────────────────────────────────────────────────────────
    full_k_exp = repeat_kv(full_k, num_kv_groups)
    full_v_exp = repeat_kv(full_v, num_kv_groups)

    # ── Build attention mask ───────────────────────────────────────────────────
    # All queries attend to entire eff_kv; causal within chunk.
    if q_len > 1:
        causal = torch.ones(q_len, q_len, device=device, dtype=torch.bool).tril()
        if eff_len > 0:
            prev_mask = torch.ones(q_len, eff_len, device=device, dtype=torch.bool)
            mask_2d = torch.cat([prev_mask, causal], dim=1)  # (q_len, eff_len+q_len)
        else:
            mask_2d = causal
        attn_mask = mask_2d.unsqueeze(0).unsqueeze(0)  # (1, 1, q, k)
    else:
        attn_mask = None  # single-token: always full attention

    # ── Attention ─────────────────────────────────────────────────────────────
    out = _sdp(q_chunk, full_k_exp, full_v_exp, attn_mask)  # (1, nh, q_len, d)

    # ── Update cache AFTER computing attention ────────────────────────────────
    layer_cache.store(k_chunk, v_chunk)

    return out


# ─────────────────────────────────────────────────────────────────────────────
# Main forward (replaces attention module's forward method)
# ─────────────────────────────────────────────────────────────────────────────

def inf_llm_forward(
    self,
    hidden_states: torch.Tensor,
    attention_mask: Optional[torch.Tensor] = None,  # ignored – we build ours
    position_ids: Optional[torch.LongTensor] = None,
    past_key_value: Optional[InfLLMCache] = None,
    output_attentions: bool = False,
    use_cache: bool = False,
    cache_position: Optional[torch.LongTensor] = None,
    position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    **kwargs,
) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[InfLLMCache]]:
    """
    Drop-in replacement for the standard LlamaAttention / MistralAttention /
    Qwen2Attention forward in Transformers 5.0.0.

    `self` must have:  q_proj, k_proj, v_proj, o_proj,
                       num_heads, num_key_value_heads, head_dim,
                       layer_idx,
                       _inf_llm_config  (InfLLMConfig, set by patch.py)
    """
    bsz, q_len, _ = hidden_states.shape
    assert bsz == 1, "InfLLM only supports batch_size=1"

    cfg: InfLLMConfig = self._inf_llm_config
    num_kv_groups: int = self.num_heads // self.num_key_value_heads

    # ── 1. Project Q, K, V ────────────────────────────────────────────────────
    query_states = self.q_proj(hidden_states)
    key_states   = self.k_proj(hidden_states)
    value_states = self.v_proj(hidden_states)

    # Reshape: (bsz, seq, hidden) → (bsz, heads, seq, head_dim)
    query_states = query_states.view(bsz, q_len, self.num_heads,           self.head_dim).transpose(1, 2)
    key_states   = key_states  .view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
    value_states = value_states.view(bsz, q_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

    # ── 2. Apply RoPE ─────────────────────────────────────────────────────────
    if position_embeddings is not None:
        cos, sin = position_embeddings
    else:
        # Fallback: compute via the layer's rotary_emb if available
        cos, sin = self.rotary_emb(value_states, position_ids)

    query_states, key_states = apply_rotary_pos_emb(
        query_states, key_states, cos, sin
    )

    # ── 3. Route: decode vs prefill ───────────────────────────────────────────
    if past_key_value is None:
        # No cache: standard full causal attention (e.g. first call in tests)
        key_exp   = repeat_kv(key_states,   num_kv_groups)
        value_exp = repeat_kv(value_states, num_kv_groups)

        sq = q_len
        causal_mask = torch.ones(sq, sq, device=hidden_states.device, dtype=torch.bool).tril()
        attn_mask = causal_mask.unsqueeze(0).unsqueeze(0)

        attn_output = _sdp(query_states, key_exp, value_exp, attn_mask)

    elif q_len == 1:
        # ── Decode (single new token) ─────────────────────────────────────────
        lc = past_key_value.get_layer(self.layer_idx)
        if self.layer_idx == 0:
            past_key_value._seen_tokens += 1

        # Store new KV, then retrieve effective KV (includes new token)
        lc.store(key_states, value_states)
        eff_k, eff_v = lc.get_effective_kv(query_states)

        eff_k_exp = repeat_kv(eff_k, num_kv_groups)
        eff_v_exp = repeat_kv(eff_v, num_kv_groups)

        attn_output = _sdp(query_states, eff_k_exp, eff_v_exp, attn_mask=None)

    else:
        # ── Prefill (chunked) ─────────────────────────────────────────────────
        lc = past_key_value.get_layer(self.layer_idx)
        exc = cfg.exc_block_size
        chunks: list[torch.Tensor] = []

        for start in range(0, q_len, exc):
            end = min(start + exc, q_len)
            q_c = query_states[:, :, start:end, :]
            k_c = key_states  [:, :, start:end, :]
            v_c = value_states[:, :, start:end, :]

            chunk_out = _prefill_chunk(q_c, k_c, v_c, lc, num_kv_groups)
            chunks.append(chunk_out)

        attn_output = torch.cat(chunks, dim=2)  # (1, nh, q_len, d)
        if self.layer_idx == 0:
            past_key_value._seen_tokens += q_len

    # ── 4. Output projection ──────────────────────────────────────────────────
    attn_output = attn_output.transpose(1, 2).contiguous().view(bsz, q_len, -1)
    attn_output = self.o_proj(attn_output)

    return attn_output, None, past_key_value
