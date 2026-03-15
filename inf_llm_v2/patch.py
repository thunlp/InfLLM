"""
patch_model() – inject InfLLM attention into a HuggingFace CausalLM.

Supported model families (Transformers 5.0.0)
----------------------------------------------
  • LLaMA 2 / 3      (LlamaAttention)
  • Mistral           (MistralAttention)
  • Qwen 2 / 2.5      (Qwen2Attention)
  • Phi-3 / 3.5       (Phi3Attention)
  • Gemma 2           (Gemma2Attention)
  • Any model whose attention layer has q/k/v/o_proj projections
    and num_heads / num_key_value_heads / head_dim attributes.

Usage
-----
    from transformers import AutoModelForCausalLM
    from inf_llm_v2.patch import patch_model
    from inf_llm_v2.config import InfLLMConfig

    model = AutoModelForCausalLM.from_pretrained(
        "meta-llama/Llama-3.1-8B-Instruct",
        attn_implementation="eager",   # required
        torch_dtype=torch.bfloat16,
    )
    patch_model(model, InfLLMConfig())
"""

from __future__ import annotations

import types
from typing import Iterable, Optional, Type

import torch
import torch.nn as nn

from .attention import inf_llm_forward
from .config import InfLLMConfig


# ─────────────────────────────────────────────────────────────────────────────
# Attention class detection
# ─────────────────────────────────────────────────────────────────────────────

# Module class names that contain the self-attention we want to replace.
# We use string matching so the code does not need to import model-specific
# modules at import time (keeping transformers dependency lazy).
_ATTN_CLASS_SUBSTRINGS = (
    "Attention",
    "SelfAttention",
)

_KNOWN_ATTN_CLASSES: tuple[str, ...] = (
    # LLaMA
    "LlamaAttention",
    "LlamaSdpaAttention",
    "LlamaFlashAttention2",
    # Mistral
    "MistralAttention",
    "MistralSdpaAttention",
    "MistralFlashAttention2",
    # Qwen2
    "Qwen2Attention",
    "Qwen2SdpaAttention",
    "Qwen2FlashAttention2",
    # Phi-3
    "Phi3Attention",
    # Gemma 2
    "Gemma2Attention",
    "Gemma2SdpaAttention",
    # Cohere
    "CohereAttention",
    # Falcon
    "FalconAttention",
)


def _is_attention_module(module: nn.Module) -> bool:
    """Return True if this module looks like a self-attention layer."""
    cls_name = type(module).__name__
    # Explicit list first
    if cls_name in _KNOWN_ATTN_CLASSES:
        return True
    # Heuristic: class name contains "Attention" AND has q/k/v/o projections
    if any(s in cls_name for s in _ATTN_CLASS_SUBSTRINGS):
        return (
            hasattr(module, "q_proj")
            and hasattr(module, "k_proj")
            and hasattr(module, "v_proj")
            and hasattr(module, "o_proj")
        )
    return False


# ─────────────────────────────────────────────────────────────────────────────
# patch_model
# ─────────────────────────────────────────────────────────────────────────────

def patch_model(
    model: nn.Module,
    config: InfLLMConfig,
    *,
    verbose: bool = False,
) -> nn.Module:
    """
    Replace the forward method of every attention layer with inf_llm_forward.

    Parameters
    ----------
    model  : A HF CausalLM loaded with attn_implementation='eager'.
    config : InfLLMConfig controlling cache sizes and retrieval.
    verbose: Print which layers were patched.

    Returns
    -------
    The same model object, mutated in-place.
    """
    patched = 0
    for name, module in model.named_modules():
        if not _is_attention_module(module):
            continue

        # Validate required attributes
        missing = [
            a
            for a in ("num_heads", "num_key_value_heads", "head_dim", "layer_idx")
            if not hasattr(module, a)
        ]
        if missing:
            # Try to fill in head_dim if missing
            if "head_dim" in missing and hasattr(module, "hidden_size") and hasattr(module, "num_heads"):
                module.head_dim = module.hidden_size // module.num_heads
                missing.remove("head_dim")
            if missing:
                if verbose:
                    print(f"  [skip] {name} ({type(module).__name__}): missing {missing}")
                continue

        # Attach config so inf_llm_forward can read it via self._inf_llm_config
        module._inf_llm_config = config

        # Bind the new forward as an instance method
        module.forward = types.MethodType(inf_llm_forward, module)

        patched += 1
        if verbose:
            print(
                f"  [patched] {name} ({type(module).__name__})  "
                f"layer_idx={module.layer_idx}"
            )

    if patched == 0:
        raise RuntimeError(
            "patch_model() found no attention layers to patch. "
            "Make sure the model was loaded with attn_implementation='eager'."
        )

    if verbose:
        print(f"InfLLM: patched {patched} attention layers.")

    return model


# ─────────────────────────────────────────────────────────────────────────────
# Convenience: load + patch in one call
# ─────────────────────────────────────────────────────────────────────────────

def load_and_patch(
    model_name_or_path: str,
    config: Optional[InfLLMConfig] = None,
    *,
    torch_dtype: torch.dtype = torch.bfloat16,
    device_map: str = "auto",
    verbose: bool = False,
    **model_kwargs,
) -> tuple[nn.Module, object]:
    """
    Load a HF CausalLM + tokenizer, apply InfLLM patching, return both.

    Example
    -------
    model, tokenizer = load_and_patch(
        "meta-llama/Llama-3.1-8B-Instruct",
        InfLLMConfig(n_local=8192, topk=32),
    )
    """
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if config is None:
        config = InfLLMConfig()

    tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)

    model = AutoModelForCausalLM.from_pretrained(
        model_name_or_path,
        attn_implementation="eager",
        torch_dtype=torch_dtype,
        device_map=device_map,
        **model_kwargs,
    )
    model.eval()

    patch_model(model, config, verbose=verbose)

    return model, tokenizer
