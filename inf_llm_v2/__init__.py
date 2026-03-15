"""
inf_llm_v2 – InfLLM reimplemented for Transformers 5.0.0
==========================================================

Quick start
-----------
    from inf_llm_v2 import InfLLMConfig, load_and_patch, InfLLMGenerator

    # Load a HF model and inject InfLLM attention
    model, tokenizer = load_and_patch(
        "meta-llama/Llama-3.1-8B-Instruct",
        InfLLMConfig(n_init=128, n_local=4096, block_size=128, topk=16),
        verbose=True,
    )

    # Generate
    gen = InfLLMGenerator(model, tokenizer, config)
    print(gen.generate("Tell me a very long story...", max_new_tokens=500))

Or with a pre-loaded model:

    from inf_llm_v2 import InfLLMConfig, patch_model, InfLLMCache

    model = AutoModelForCausalLM.from_pretrained(..., attn_implementation="eager")
    config = InfLLMConfig()
    patch_model(model, config)

    cache = InfLLMCache.from_model(model, config)
    # ... use cache in model.forward() calls
"""

from .config import InfLLMConfig
from .cache import InfLLMCache
from .memory import InfLLMLayerCache, MemoryBlock
from .attention import inf_llm_forward, apply_rotary_pos_emb, repeat_kv
from .patch import patch_model, load_and_patch
from .generate import InfLLMGenerator, greedy_generate

__all__ = [
    "InfLLMConfig",
    "InfLLMCache",
    "InfLLMLayerCache",
    "MemoryBlock",
    "inf_llm_forward",
    "apply_rotary_pos_emb",
    "repeat_kv",
    "patch_model",
    "load_and_patch",
    "InfLLMGenerator",
    "greedy_generate",
]

__version__ = "2.0.0"
