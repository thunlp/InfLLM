"""
InfLLMGenerator – chunked prefill + greedy / top-p generation.

The standard HF model.generate() works out of the box once the model is
patched, but it tries to process the full prompt in one shot. For very
long prompts (100k+ tokens) this would OOM before the InfLLM cache even
gets a chance to evict anything.

InfLLMGenerator solves this by:
  1. Processing the prompt in exc_block_size chunks via repeated model()
     calls (not generate()), so each chunk only materialises one slice of
     the KV before it's evicted by the cache.
  2. Doing greedy or nucleus-sampled decoding token-by-token afterwards.

Usage
-----
    gen = InfLLMGenerator(model, tokenizer, config)
    text = gen.generate("Once upon a time ...", max_new_tokens=200)
"""

from __future__ import annotations

from typing import List, Optional, Union

import torch
from transformers import PreTrainedModel, PreTrainedTokenizerBase

from .cache import InfLLMCache
from .config import InfLLMConfig


class InfLLMGenerator:
    """
    Chunked prefill + autoregressive decode with InfLLM memory.

    Parameters
    ----------
    model      : Patched CausalLM (call patch_model() first).
    tokenizer  : Matching tokenizer.
    config     : InfLLMConfig (must match what was used for patch_model).
    device     : Inference device (default: model's first parameter device).
    """

    def __init__(
        self,
        model: PreTrainedModel,
        tokenizer: PreTrainedTokenizerBase,
        config: InfLLMConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.config = config

        if device is None:
            device = next(model.parameters()).device
        self.device = device

        # Build a persistent cache (reset between calls)
        self._cache = InfLLMCache.from_model(model, config)

    # ─────────────────────────────────────────────────────────────────────────

    @torch.inference_mode()
    def generate(
        self,
        prompt: Union[str, torch.Tensor],
        max_new_tokens: int = 128,
        do_sample: bool = False,
        temperature: float = 1.0,
        top_p: float = 1.0,
        stop_token_ids: Optional[List[int]] = None,
    ) -> str:
        """
        Generate text for `prompt`.

        Parameters
        ----------
        prompt         : Plain text string or pre-tokenised LongTensor
                         (1, seq_len).
        max_new_tokens : Maximum tokens to generate.
        do_sample      : If True, use nucleus sampling; otherwise greedy.
        temperature    : Softmax temperature (only used when do_sample=True).
        top_p          : Nucleus sampling threshold.
        stop_token_ids : Generation stops when any of these tokens is produced.
                         Default: [eos_token_id].

        Returns
        -------
        Generated text (prompt NOT included).
        """
        # ── Tokenise ──────────────────────────────────────────────────────────
        if isinstance(prompt, str):
            input_ids = self.tokenizer(
                prompt, return_tensors="pt"
            ).input_ids.to(self.device)
        else:
            input_ids = prompt.to(self.device)

        if stop_token_ids is None:
            eos = self.tokenizer.eos_token_id
            stop_token_ids = [eos] if eos is not None else []

        # ── Reset cache for new sequence ──────────────────────────────────────
        self._cache.reset()

        # ── Chunked prefill ───────────────────────────────────────────────────
        prefill_ids = input_ids[:, :-1]  # all but last token
        self._chunked_prefill(prefill_ids)

        # ── Autoregressive decode ─────────────────────────────────────────────
        current_id = input_ids[:, -1:]  # seed the decode with the last prefill token
        generated: List[int] = []

        for _ in range(max_new_tokens):
            out = self.model(
                input_ids=current_id,
                past_key_values=self._cache,
                use_cache=True,
            )
            logits = out.logits[:, -1, :]  # (1, vocab)

            next_id = self._sample(logits, do_sample, temperature, top_p)
            generated.append(next_id.item())

            if next_id.item() in stop_token_ids:
                break

            current_id = next_id.unsqueeze(0)  # (1, 1)

        return self.tokenizer.decode(generated, skip_special_tokens=True)

    # ─────────────────────────────────────────────────────────────────────────

    def _chunked_prefill(self, input_ids: torch.Tensor) -> None:
        """
        Run the model forward on `input_ids` in chunks of exc_block_size.
        Updates self._cache in-place; discards logits.
        """
        seq_len = input_ids.size(1)
        if seq_len == 0:
            return

        chunk_size = self.config.exc_block_size
        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            chunk = input_ids[:, start:end]
            self.model(
                input_ids=chunk,
                past_key_values=self._cache,
                use_cache=True,
            )

    # ─────────────────────────────────────────────────────────────────────────

    @staticmethod
    def _sample(
        logits: torch.Tensor,
        do_sample: bool,
        temperature: float,
        top_p: float,
    ) -> torch.Tensor:
        """Return a (1,) token id tensor."""
        if not do_sample:
            return logits.argmax(dim=-1)

        # Temperature scaling
        if temperature != 1.0:
            logits = logits / temperature

        # Nucleus (top-p) filtering
        if top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cum_probs = torch.cumsum(
                torch.softmax(sorted_logits, dim=-1), dim=-1
            )
            # Remove tokens with cumulative prob above top_p
            sorted_remove = cum_probs - torch.softmax(sorted_logits, dim=-1) > top_p
            sorted_logits[sorted_remove] = float("-inf")
            # Scatter back to original ordering
            logits = torch.zeros_like(logits).scatter_(
                dim=-1, index=sorted_idx, src=sorted_logits
            )

        probs = torch.softmax(logits, dim=-1)
        return torch.multinomial(probs, num_samples=1).squeeze(-1)


# ─────────────────────────────────────────────────────────────────────────────
# Standalone greedy search (no generator object, for quick testing)
# ─────────────────────────────────────────────────────────────────────────────

@torch.inference_mode()
def greedy_generate(
    model: PreTrainedModel,
    tokenizer: PreTrainedTokenizerBase,
    prompt: str,
    config: InfLLMConfig,
    max_new_tokens: int = 128,
) -> str:
    """One-shot convenience wrapper around InfLLMGenerator."""
    gen = InfLLMGenerator(model, tokenizer, config)
    return gen.generate(prompt, max_new_tokens=max_new_tokens, do_sample=False)
