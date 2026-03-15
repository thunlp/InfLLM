"""
eval.py – Evaluation driver (replaces benchmark/pred.py from the original repo).

Supports the same two benchmarks:
  • InfiniteBench  (very long contexts, 100k+ tokens)
  • LongBench      (moderate long contexts, up to 32k tokens)

Example
-------
    python -m inf_llm_v2.eval \\
        --model  meta-llama/Llama-3.1-8B-Instruct \\
        --bench  infinitebench \\
        --task   passkey \\
        --output results/llama3-inf-llm.jsonl \\
        --n_init 128 --n_local 4096 --topk 16 --block_size 128
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from .cache import InfLLMCache
from .config import InfLLMConfig
from .generate import InfLLMGenerator
from .patch import patch_model


# ─────────────────────────────────────────────────────────────────────────────
# Conversation templates (replicate original repo)
# ─────────────────────────────────────────────────────────────────────────────

def _build_prompt(conv_type: str, instruction: str) -> str:
    templates: Dict[str, str] = {
        "llama3-inst": (
            "<|begin_of_text|>"
            "<|start_header_id|>user<|end_header_id|>\n\n{inst}<|eot_id|>"
            "<|start_header_id|>assistant<|end_header_id|>\n\n"
        ),
        "mistral-inst": "[INST] {inst} [/INST]",
        "qwen2-inst": (
            "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n"
            "<|im_start|>user\n{inst}<|im_end|>\n"
            "<|im_start|>assistant\n"
        ),
        "plain": "{inst}",
    }
    tmpl = templates.get(conv_type, templates["plain"])
    return tmpl.format(inst=instruction)


# ─────────────────────────────────────────────────────────────────────────────
# Dataset loaders (thin wrappers – datasets library required)
# ─────────────────────────────────────────────────────────────────────────────

def _load_infinitebench(task: str):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets  # required for evaluation")

    ds = load_dataset("xinrongzhang2022/InfiniteBench", trust_remote_code=True)
    return ds[task]


def _load_longbench(task: str):
    try:
        from datasets import load_dataset
    except ImportError:
        sys.exit("pip install datasets  # required for evaluation")

    ds = load_dataset("THUDM/LongBench", task, split="test", trust_remote_code=True)
    return ds


# ─────────────────────────────────────────────────────────────────────────────
# Post-processing helpers (from original repo)
# ─────────────────────────────────────────────────────────────────────────────

def _postprocess(pred: str, task: str) -> str:
    """Minimal clean-up matching the original InfLLM benchmark scripts."""
    pred = pred.strip()

    # For multiple-choice tasks keep only the first letter
    if task in {
        "kv_retrieval",
        "choice_eng",
        "choice_chi",
        "math_calc",
    }:
        m = re.search(r"[A-Da-d]", pred)
        if m:
            return m.group().upper()

    # For number-retrieval tasks keep only digits / decimal
    if task in {"number_string", "passkey"}:
        m = re.search(r"\d[\d\s,]*", pred)
        if m:
            return m.group().strip()

    return pred


# ─────────────────────────────────────────────────────────────────────────────
# InfiniteBench task configs
# ─────────────────────────────────────────────────────────────────────────────

_INFINITEBENCH_TASKS: Dict[str, Dict[str, Any]] = {
    "passkey":          {"prompt_key": "context", "answer_key": "answer", "max_new": 6},
    "number_string":    {"prompt_key": "context", "answer_key": "answer", "max_new": 12},
    "kv_retrieval":     {"prompt_key": "context", "answer_key": "answer", "max_new": 50},
    "longbook_sum_eng": {"prompt_key": "context", "answer_key": "answer", "max_new": 1200},
    "longbook_choice_eng": {"prompt_key": "context", "answer_key": "answer", "max_new": 20},
    "longbook_qa_eng":  {"prompt_key": "context", "answer_key": "answer", "max_new": 40},
    "math_calc":        {"prompt_key": "context", "answer_key": "answer", "max_new": 32000},
    "code_run":         {"prompt_key": "context", "answer_key": "answer", "max_new": 5},
    "code_debug":       {"prompt_key": "context", "answer_key": "answer", "max_new": 5},
}


# ─────────────────────────────────────────────────────────────────────────────
# Main evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def run_eval(args: argparse.Namespace) -> None:
    # ── Build config ──────────────────────────────────────────────────────────
    inf_cfg = InfLLMConfig(
        n_init=args.n_init,
        n_local=args.n_local,
        block_size=args.block_size,
        topk=args.topk,
        repr_topk=args.repr_topk,
        max_cached_block=args.max_cached_block,
        exc_block_size=args.exc_block_size,
        pin_memory=not args.no_pin_memory,
    )

    # ── Load model ────────────────────────────────────────────────────────────
    print(f"Loading {args.model} …")
    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        attn_implementation="eager",
        torch_dtype=torch.bfloat16,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    patch_model(model, inf_cfg, verbose=args.verbose)
    print("Model patched with InfLLM attention.")

    generator = InfLLMGenerator(model, tokenizer, inf_cfg)

    # ── Load dataset ──────────────────────────────────────────────────────────
    if args.bench == "infinitebench":
        dataset = _load_infinitebench(args.task)
        task_cfg = _INFINITEBENCH_TASKS.get(args.task, {})
        max_new = task_cfg.get("max_new", args.max_new_tokens)
    elif args.bench == "longbench":
        dataset = _load_longbench(args.task)
        max_new = args.max_new_tokens
    else:
        sys.exit(f"Unknown benchmark: {args.bench}")

    # ── Output file ───────────────────────────────────────────────────────────
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    preds: List[Dict[str, Any]] = []
    t0 = time.time()

    for i, sample in enumerate(dataset):
        if args.max_samples and i >= args.max_samples:
            break

        context = sample.get("context", sample.get("input", ""))
        answer  = sample.get("answer", sample.get("answers", ""))

        prompt = _build_prompt(args.conv_type, context)

        pred_raw = generator.generate(
            prompt,
            max_new_tokens=max_new,
            do_sample=False,
        )
        pred = _postprocess(pred_raw, args.task)

        preds.append({"id": i, "pred": pred, "answer": answer})

        if (i + 1) % 10 == 0:
            elapsed = time.time() - t0
            print(f"  [{i+1}/{len(dataset)}]  {elapsed:.1f}s  pred={pred!r}")

    with open(out_path, "w") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")

    print(f"\nSaved {len(preds)} predictions → {out_path}")


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────

def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="InfLLM evaluation (Transformers 5)")

    # Model
    p.add_argument("--model",     required=True, help="HF model path or name")
    p.add_argument("--conv_type", default="plain",
                   choices=["plain", "llama3-inst", "mistral-inst", "qwen2-inst"])

    # Benchmark
    p.add_argument("--bench", required=True, choices=["infinitebench", "longbench"])
    p.add_argument("--task",  required=True)
    p.add_argument("--output", default="results/predictions.jsonl")
    p.add_argument("--max_samples", type=int, default=None)
    p.add_argument("--max_new_tokens", type=int, default=128)

    # InfLLM config
    p.add_argument("--n_init",          type=int, default=128)
    p.add_argument("--n_local",         type=int, default=4096)
    p.add_argument("--block_size",      type=int, default=128)
    p.add_argument("--topk",            type=int, default=16)
    p.add_argument("--repr_topk",       type=int, default=4)
    p.add_argument("--max_cached_block",type=int, default=32)
    p.add_argument("--exc_block_size",  type=int, default=512)
    p.add_argument("--no_pin_memory",   action="store_true")

    p.add_argument("--verbose", action="store_true")

    return p


if __name__ == "__main__":
    run_eval(_parser().parse_args())
