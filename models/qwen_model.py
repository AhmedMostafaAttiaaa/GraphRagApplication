"""
models/qwen_model.py — Singleton loader for Qwen2.5-7B-Instruct-1M
Used for graph-building / relation extraction prompts.
"""

from __future__ import annotations
import threading
from loguru import logger

from config import QWEN_CONFIG

_lock = threading.Lock()
_model = None
_tokenizer = None


def get_qwen():
    """Returns (model, tokenizer) — loads once, reuses thereafter."""
    global _model, _tokenizer
    if _model is not None:
        return _model, _tokenizer

    with _lock:
        if _model is not None:
            return _model, _tokenizer

        logger.info("Loading Qwen model from local path…")
        from transformers import AutoModelForCausalLM, AutoTokenizer

        _tokenizer = AutoTokenizer.from_pretrained(
            QWEN_CONFIG["tokenizer_name"],
            use_fast=True,
            trust_remote_code=True,
        )

        _model = AutoModelForCausalLM.from_pretrained(
            QWEN_CONFIG["model_path"],
            torch_dtype="auto",
            device_map="auto",
            local_files_only=True,
        )
        _model.eval()
        logger.info("Qwen model ready.")
    return _model, _tokenizer


def qwen_generate(prompt: str,
                  system: str = "You are a helpful assistant.",
                  max_new_tokens: int = QWEN_CONFIG["max_new_tokens"]) -> str:
    """
    Run a single-turn chat completion with Qwen.
    Returns the assistant reply as a string.
    """
    model, tokenizer = get_qwen()

    messages = [
        {"role": "system", "content": system},
        {"role": "user",   "content": prompt},
    ]

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer([text], return_tensors="pt").to(model.device)

    import torch
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=QWEN_CONFIG["temperature"],
            do_sample=QWEN_CONFIG["temperature"] > 0,
            pad_token_id=tokenizer.eos_token_id,
        )

    # Strip the input tokens
    generated = output_ids[0][inputs["input_ids"].shape[1]:]
    return tokenizer.decode(generated, skip_special_tokens=True).strip()
