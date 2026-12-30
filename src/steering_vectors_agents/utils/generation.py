"""Helpers for reading model output."""

from __future__ import annotations

from typing import Any

import torch


def decode_reply(tokenizer: Any, output_ids: torch.Tensor, input_ids: torch.Tensor) -> str:
    """Decode only what the model generated, without the prompt."""
    # Don't go back to splitting on "assistant". The word shows up in system prompts
    # and in replies, and that's how the December 2025 numbers went wrong.
    return tokenizer.decode(output_ids[input_ids.shape[-1] :], skip_special_tokens=True).strip()
