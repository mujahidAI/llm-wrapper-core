"""Utility helpers for token estimation and response parsing.

These are intentionally simple — production systems would use tiktoken or
the model's own tokenizer, but a character-based heuristic is transparent
and sufficient for educational purposes.
"""

from __future__ import annotations

import json
import logging
from typing import Any

logger = logging.getLogger(__name__)

# ---- Token estimation ----
# Groq (and OpenAI-compatible APIs) count tokens using BPE tokenizers.
# A common rule of thumb for English text is ~4 characters per token.
# This is imprecise — it under-counts for code and over-counts for short
# words — but it keeps the wrapper dependency-free and the logic obvious.
CHARS_PER_TOKEN_ESTIMATE: int = 4


def estimate_tokens(text: str) -> int:
    """Estimate the number of tokens in a string.

    Args:
        text: The text to estimate tokens for.

    Returns:
        Approximate token count based on character length.
    """
    return max(1, len(text) // CHARS_PER_TOKEN_ESTIMATE)


def estimate_messages_tokens(messages: list[dict[str, str]]) -> int:
    """Estimate total tokens across a list of chat messages.

    Each message adds a small overhead (~4 tokens) for role markers and
    formatting that the API injects around every message.

    Args:
        messages: List of message dicts with 'role' and 'content' keys.

    Returns:
        Approximate total token count for the full message list.
    """
    total = 0
    for msg in messages:
        # Content tokens + ~4 overhead tokens per message for role/formatting
        total += estimate_tokens(msg.get("content", "")) + 4
    return total


# ---- Response parsing ----


def parse_json_response(text: str) -> dict[str, Any]:
    """Parse a string as JSON, stripping markdown fences if present.

    LLMs sometimes wrap JSON in ```json ... ``` code fences even when
    asked not to. This function handles that gracefully.

    Args:
        text: Raw text from the LLM that should contain JSON.

    Returns:
        Parsed JSON as a Python dict.

    Raises:
        ValueError: If the text cannot be parsed as valid JSON.
    """
    cleaned = text.strip()

    # Strip markdown code fences that models occasionally add
    if cleaned.startswith("```"):
        lines = cleaned.split("\n")
        # Remove opening fence (e.g., ```json) and closing fence (```)
        lines = [ln for ln in lines if not ln.strip().startswith("```")]
        cleaned = "\n".join(lines).strip()

    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        logger.debug("Failed to parse JSON from LLM response: %s", text[:200])
        raise ValueError(f"LLM response is not valid JSON: {exc.args[0]}") from exc

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected a JSON object, got {type(parsed).__name__}")

    return parsed
