"""
Module: core/llm.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Interface with local Ollama instance (qwen2.5:7b-instruct) for structured
JSON information extraction and natural language verification.
"""
from __future__ import annotations

import json
import re
from typing import Any, Dict, List, Optional

import httpx
import ollama

from config import OLLAMA_BASE_URL, OLLAMA_MODEL

_FENCE_RE = re.compile(r"^\s*```(?:json)?\s*(.*?)\s*```\s*$", re.DOTALL | re.IGNORECASE)


class LLMError(RuntimeError):
    """Base exception raised when an Ollama LLM call fails."""


class LLMConnectionError(LLMError):
    """Raised when the local Ollama server cannot be reached or times out."""


class LLMResponseError(LLMError):
    """Raised when Ollama returns an error or invalid/non-JSON response."""


def parse_json_object(raw_text: str) -> Dict[str, Any]:
    """Parse a JSON object from model output, stripping optional markdown fences."""
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise LLMResponseError("LLM returned an empty response instead of JSON.")

    cleaned = raw_text.strip()
    fence_match = _FENCE_RE.match(cleaned)
    if fence_match:
        cleaned = fence_match.group(1).strip()

    parsed: Any
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start != -1 and end > start:
            try:
                parsed = json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError as inner_exc:
                raise LLMResponseError(
                    f"LLM returned invalid JSON: {inner_exc.msg}"
                ) from inner_exc
        else:
            raise LLMResponseError(f"LLM returned invalid JSON: {exc.msg}") from exc

    if not isinstance(parsed, dict):
        raise LLMResponseError(
            f"Expected JSON object from LLM, got {type(parsed).__name__}."
        )
    return parsed


def _extract_content(response: Any) -> str:
    """Extract text content from an Ollama chat response object or mapping."""
    if isinstance(response, dict):
        message = response.get("message")
        if isinstance(message, dict) and isinstance(message.get("content"), str):
            return message["content"]
        if isinstance(response.get("response"), str):
            return response["response"]
    else:
        message = getattr(response, "message", None)
        content = getattr(message, "content", None)
        if isinstance(content, str):
            return content

    raise LLMResponseError("Unexpected response structure from Ollama.")


def chat_json(
    prompt: str,
    system_prompt: Optional[str] = None,
    *,
    model: str = OLLAMA_MODEL,
    base_url: str = OLLAMA_BASE_URL,
    timeout: Optional[float] = 60.0,
) -> Dict[str, Any]:
    """
    Send a deterministic (temperature=0) prompt to Ollama and return parsed JSON.

    Args:
        prompt: User prompt text.
        system_prompt: Optional system instruction text.
        model: Ollama model name (defaults to config.OLLAMA_MODEL).
        base_url: Ollama server URL (defaults to config.OLLAMA_BASE_URL).
        timeout: Request timeout in seconds.

    Returns:
        Parsed JSON object as a Python dictionary.

    Raises:
        LLMConnectionError: If the Ollama server cannot be reached or times out.
        LLMResponseError: If Ollama returns an error or invalid JSON.
    """
    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        client = ollama.Client(host=base_url, timeout=timeout)
        response = client.chat(
            model=model,
            messages=messages,
            format="json",
            options={"temperature": 0},
        )
    except (
        ConnectionError,
        TimeoutError,
        OSError,
        httpx.HTTPError,
        ollama.RequestError,
    ) as exc:
        raise LLMConnectionError(
            f"Failed to connect to Ollama at {base_url}: {exc}"
        ) from exc
    except ollama.ResponseError as exc:
        raise LLMResponseError(
            f"Ollama returned an error for model '{model}': {exc}"
        ) from exc

    raw_content = _extract_content(response)
    return parse_json_object(raw_content)
