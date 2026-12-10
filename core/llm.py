"""
Module: core/llm.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Interface with local Ollama instance (configured via config.OLLAMA_MODEL) for
structured JSON information extraction and natural language verification.
"""
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional

import httpx
import ollama

import config

OLLAMA_BASE_URL = config.OLLAMA_BASE_URL
OLLAMA_MODEL = config.OLLAMA_MODEL
OLLAMA_TIMEOUT_SECONDS = config.OLLAMA_TIMEOUT_SECONDS
OLLAMA_KEEP_ALIVE = config.OLLAMA_KEEP_ALIVE
OLLAMA_NUM_PREDICT = config.OLLAMA_NUM_PREDICT
OLLAMA_NUM_CTX = config.OLLAMA_NUM_CTX

_INITIAL_BASE_URL = OLLAMA_BASE_URL
_INITIAL_MODEL = OLLAMA_MODEL
_INITIAL_TIMEOUT_SECONDS = OLLAMA_TIMEOUT_SECONDS
_INITIAL_KEEP_ALIVE = OLLAMA_KEEP_ALIVE
_INITIAL_NUM_PREDICT = OLLAMA_NUM_PREDICT
_INITIAL_NUM_CTX = OLLAMA_NUM_CTX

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


def _resolve_str_setting(
    explicit: Optional[str],
    env_name: str,
    local_val: str,
    initial_val: str,
    config_attr: str,
    config_getter,
) -> str:
    """Resolve a string setting from explicit arg, env var, patched attr, or config."""
    if explicit is not None:
        cleaned = str(explicit).strip()
        if cleaned:
            return cleaned
    env_val = os.getenv(env_name, "").strip()
    if env_val:
        return env_val
    if local_val != initial_val:
        return local_val
    cfg_val = getattr(config, config_attr)
    if cfg_val != initial_val:
        return cfg_val
    return config_getter()


def _resolve_num_setting(
    explicit: Optional[float],
    env_name: str,
    local_val: float,
    initial_val: float,
    config_attr: str,
    config_getter,
    cast,
):
    """Resolve a positive numeric setting from explicit arg, env var, or config."""
    if explicit is not None:
        value = cast(explicit)
    elif os.getenv(env_name, "").strip():
        value = config_getter()
    elif local_val != initial_val:
        value = cast(local_val)
    elif getattr(config, config_attr) != initial_val:
        value = cast(getattr(config, config_attr))
    else:
        value = config_getter()

    if value <= 0:
        raise ValueError(f"{env_name} must be greater than 0, got {value}.")
    return value


def _resolve_model(model: Optional[str]) -> str:
    return _resolve_str_setting(
        model, "OLLAMA_MODEL", OLLAMA_MODEL, _INITIAL_MODEL, "OLLAMA_MODEL", config.get_ollama_model
    )


def _resolve_base_url(base_url: Optional[str]) -> str:
    return _resolve_str_setting(
        base_url, "OLLAMA_BASE_URL", OLLAMA_BASE_URL, _INITIAL_BASE_URL, "OLLAMA_BASE_URL", config.get_ollama_base_url
    )


def _resolve_timeout(timeout: Optional[float]) -> float:
    return float(
        _resolve_num_setting(
            timeout,
            "OLLAMA_TIMEOUT_SECONDS",
            OLLAMA_TIMEOUT_SECONDS,
            _INITIAL_TIMEOUT_SECONDS,
            "OLLAMA_TIMEOUT_SECONDS",
            config.get_ollama_timeout_seconds,
            float,
        )
    )


def chat_json(
    prompt: str,
    system_prompt: Optional[str] = None,
    *,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    num_predict: Optional[int] = None,
    num_ctx: Optional[int] = None,
    keep_alive: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send a deterministic (temperature=0) prompt to Ollama and return parsed JSON.

    Args:
        prompt: User prompt text.
        system_prompt: Optional system instruction text.
        model: Ollama model name (defaults to OLLAMA_MODEL env var or config).
        base_url: Ollama server URL (defaults to OLLAMA_BASE_URL env var or config).
        timeout: Request timeout in seconds (defaults to OLLAMA_TIMEOUT_SECONDS or 180s).
        num_predict: Max tokens to generate for structured JSON output.
        num_ctx: Context window size for the request.
        keep_alive: Duration Ollama keeps the model loaded in memory.

    Returns:
        Parsed JSON object as a Python dictionary.

    Raises:
        LLMConnectionError: If the Ollama server cannot be reached or times out.
        LLMResponseError: If Ollama returns an error or invalid JSON.
    """
    resolved_model = _resolve_model(model)
    resolved_base_url = _resolve_base_url(base_url)
    resolved_timeout = _resolve_timeout(timeout)
    resolved_num_predict = int(
        _resolve_num_setting(
            num_predict,
            "OLLAMA_NUM_PREDICT",
            OLLAMA_NUM_PREDICT,
            _INITIAL_NUM_PREDICT,
            "OLLAMA_NUM_PREDICT",
            config.get_ollama_num_predict,
            int,
        )
    )
    resolved_num_ctx = int(
        _resolve_num_setting(
            num_ctx,
            "OLLAMA_NUM_CTX",
            OLLAMA_NUM_CTX,
            _INITIAL_NUM_CTX,
            "OLLAMA_NUM_CTX",
            config.get_ollama_num_ctx,
            int,
        )
    )
    resolved_keep_alive = _resolve_str_setting(
        keep_alive,
        "OLLAMA_KEEP_ALIVE",
        OLLAMA_KEEP_ALIVE,
        _INITIAL_KEEP_ALIVE,
        "OLLAMA_KEEP_ALIVE",
        config.get_ollama_keep_alive,
    )

    messages: List[Dict[str, str]] = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": prompt})

    try:
        client = ollama.Client(host=resolved_base_url, timeout=resolved_timeout)
        response = client.chat(
            model=resolved_model,
            messages=messages,
            format="json",
            keep_alive=resolved_keep_alive,
            options={
                "temperature": 0,
                "num_predict": resolved_num_predict,
                "num_ctx": resolved_num_ctx,
            },
        )
    except (TimeoutError, httpx.TimeoutException) as exc:
        raise LLMConnectionError(
            f"Ollama request timed out after {resolved_timeout:g}s for model "
            f"'{resolved_model}' at {resolved_base_url}. "
            "Increase OLLAMA_TIMEOUT_SECONDS or switch OLLAMA_MODEL (e.g. "
            "qwen2.5:3b-instruct) for faster responses."
        ) from exc
    except (
        ConnectionError,
        OSError,
        httpx.HTTPError,
        ollama.RequestError,
    ) as exc:
        raise LLMConnectionError(
            f"Failed to connect to Ollama at {resolved_base_url}: {exc}. "
            "Verify that the local Ollama service is running."
        ) from exc
    except ollama.ResponseError as exc:
        raise LLMResponseError(
            f"Ollama returned an error for model '{resolved_model}': {exc}"
        ) from exc

    raw_content = _extract_content(response)
    return parse_json_object(raw_content)
