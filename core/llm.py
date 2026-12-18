"""
Module: core/llm.py
Owner: P3 (LLM/claims/verifier)

Purpose:
Interface with local Ollama instance (configured via config.OLLAMA_MODEL) for
structured JSON information extraction and natural language verification.
"""
from __future__ import annotations

import json
import logging
import os
import re
import socket
import threading
import time
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse, urlunparse

import httpx
import ollama

import config

logger = logging.getLogger(__name__)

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

MAX_JSON_RETRIES = 1
_REAL_OLLAMA_CLIENT_CLS = ollama.Client
_CLIENT_CACHE: Dict[tuple[str, float], Any] = {}
_CLIENT_LOCK = threading.Lock()


def _fast_connect_url(base_url: str) -> str:
    """Avoid Windows localhost IPv6 (::1) 2s fallback delay when 127.0.0.1 accepts directly."""
    parsed = urlparse(base_url)
    if (parsed.hostname or "").lower() != "localhost":
        return base_url
    port = parsed.port or (443 if parsed.scheme == "https" else 80)
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=0.05):
            netloc = f"127.0.0.1:{port}" if parsed.port else "127.0.0.1"
            return urlunparse(parsed._replace(netloc=netloc))
    except OSError:
        return base_url


def _get_ollama_client(base_url: str, timeout: float) -> Any:
    """Reuse persistent Ollama client in production; respect monkeypatches in tests."""
    if ollama.Client is not _REAL_OLLAMA_CLIENT_CLS:
        return ollama.Client(host=base_url, timeout=timeout)
    effective_url = _fast_connect_url(base_url)
    key = (effective_url, timeout)
    with _CLIENT_LOCK:
        client = _CLIENT_CACHE.get(key)
        if client is None:
            client = _REAL_OLLAMA_CLIENT_CLS(host=effective_url, timeout=timeout)
            _CLIENT_CACHE[key] = client
    return client


def _evict_cached_client(base_url: str, timeout: float) -> None:
    """Drop cached client after connection failure so the next call reconnects cleanly."""
    if ollama.Client is not _REAL_OLLAMA_CLIENT_CLS:
        return
    parsed = urlparse(base_url)
    candidates = {(base_url, timeout)}
    if (parsed.hostname or "").lower() == "localhost":
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        netloc = f"127.0.0.1:{port}" if parsed.port else "127.0.0.1"
        candidates.add((urlunparse(parsed._replace(netloc=netloc)), timeout))
    with _CLIENT_LOCK:
        for key in candidates:
            _CLIENT_CACHE.pop(key, None)


def warmup_model(
    *,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    timeout: Optional[float] = None,
    num_ctx: Optional[int] = None,
    keep_alive: Optional[str] = None,
) -> bool:
    """Pre-load the configured Ollama model and KV cache without generating tokens."""
    resolved_model = _resolve_model(model)
    resolved_base_url = _resolve_base_url(base_url)
    resolved_timeout = _resolve_timeout(timeout)
    resolved_num_ctx = _resolve_num_ctx(num_ctx)
    resolved_keep_alive = _resolve_str_setting(
        keep_alive,
        "OLLAMA_KEEP_ALIVE",
        OLLAMA_KEEP_ALIVE,
        _INITIAL_KEEP_ALIVE,
        "OLLAMA_KEEP_ALIVE",
        config.get_ollama_keep_alive,
    )
    client = _get_ollama_client(resolved_base_url, resolved_timeout)
    try:
        client.chat(
            model=resolved_model,
            messages=[],
            keep_alive=resolved_keep_alive,
            options={"num_ctx": resolved_num_ctx},
        )
        return True
    except Exception as exc:
        _evict_cached_client(resolved_base_url, resolved_timeout)
        logger.warning("Ollama warmup failed for model '%s': %s", resolved_model, exc)
        return False

_RETRY_SYSTEM_SUFFIX = (
    "CRITICAL: Respond with ONLY one valid RFC 8259 JSON object matching the schema. "
    "Separate all fields with commas, escape any internal double quotes as \\\", and emit no prose."
)

_DEFAULT_RETRY_PROMPT = (
    "Your previous reply was not valid JSON matching the required schema. "
    "Return ONLY one valid JSON object matching the schema with proper commas and escaped quotes."
)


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


def _resolve_num_ctx(num_ctx: Optional[int]) -> int:
    return int(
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
    retry_prompt: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Send a deterministic (temperature=0) prompt to Ollama and return parsed JSON.

    On malformed JSON output, logs the raw model reply and parsing error and
    retries Ollama generation at most once using format="json" and a stricter
    JSON prompt.

    Args:
        prompt: User prompt text.
        system_prompt: Optional system instruction text.
        model: Ollama model name (defaults to OLLAMA_MODEL env var or config).
        base_url: Ollama server URL (defaults to OLLAMA_BASE_URL env var or config).
        timeout: Request timeout in seconds (defaults to OLLAMA_TIMEOUT_SECONDS or 180s).
        num_predict: Max tokens to generate for structured JSON output.
        num_ctx: Context window size for the request.
        keep_alive: Duration Ollama keeps the model loaded in memory.
        retry_prompt: Optional stricter instruction appended on JSON parse retry.

    Returns:
        Parsed JSON object as a Python dictionary.

    Raises:
        LLMConnectionError: If the Ollama server cannot be reached or times out.
        LLMResponseError: If Ollama returns an error or invalid JSON after retry.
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
    resolved_num_ctx = _resolve_num_ctx(num_ctx)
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

    client = _get_ollama_client(resolved_base_url, resolved_timeout)
    gen_elapsed = 0.0
    parse_elapsed = 0.0
    retried = False
    status = "error"

    def _call_client(call_messages: List[Dict[str, str]]) -> Any:
        nonlocal gen_elapsed
        gen_start = time.perf_counter()
        try:
            return client.chat(
                model=resolved_model,
                messages=call_messages,
                format="json",
                keep_alive=resolved_keep_alive,
                options={
                    "temperature": 0,
                    "num_predict": resolved_num_predict,
                    "num_ctx": resolved_num_ctx,
                },
            )
        except (TimeoutError, httpx.TimeoutException) as exc:
            _evict_cached_client(resolved_base_url, resolved_timeout)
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
            _evict_cached_client(resolved_base_url, resolved_timeout)
            raise LLMConnectionError(
                f"Failed to connect to Ollama at {resolved_base_url}: {exc}. "
                "Verify that the local Ollama service is running."
            ) from exc
        except ollama.ResponseError as exc:
            raise LLMResponseError(
                f"Ollama returned an error for model '{resolved_model}': {exc}"
            ) from exc
        finally:
            gen_elapsed += time.perf_counter() - gen_start

    try:
        response = _call_client(messages)

        parse_start = time.perf_counter()
        raw_content: Optional[str] = None
        try:
            raw_content = _extract_content(response)
            parsed = parse_json_object(raw_content)
            parse_elapsed += time.perf_counter() - parse_start
            status = "succeeded_first_attempt"
            return parsed
        except LLMResponseError as first_exc:
            parse_elapsed += time.perf_counter() - parse_start
            logger.warning(
                "Malformed LLM JSON on attempt 1 (model=%s): %s | raw_reply=%r",
                resolved_model,
                first_exc,
                raw_content if raw_content is not None else repr(response),
            )

            retried = True
            strict_system = (
                f"{system_prompt}\n\n{_RETRY_SYSTEM_SUFFIX}"
                if system_prompt
                else _RETRY_SYSTEM_SUFFIX
            )
            strict_suffix = (
                retry_prompt.strip()
                if retry_prompt and retry_prompt.strip()
                else _DEFAULT_RETRY_PROMPT
            )
            retry_messages = [
                {"role": "system", "content": strict_system},
                {"role": "user", "content": f"{prompt}\n\n{strict_suffix}"},
            ]
            retry_response = _call_client(retry_messages)

            retry_parse_start = time.perf_counter()
            retry_raw: Optional[str] = None
            try:
                retry_raw = _extract_content(retry_response)
                retry_parsed = parse_json_object(retry_raw)
                parse_elapsed += time.perf_counter() - retry_parse_start
                status = "succeeded_on_retry"
                return retry_parsed
            except LLMResponseError as retry_exc:
                parse_elapsed += time.perf_counter() - retry_parse_start
                status = "failed_after_retry"
                logger.warning(
                    "Malformed LLM JSON on retry attempt 2 (model=%s): %s | raw_reply=%r",
                    resolved_model,
                    retry_exc,
                    retry_raw if retry_raw is not None else repr(retry_response),
                )
                raise
    finally:
        logger.info(
            "[P3 TIMING] Ollama generation: %.2f seconds (model=%s, retried=%s)",
            gen_elapsed,
            resolved_model,
            retried,
        )
        logger.info(
            "[P3 TIMING] JSON parsing/retry: %.2f seconds (model=%s, retried=%s, status=%s)",
            parse_elapsed,
            resolved_model,
            retried,
            status,
        )
