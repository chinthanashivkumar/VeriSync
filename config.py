"""
VeriSync Configuration Module.
Centralizes paths, model configs, and runtime defaults.
"""
import os
from pathlib import Path

# Base Paths
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
CIRCULARS_DIR = DATA_DIR / "circulars"
STORE_DIR = BASE_DIR / "store"
CHROMA_DIR = STORE_DIR / "chroma"

# Ensure runtime directories exist
CIRCULARS_DIR.mkdir(parents=True, exist_ok=True)
STORE_DIR.mkdir(parents=True, exist_ok=True)

# LLM & Embedding Settings
DEFAULT_OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_OLLAMA_MODEL = "qwen2.5:7b-instruct"
DEFAULT_OLLAMA_TIMEOUT_SECONDS = 180.0
DEFAULT_OLLAMA_KEEP_ALIVE = "10m"
DEFAULT_OLLAMA_NUM_PREDICT = 256
DEFAULT_OLLAMA_NUM_CTX = 2048


def get_ollama_base_url() -> str:
    """Return configured Ollama server URL from env or default."""
    return os.getenv("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL


def get_ollama_model() -> str:
    """Return configured Ollama model name from env or default."""
    return os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL


def _parse_positive_number(env_name: str, default: float, cast):
    """Read a positive numeric setting from environment or return default."""
    raw = os.getenv(env_name, "").strip()
    if not raw:
        return default
    try:
        value = cast(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid {env_name}='{raw}': expected a positive number."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"Invalid {env_name}='{raw}': must be greater than 0."
        )
    return value


def get_ollama_timeout_seconds() -> float:
    """Return configured Ollama timeout in seconds (positive float)."""
    return float(
        _parse_positive_number(
            "OLLAMA_TIMEOUT_SECONDS", DEFAULT_OLLAMA_TIMEOUT_SECONDS, float
        )
    )


def get_ollama_keep_alive() -> str:
    """Return Ollama keep_alive duration so models stay warm across requests."""
    return os.getenv("OLLAMA_KEEP_ALIVE", "").strip() or DEFAULT_OLLAMA_KEEP_ALIVE


def get_ollama_num_predict() -> int:
    """Return max output tokens for structured JSON responses."""
    return int(
        _parse_positive_number(
            "OLLAMA_NUM_PREDICT", DEFAULT_OLLAMA_NUM_PREDICT, int
        )
    )


def get_ollama_num_ctx() -> int:
    """Return context window size for Ollama requests."""
    return int(
        _parse_positive_number("OLLAMA_NUM_CTX", DEFAULT_OLLAMA_NUM_CTX, int)
    )


OLLAMA_BASE_URL = get_ollama_base_url()
OLLAMA_MODEL = get_ollama_model()
OLLAMA_TIMEOUT_SECONDS = get_ollama_timeout_seconds()
OLLAMA_KEEP_ALIVE = get_ollama_keep_alive()
OLLAMA_NUM_PREDICT = get_ollama_num_predict()
OLLAMA_NUM_CTX = get_ollama_num_ctx()
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Retrieval Settings
DEFAULT_TOP_K = 5
