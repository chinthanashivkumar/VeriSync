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


def get_ollama_base_url() -> str:
    """Return configured Ollama server URL from env or default."""
    return os.getenv("OLLAMA_BASE_URL", "").strip() or DEFAULT_OLLAMA_BASE_URL


def get_ollama_model() -> str:
    """Return configured Ollama model name from env or default."""
    return os.getenv("OLLAMA_MODEL", "").strip() or DEFAULT_OLLAMA_MODEL


def get_ollama_timeout_seconds() -> float:
    """Return configured Ollama timeout in seconds (positive float)."""
    raw = os.getenv("OLLAMA_TIMEOUT_SECONDS", "").strip()
    if not raw:
        return DEFAULT_OLLAMA_TIMEOUT_SECONDS
    try:
        value = float(raw)
    except ValueError as exc:
        raise ValueError(
            f"Invalid OLLAMA_TIMEOUT_SECONDS='{raw}': expected a positive number."
        ) from exc
    if value <= 0:
        raise ValueError(
            f"Invalid OLLAMA_TIMEOUT_SECONDS='{raw}': must be greater than 0."
        )
    return value


OLLAMA_BASE_URL = get_ollama_base_url()
OLLAMA_MODEL = get_ollama_model()
OLLAMA_TIMEOUT_SECONDS = get_ollama_timeout_seconds()
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Retrieval Settings
DEFAULT_TOP_K = 5
