from dataclasses import dataclass
import os
from dotenv import load_dotenv

load_dotenv()

def _get_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, str(default)))
    except Exception:
        return default

def _get_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except Exception:
        return default

@dataclass(frozen=True)
class Settings:
    # Use 127.0.0.1 to avoid macOS IPv6 localhost issues
    OLLAMA_BASE_URL: str = os.getenv("OLLAMA_BASE_URL", "http://127.0.0.1:11434").strip()
    OLLAMA_MODEL: str = os.getenv("OLLAMA_MODEL", "llama3").strip()
    OLLAMA_API_KEY: str = os.getenv("OLLAMA_API_KEY", "").strip()

    DB_PATH: str = os.getenv("DB_PATH", "data/app.db")

    NEWS_FETCH_TTL_MINUTES: int = _get_int("NEWS_FETCH_TTL_MINUTES", 10)
    MAX_NEWS_ITEMS: int = _get_int("MAX_NEWS_ITEMS", 30)

    LLM_TEMPERATURE: float = _get_float("LLM_TEMPERATURE", 0.2)
    LLM_TIMEOUT_SECONDS: int = _get_int("LLM_TIMEOUT_SECONDS", 180)

    DEFAULT_QUERY_SUFFIX: str = os.getenv("DEFAULT_QUERY_SUFFIX", "stock").strip()

    MAX_WORKERS: int = _get_int("MAX_WORKERS", 4)

SETTINGS = Settings()
