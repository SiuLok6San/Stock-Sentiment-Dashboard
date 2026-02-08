import requests
from tenacity import retry, stop_after_attempt, wait_exponential, retry_if_exception_type
from config import SETTINGS

class OllamaUnavailable(RuntimeError):
    pass

def _headers() -> dict:
    h = {"Content-Type": "application/json"}
    if SETTINGS.OLLAMA_API_KEY:
        # gateway/proxy usually expects Bearer auth
        h["Authorization"] = f"Bearer {SETTINGS.OLLAMA_API_KEY}"
    return h

def ollama_healthcheck() -> tuple[bool, str]:
    """
    Returns (ok, detail).
    """
    try:
        r = requests.get(f"{SETTINGS.OLLAMA_BASE_URL}/api/tags", headers=_headers(), timeout=6)
        if r.status_code == 200:
            return True, "OK"
        return False, f"HTTP {r.status_code}: {r.text[:200]}"
    except Exception as e:
        return False, repr(e)

@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=0.7, min=0.7, max=6),
    retry=retry_if_exception_type((requests.RequestException, OllamaUnavailable)),
)
def ollama_chat(messages, temperature: float):
    url = f"{SETTINGS.OLLAMA_BASE_URL}/api/chat"
    payload = {
        "model": SETTINGS.OLLAMA_MODEL,
        "messages": messages,
        "options": {"temperature": temperature},
        "stream": False
    }
    r = requests.post(url, json=payload, headers=_headers(), timeout=SETTINGS.LLM_TIMEOUT_SECONDS)
    if r.status_code != 200:
        raise OllamaUnavailable(f"HTTP {r.status_code}: {r.text[:500]}")
    data = r.json()
    # robust extraction
    msg = data.get("message", {}) or {}
    content = msg.get("content", "")
    return content
