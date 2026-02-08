from fastapi import FastAPI
from pydantic import BaseModel
import json

from config import SETTINGS
from core.cache_store import init_db, get_sentiment, upsert_sentiment
from core.news_fetcher import fetch_news
from core.analyzer import analyze_one, make_item_hash
from core.utils import now_iso
from core.llm_client import ollama_healthcheck

app = FastAPI(title="Local Stock News Sentiment API")
init_db()

class AnalyzeReq(BaseModel):
    ticker: str
    query_suffix: str | None = None
    limit: int = 20

@app.get("/health")
def health():
    ok, detail = ollama_healthcheck()
    return {"ok": ok, "detail": detail, "base": SETTINGS.OLLAMA_BASE_URL, "model": SETTINGS.OLLAMA_MODEL}

@app.post("/analyze")
def analyze(req: AnalyzeReq):
    ticker = req.ticker.strip()
    query = f"{ticker} {(req.query_suffix or SETTINGS.DEFAULT_QUERY_SUFFIX).strip()}".strip()
    news = fetch_news(query, limit=req.limit)

    items = []
    for item in news:
        h = make_item_hash(ticker, item)
        cached = get_sentiment(h)
        if cached:
            items.append(json.loads(cached))
            continue

        r = analyze_one(ticker, item)
        payload = r.model_dump()
        items.append(payload)
        upsert_sentiment(
            item_hash=h,
            ticker=ticker,
            url=r.url,
            published_at=r.published_at or "",
            json_str=json.dumps(payload, ensure_ascii=False),
            created_at=now_iso()
        )

    return {"ticker": ticker, "query": query, "count": len(items), "items": items}
