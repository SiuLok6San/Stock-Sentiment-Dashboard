import json
from datetime import timezone
from dateutil import parser as dateparser
from pydantic import ValidationError

from config import SETTINGS
from core.llm_client import ollama_chat
from core.sentiment_schema import SentimentResult
from core.utils import sha256_hex

SYSTEM = """You are a professional financial news sentiment analyst.
Return ONLY valid JSON. No markdown. No extra text.
Keep numeric ranges correct:
- relevance: 0..1
- sentiment_score: -1..1
- confidence: 0..1
Choose neutral with lower confidence if uncertain.
"""

USER_TMPL = """
Analyze the following news item for ticker: {ticker}

Headline: {title}
Source: {source}
Published: {published}
URL: {link}
Snippet: {summary}

Return JSON with fields:
ticker, headline, source, published_at, url,
relevance (0..1),
sentiment_label (positive|neutral|negative),
sentiment_score (-1..1),
confidence (0..1),
impact_horizon (intraday|short_term|medium_term|long_term),
aspects (object of aspect->score -1..1),
key_risks (list),
key_opportunities (list),
summary_bullets (3-5 items),
evidence_spans (list of short phrases from headline/snippet)
"""

def normalize_time(published):
    if not published:
        return None
    try:
        dt = dateparser.parse(str(published))
        if not dt.tzinfo:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.isoformat()
    except Exception:
        return str(published)

def make_item_hash(ticker: str, item: dict) -> str:
    return sha256_hex(f"{ticker}||{item.get('title','')}||{item.get('link','')}||{item.get('published','')}")

def _messages(ticker: str, item: dict):
    published_iso = normalize_time(item.get("published"))
    user = USER_TMPL.format(
        ticker=ticker,
        title=item.get("title", ""),
        source=item.get("source", "") or "",
        published=published_iso,
        link=item.get("link", ""),
        summary=item.get("summary", "") or "",
    )
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user},
    ]

def analyze_one(ticker: str, item: dict) -> SentimentResult:
    m = _messages(ticker, item)
    out = ollama_chat(m, temperature=SETTINGS.LLM_TEMPERATURE)

    # attempt 1
    try:
        data = json.loads(out)
        return SentimentResult.model_validate(data)
    except Exception:
        pass

    # attempt 2 (repair)
    fix = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Repair your previous output to be valid JSON matching the schema. Return ONLY JSON."},
        {"role": "assistant", "content": out},
    ]
    out2 = ollama_chat(fix, temperature=0.0)
    data2 = json.loads(out2)
    return SentimentResult.model_validate(data2)
