import pandas as pd
from core.sentiment_schema import SentimentResult

def to_dataframe(results: list[SentimentResult]) -> pd.DataFrame:
    rows = []
    for r in results:
        rows.append({
            "published_at": r.published_at,
            "headline": r.headline,
            "source": r.source,
            "sentiment_label": r.sentiment_label,
            "sentiment_score": r.sentiment_score,
            "confidence": r.confidence,
            "relevance": r.relevance,
            "impact_horizon": r.impact_horizon,
            "url": r.url,
        })
    df = pd.DataFrame(rows)
    if not df.empty:
        df["published_at"] = pd.to_datetime(df["published_at"], errors="coerce")
        df = df.sort_values("published_at", ascending=False)
    return df

def aggregate_score(df: pd.DataFrame) -> float:
    if df.empty:
        return 0.0
    w = (df["confidence"].fillna(0.5) * df["relevance"].fillna(0.5)).clip(0, 1)
    s = df["sentiment_score"].fillna(0.0).clip(-1, 1)
    denom = float(w.sum())
    return float((s * w).sum() / denom) if denom > 1e-9 else 0.0
