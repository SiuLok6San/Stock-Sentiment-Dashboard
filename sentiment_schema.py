from typing import Dict, List, Literal, Optional
from pydantic import BaseModel, Field

SentimentLabel = Literal["positive", "neutral", "negative"]
Horizon = Literal["intraday", "short_term", "medium_term", "long_term"]

class SentimentResult(BaseModel):
    ticker: str
    headline: str
    source: Optional[str] = None
    published_at: Optional[str] = None
    url: str

    relevance: float = Field(ge=0, le=1)
    sentiment_label: SentimentLabel
    sentiment_score: float = Field(ge=-1, le=1)
    confidence: float = Field(ge=0, le=1)
    impact_horizon: Horizon

    aspects: Dict[str, float] = Field(default_factory=dict)
    key_risks: List[str] = Field(default_factory=list)
    key_opportunities: List[str] = Field(default_factory=list)
    summary_bullets: List[str] = Field(default_factory=list)
    evidence_spans: List[str] = Field(default_factory=list)
