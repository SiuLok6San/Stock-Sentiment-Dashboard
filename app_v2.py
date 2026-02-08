# app_v2.py (Industrial + Lazy LLM + Non-blocking Market)
import io
import json
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

from config import SETTINGS
from core.cache_store import (
    init_db,
    get_last_fetch,
    upsert_fetch,
    get_sentiment,
    upsert_sentiment,
)
from core.news_fetcher import fetch_news
from core.analyzer import analyze_one, make_item_hash
from core.sentiment_schema import SentimentResult
from core.aggregator import to_dataframe, aggregate_score
from core.llm_client import ollama_healthcheck
from core.utils import now_iso


# -----------------------------
# Industrial CSS (minimal)
# -----------------------------
INDUSTRIAL_CSS = """
<style>
:root{
  --bg:#0b0f14; --panel:#0f1620; --card:#0d141d; --border:#243043;
  --text:#d7dde6; --muted:#8ea0b8; --accent:#00d4ff;
}
.stApp { background: var(--bg); color: var(--text); }
#MainMenu {visibility: hidden;} footer {visibility: hidden;} header {visibility: hidden;}
section[data-testid="stSidebar"] { background: var(--panel); border-right: 1px solid var(--border); }
section[data-testid="stSidebar"] * { font-family: ui-monospace, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }
html, body, [class*="css"]  { font-family: ui-monospace, Menlo, Monaco, Consolas, "Liberation Mono", monospace; }
.block-container { padding-top: 1.1rem; }

div[data-testid="stMetric"]{
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 14px 14px 8px 14px;
}
div[data-testid="stMetric"] label { color: var(--muted) !important; }
div[data-testid="stMetric"] div { color: var(--text) !important; }

div[data-testid="stDataFrame"]{
  background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px;
}
details { background: var(--card); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; }
details summary { color: var(--text); font-weight: 600; }
div[data-testid="stAlert"]{ border-radius: 10px; border: 1px solid var(--border); }

a { color: var(--accent) !important; text-decoration: none; }
a:hover { text-decoration: underline; }

.small-muted { color: var(--muted); font-size: 12px; }
.pill { display:inline-block; padding:2px 8px; border:1px solid var(--border); border-radius:999px; color:var(--muted); font-size:12px; }
hr { border-top: 1px solid var(--border); }
</style>
"""


# -----------------------------
# Market Overview (lightweight, non-blocking)
# -----------------------------
HOT_TICKERS = ["AAPL", "MSFT", "NVDA", "AMZN", "GOOGL", "META", "TSLA", "SPY", "QQQ", "AMD", "NFLX", "JPM"]

@st.cache_data(ttl=60 * 10)
def fetch_stooq_daily(symbol: str) -> pd.DataFrame:
    sym = symbol.lower() + ".us"
    url = f"https://stooq.com/q/d/l/?s={sym}&i=d"
    r = requests.get(url, timeout=6)  # short timeout: network may be slow
    r.raise_for_status()
    df = pd.read_csv(io.StringIO(r.text))
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    df = df.dropna(subset=["Date"]).sort_values("Date")
    return df

@st.cache_data(ttl=60 * 10)
def hot_movers(tickers: list[str]) -> pd.DataFrame:
    rows = []
    for t in tickers:
        try:
            df = fetch_stooq_daily(t)
            if len(df) < 2:
                continue
            last = df.iloc[-1]
            prev = df.iloc[-2]
            close = float(last["Close"])
            prev_close = float(prev["Close"])
            chg = close - prev_close
            chg_pct = (chg / prev_close) if prev_close else 0.0
            rows.append({"ticker": t, "close": close, "chg": chg, "chg_pct": chg_pct, "date": str(last["Date"].date())})
        except Exception:
            # never break UI
            continue

    out = pd.DataFrame(rows)
    return out.sort_values("chg_pct", ascending=False) if not out.empty else out


def render_market():
    st.markdown("## MARKET")
    st.markdown('<span class="small-muted">Hot tickers • Daily move</span>', unsafe_allow_html=True)

    # Do not block on bad network: show skeleton first
    with st.spinner("Loading…"):
        df = hot_movers(HOT_TICKERS)

    if df.empty:
        st.info("Market data unavailable")
        return

    c1, c2, c3 = st.columns([1.1, 1.1, 1.8])
    with c1:
        st.metric("Up", f"{int((df['chg_pct']>0).sum())}/{len(df)}")
    with c2:
        st.metric("Top", str(df.iloc[0]["ticker"]))
    with c3:
        show = df.copy()
        show["chg_%"] = (show["chg_pct"] * 100).round(2)
        show = show[["ticker", "date", "close", "chg_%"]]
        st.dataframe(show.reset_index(drop=True), use_container_width=True, height=260)

    st.markdown("---")
    fig = px.bar(df, x="ticker", y="chg_pct", hover_data=["close", "chg", "date"])
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d7dde6", family="ui-monospace, Menlo, Monaco, Consolas"),
        xaxis=dict(showgrid=False),
        yaxis=dict(showgrid=True, gridcolor="#243043"),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


# -----------------------------
# News Sentiment (lazy LLM run)
# -----------------------------
def render_news():
    st.markdown("## NEWS")
    st.markdown('<span class="small-muted">Google News • Local LLM • Structured output • Cache</span>', unsafe_allow_html=True)

    with st.sidebar:
        st.markdown("---")
        st.markdown("### NEWS INPUT")
        ticker = st.text_input("Ticker", value="AAPL").strip()
        suffix = st.text_input("Suffix", value=getattr(SETTINGS, "DEFAULT_QUERY_SUFFIX", "stock")).strip()
        limit = st.slider("Items", 5, 80, int(getattr(SETTINGS, "MAX_NEWS_ITEMS", 30)))

        st.markdown("---")
        st.markdown("### RUN")
        force_refresh = st.checkbox("Refresh news", value=False)
        use_parallel = st.checkbox("Parallel", value=True)
        max_workers = st.slider("Workers", 1, 8, int(getattr(SETTINGS, "MAX_WORKERS", 4)))
        show_debug = st.checkbox("Debug", value=False)

        st.markdown("---")
        st.markdown("### MODEL")
        st.markdown(f'<span class="pill">BASE</span>  <span class="small-muted">{SETTINGS.OLLAMA_BASE_URL}</span>', unsafe_allow_html=True)
        st.markdown(f'<span class="pill">MODEL</span> <span class="small-muted">{SETTINGS.OLLAMA_MODEL}</span>', unsafe_allow_html=True)
        st.markdown(f'<span class="pill">AUTH</span>  <span class="small-muted">{"ON" if bool(getattr(SETTINGS, "OLLAMA_API_KEY", "")) else "OFF"}</span>', unsafe_allow_html=True)

        run = st.button("Run analysis", type="primary", use_container_width=True)

    # lazy: no ollama call until user clicks
    if not run:
        st.info("Ready. Click **Run analysis**.")
        return

    ok, detail = ollama_healthcheck()
    if not ok:
        st.error("Ollama unreachable")
        st.code("curl http://127.0.0.1:11434/api/tags", language="bash")
        if show_debug:
            st.write(detail)
        st.stop()

    query = f"{ticker} {suffix}".strip()
    cache_key = f"googlenews::{query}"

    last_fetch = get_last_fetch(cache_key)
    ttl_ok = False
    if last_fetch:
        try:
            last_dt = datetime.fromisoformat(last_fetch)
            ttl_ok = (datetime.now(timezone.utc) - last_dt) < timedelta(minutes=int(getattr(SETTINGS, "NEWS_FETCH_TTL_MINUTES", 30)))
        except Exception:
            ttl_ok = False

    if not (ttl_ok and not force_refresh):
        upsert_fetch(cache_key, now_iso())

    try:
        news = fetch_news(query, limit=limit)
    except Exception as e:
        st.error("News fetch failed")
        if show_debug:
            st.exception(e)
        st.stop()

    if not news:
        st.warning("No news")
        st.stop()

    results: list[SentimentResult] = []
    failed: list[tuple[str, str]] = []

    def _analyze_or_cache(item: dict):
        h = make_item_hash(ticker, item)
        cached = get_sentiment(h)
        if cached:
            return "cached", h, SentimentResult.model_validate(json.loads(cached)), None

        try:
            r = analyze_one(ticker, item)
            upsert_sentiment(
                item_hash=h,
                ticker=ticker,
                url=r.url,
                published_at=r.published_at or "",
                json_str=json.dumps(r.model_dump(), ensure_ascii=False),
                created_at=now_iso(),
            )
            return "new", h, r, None
        except Exception as e:
            return "fail", h, None, repr(e)

    progress = st.progress(0, text="Analyzing…")

    if use_parallel and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as ex:
            futs = [ex.submit(_analyze_or_cache, item) for item in news]
            done = 0
            for fut in as_completed(futs):
                status, h, r, err = fut.result()
                if status in ("cached", "new"):
                    results.append(r)
                else:
                    failed.append((h, err))
                done += 1
                progress.progress(done / len(futs))
    else:
        for i, item in enumerate(news):
            status, h, r, err = _analyze_or_cache(item)
            if status in ("cached", "new"):
                results.append(r)
            else:
                failed.append((h, err))
            progress.progress((i + 1) / len(news))

    progress.empty()

    if not results:
        st.error("No results")
        if show_debug and failed:
            st.json({"failed": failed[:10]})
        st.stop()

    df = to_dataframe(results)

    c1, c2, c3, c4 = st.columns([1.2, 1.1, 1.1, 1.2])
    with c1:
        score = aggregate_score(df)
        st.metric("Score", f"{score:.3f}")
    with c2:
        st.metric("Analyzed", f"{len(df)}")
    with c3:
        st.metric("Failed", f"{len(failed)}")
    with c4:
        vc = df["sentiment_label"].value_counts()
        st.dataframe(vc.rename_axis("label").to_frame("count"), use_container_width=True, height=160)

    st.markdown("---")
    st.markdown("### TIMELINE")
    size_series = (df["confidence"] * df["relevance"]).clip(0.05, 1.0)
    fig = px.scatter(
        df,
        x="published_at",
        y="sentiment_score",
        size=size_series,
        hover_data=["headline", "source", "impact_horizon", "confidence", "relevance"],
    )
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#d7dde6", family="ui-monospace, Menlo, Monaco, Consolas"),
        xaxis=dict(showgrid=True, gridcolor="#243043"),
        yaxis=dict(showgrid=True, gridcolor="#243043", zeroline=True, zerolinecolor="#243043"),
        margin=dict(l=10, r=10, t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)

    st.markdown("---")
    st.markdown("### ITEMS")
    compact_df = df.copy()
    compact_df["published_at"] = compact_df["published_at"].astype(str)
    compact_df = compact_df[["sentiment_label", "sentiment_score", "confidence", "relevance", "published_at", "headline", "source", "url"]]
    st.dataframe(compact_df, use_container_width=True, height=340)

    with st.expander("Details"):
        for r in results:
            line = f"{r.sentiment_label.upper():8s}  {r.sentiment_score:+.2f}  {r.confidence:.2f}  {r.relevance:.2f}  {r.headline[:120]}"
            with st.expander(line):
                st.markdown(f"[Open]({r.url})")
                st.json(r.model_dump(), expanded=False)

    if show_debug:
        st.markdown("---")
        st.markdown("### DEBUG")
        st.write({"query": query, "ttl_hit": bool(ttl_ok and not force_refresh), "failed": failed[:10]})


# -----------------------------
# Main router
# -----------------------------
def main():
    st.markdown(INDUSTRIAL_CSS, unsafe_allow_html=True)
    init_db()

    st.markdown("## STOCK DASHBOARD")
    st.markdown('<span class="small-muted">Overview first • Run analysis on demand</span>', unsafe_allow_html=True)
    st.caption("VERSION: v2 industrial / lazy-run")

    with st.sidebar:
        st.markdown("### NAV")
        page = st.radio("Page", ["Market", "News"], label_visibility="collapsed")

    if page == "Market":
        render_market()
    else:
        render_news()


if __name__ == "__main__":
    main()
