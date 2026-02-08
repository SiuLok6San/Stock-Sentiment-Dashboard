import json
from datetime import datetime, timezone, timedelta
from concurrent.futures import ThreadPoolExecutor, as_completed

import streamlit as st
import plotly.express as px

from config import SETTINGS
from core.cache_store import init_db, get_last_fetch, upsert_fetch, get_sentiment, upsert_sentiment
from core.news_fetcher import fetch_news
from core.analyzer import analyze_one, make_item_hash
from core.sentiment_schema import SentimentResult
from core.aggregator import to_dataframe, aggregate_score
from core.llm_client import ollama_healthcheck
from core.utils import now_iso

st.set_page_config(page_title="Local AI Stock News Sentiment", layout="wide")
init_db()

st.title("📈 本地 AI 金融新闻情绪分析仪表盘（升级版）")
st.caption("Google News RSS + 本地/网关 Ollama API + 结构化 JSON + SQLite 缓存 + 并发加速 + 可视化")

with st.sidebar:
    st.header("输入")
    ticker = st.text_input("Ticker / 关键词", value="AAPL").strip()
    suffix = st.text_input("Query 后缀", value=SETTINGS.DEFAULT_QUERY_SUFFIX).strip()
    limit = st.slider("抓取新闻条数", 5, 80, SETTINGS.MAX_NEWS_ITEMS)

    st.divider()
    st.header("运行")
    force_refresh = st.checkbox("强制刷新新闻（忽略 TTL）", value=False)
    use_parallel = st.checkbox("并发分析（更快）", value=True)
    max_workers = st.slider("并发数", 1, 12, SETTINGS.MAX_WORKERS)

    st.divider()
    st.header("Ollama API")
    ok, detail = ollama_healthcheck()
    st.write("BASE:", SETTINGS.OLLAMA_BASE_URL)
    st.write("MODEL:", SETTINGS.OLLAMA_MODEL)
    st.write("AUTH:", "ON" if bool(SETTINGS.OLLAMA_API_KEY) else "OFF")
    if ok:
        st.success("Ollama API 可用 ✅")
    else:
        st.error(f"Ollama API 不可用 ❌：{detail}")

    show_debug = st.checkbox("显示调试信息", value=True)

if not ok:
    st.error(
        "无法连接到 Ollama API。\n\n"
        "如果你是本地 Ollama：请确认已运行 ollama，并用 127.0.0.1。\n"
        "测试命令：curl http://127.0.0.1:11434/api/tags\n\n"
        "如果你是网关：请确认 OLLAMA_BASE_URL 指向网关，并设置 OLLAMA_API_KEY。"
    )
    st.stop()

query = f"{ticker} {suffix}".strip()
cache_key = f"googlenews::{query}"

# TTL logic
last_fetch = get_last_fetch(cache_key)
ttl_ok = False
if last_fetch:
    try:
        last_dt = datetime.fromisoformat(last_fetch)
        ttl_ok = (datetime.now(timezone.utc) - last_dt) < timedelta(minutes=SETTINGS.NEWS_FETCH_TTL_MINUTES)
    except Exception:
        ttl_ok = False

if ttl_ok and not force_refresh:
    st.info(f"新闻抓取命中 TTL 缓存：{last_fetch}（TTL={SETTINGS.NEWS_FETCH_TTL_MINUTES}min）")
else:
    upsert_fetch(cache_key, now_iso())

# fetch
try:
    news = fetch_news(query, limit=limit)
except Exception as e:
    st.error("抓取 Google News RSS 失败")
    st.exception(e)
    st.stop()

if not news:
    st.warning("没有抓到新闻。试试：公司全名 + stock / earnings / guidance / lawsuit")
    st.stop()

# analyze with cache
results: list[SentimentResult] = []
failed = []

st.subheader(f"🗞️ Query: {query}")
st.write(f"抓取到 {len(news)} 条新闻（去重后）")

progress = st.progress(0, text="分析中…（首次慢，后续缓存会很快）")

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
            created_at=now_iso()
        )
        return "new", h, r, None
    except Exception as e:
        return "fail", h, None, repr(e)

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

if show_debug:
    st.caption(f"成功：{len(results)} | 失败：{len(failed)} | 缓存会自动复用已分析结果")

if not results:
    st.error("所有分析都失败了。请打开调试信息查看失败原因。")
    if failed:
        st.json({"failed_examples": failed[:3]})
    st.stop()

df = to_dataframe(results)

col1, col2, col3 = st.columns([1.2, 1.2, 1.6])
with col1:
    overall = aggregate_score(df)
    st.metric("聚合情绪分数（加权）", f"{overall:.3f}")
with col2:
    st.metric("成功分析条数", f"{len(df)}")
with col3:
    st.write("label 分布")
    st.dataframe(df["sentiment_label"].value_counts().rename_axis("label").to_frame("count"))

st.divider()
st.subheader("📊 情绪时间序列（点大小=confidence×relevance）")
size_series = (df["confidence"] * df["relevance"]).clip(0.05, 1.0)
fig = px.scatter(
    df,
    x="published_at",
    y="sentiment_score",
    size=size_series,
    hover_data=["headline", "source", "impact_horizon", "confidence", "relevance"],
)
st.plotly_chart(fig, use_container_width=True)

st.divider()
st.subheader("🧾 新闻明细（点击展开看结构化 JSON）")
for r in results:
    title = r.headline or r.url
    with st.expander(f"[{r.sentiment_label}] {title[:140]}"):
        st.write(f"Source: {r.source} | Published: {r.published_at}")
        st.write(f"Score={r.sentiment_score} | Conf={r.confidence} | Rel={r.relevance} | Horizon={r.impact_horizon}")
        st.write(f"URL: {r.url}")
        st.json(r.model_dump(), expanded=False)

if show_debug and failed:
    st.divider()
    st.subheader("🐞 失败列表（调试用）")
    st.json({"failed": failed[:20]})
