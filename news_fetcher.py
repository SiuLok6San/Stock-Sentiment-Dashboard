from urllib.parse import quote
import feedparser
from core.utils import sha256_hex

def google_news_rss_url(query: str, hl="en-US", gl="US", ceid="US:en"):
    return f"https://news.google.com/rss/search?q={quote(query)}&hl={hl}&gl={gl}&ceid={ceid}"

def fetch_news(query: str, limit: int = 30):
    url = google_news_rss_url(query)
    feed = feedparser.parse(url)

    seen = set()
    items = []
    for e in feed.entries:
        title = e.get("title", "") or ""
        link = e.get("link", "") or ""
        published = e.get("published", None)
        key = sha256_hex(f"{title}||{link}||{published}")
        if key in seen:
            continue
        seen.add(key)
        items.append({
            "title": title,
            "link": link,
            "published": published,
            "source": (e.get("source", {}) or {}).get("title", None),
            "summary": e.get("summary", None),
        })
        if len(items) >= limit:
            break

    return items
