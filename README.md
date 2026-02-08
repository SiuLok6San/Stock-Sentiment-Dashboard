# Local AI Stock News Sentiment Dashboard

A **local-first, AI-powered stock news sentiment dashboard** built with Streamlit.  
It fetches real-time Google News articles for a given ticker, analyzes sentiment using a **local or remote Ollama-compatible LLM**, caches results, and visualizes aggregated signals in a clean, industrial-style UI.

---

## Features

- **Market Overview (No LLM Required)**
  - Hot U.S. stocks daily performance
  - Fast load, non-blocking, cached
  - Shown immediately on app launch

- **On-Demand News Sentiment Analysis**
  - Google News RSS ingestion
  - Structured sentiment output (JSON, not free text)
  - Aggregated sentiment score
  - Timeline visualization

- **Local-First AI**
  - Works with local Ollama (`llama3`, etc.)
  - Optional API key support (gateway / remote Ollama)
  - No LLM calls until user clicks *Run analysis*

- **Engineering-Oriented UI**
  - English-only
  - Minimal text
  - Industrial / terminal-style design
  - Debug panel optional

- **Performance & Stability**
  - SQLite caching
  - TTL-based news refresh
  - Parallel sentiment analysis
  - Network failures never block UI

---

## Tech Stack

- **Frontend**: Streamlit + Plotly
- **LLM**: Ollama-compatible API (local or remote)
- **News Source**: Google News RSS
- **Market Data**: Stooq (CSV, no API key)
- **Storage**: SQLite
- **Language**: Python 3.9+

---

## Project Structure

.
├── app.py # Entry point (router)
├── app_v2.py # Main application (UI + logic)
├── config.py
├── core/
│ ├── analyzer.py
│ ├── aggregator.py
│ ├── cache_store.py
│ ├── llm_client.py
│ ├── news_fetcher.py
│ ├── sentiment_schema.py
│ └── utils.py
├── data/ # SQLite database
├── requirements.txt
└── README.md

---

## Installation

### 1. Clone the repository
```
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
2. Create virtual environment

python3 -m venv venv
source venv/bin/activate
3. Install dependencies

pip install -r requirements.txt
Ollama Setup
Option A: Local Ollama
Make sure Ollama is running locally:

bash
Copy code
ollama serve
ollama pull llama3
Test:
curl http://127.0.0.1:11434/api/tags
Option B: Remote / Gateway API
Set environment variables:

export OLLAMA_BASE_URL=https://your-ollama-endpoint
export OLLAMA_API_KEY=your_api_key
Run the App

streamlit run app.py
Then open:
arduino

http://localhost:8501
Usage Flow
App opens on Market Overview

No LLM calls are made

Switch to News

Enter ticker (e.g. AAPL)

Click Run analysis

LLM runs, results are cached and visualized

Notes
Market data failures will not crash the UI

News sentiment is cached by content hash

Designed for experimentation, research, and local workflows

Not financial advice













ChatGPT can make mistakes. Check important info.
