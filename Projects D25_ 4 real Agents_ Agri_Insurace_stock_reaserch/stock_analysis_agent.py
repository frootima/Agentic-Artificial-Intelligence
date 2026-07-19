"""
stock_analysis_agent.py — Personal Stock Market Analysis Agent
==============================================================
A production-grade LangGraph agent:
  1. PLAN     — LLM resolves your query into specific tickers
  2. ANALYSE  — each stock sequentially:
                  yfinance (live OHLCV) + ta (RSI/MACD/BB/EMA)
                  + fundamentals (P/E, ROE, growth, margins)
                  + GPT-4o signal: BUY/HOLD/SELL/AVOID
  3. NEWS     — Tavily fetches real news for top candidates
  4. RANK     — LLM cross-compares → final conviction ranking
  5. REPORT   — full markdown report saved with timestamp

REQUIRES:
  pip install langgraph langchain-openai langchain-tavily langchain-core
              yfinance ta pandas numpy python-dotenv

  OPENAI_API_KEY + TAVILY_API_KEY in .env file

RUN:
  python stock_analysis_agent.py
  python stock_analysis_agent.py "INFY TCS WIPRO HDFCBANK ICICIBANK"
  python stock_analysis_agent.py "top Indian IT stocks"

DISCLAIMER: Research only. Not financial advice.
"""
import os, sys, json, time, re
from pathlib import Path
from typing import TypedDict, List, Optional, Dict, Any
from datetime import datetime
from collections import Counter

def fail(msg):
    print(f"\n  X SETUP REQUIRED\n  {msg}\n"); sys.exit(1)

def warn(msg):
    print(f"  ! {msg}")

try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.\n  Run: pip install python-dotenv")

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env"); break

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")
missing = [k for k, v in {"OPENAI_API_KEY": OPENAI_API_KEY,
                            "TAVILY_API_KEY": TAVILY_API_KEY}.items() if not v]
if missing:
    fail(f"Missing: {', '.join(missing)}\n"
         "  Add to .env:\n    OPENAI_API_KEY=sk-...\n    TAVILY_API_KEY=tvly-...\n"
         "  Free Tavily key at https://tavily.com")

try:
    from langgraph.graph import StateGraph, END
    from langchain_openai import ChatOpenAI
    from langchain_tavily import TavilySearch
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError as e:
    fail(f"LangChain/LangGraph package missing: {e}\n"
         "  Run: pip install langgraph langchain-openai langchain-tavily langchain-core")

try:
    import yfinance as yf
    import pandas as pd
    import numpy as np
except ImportError as e:
    fail(f"Financial data package missing: {e}\n  Run: pip install yfinance pandas numpy")

try:
    import ta
    TA_AVAILABLE = True
except ImportError:
    warn("ta library not installed — TA indicators will be skipped.\n  Run: pip install ta")
    TA_AVAILABLE = False

# ── LLM + Search ────────────────────────────────────────────────────────
llm      = ChatOpenAI(model="gpt-4o",      temperature=0.2)
llm_fast = ChatOpenAI(model="gpt-4o-mini", temperature=0)
search   = TavilySearch(max_results=5)

def sep(t, w=66): print(f"\n{'─'*w}\n  {t}\n{'─'*w}")

DEFAULT_WATCHLIST = [
    "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
    "HINDUNILVR.NS","ITC.NS","SBIN.NS","WIPRO.NS","BAJFINANCE.NS",
]

# ── State — simple flat dict, NO Annotated/operator.add ─────────────────
# This avoids the factory closure bug and Annotated reducer issues
# seen with parallel fan-out in newer LangGraph / Python 3.14 versions.
class StockState(TypedDict):
    user_input:     str
    tickers:        List[str]
    stock_analyses: List[Dict]      # accumulated sequentially inside analyse_all
    news_map:       Dict[str, str]
    ranked_stocks:  List[Dict]
    report_md:      Optional[str]
    report_path:    Optional[str]
    run_ts:         str
    errors:         List[str]

# ── Helpers ────────────────────────────────────────────────────────────
def _fetch_price_data(ticker):
    try:
        df = yf.download(ticker, period="6mo", progress=False, auto_adjust=True)
        if df.empty: return None
        if isinstance(df.columns, pd.MultiIndex):
            df.columns = df.columns.get_level_values(0)
        return df
    except:
        return None

def _technicals(df):
    t = {}
    close = df["Close"].squeeze()
    vol   = df["Volume"].squeeze()
    t["price"]             = round(float(close.iloc[-1]), 2)
    t["chg_1w"]  = round(float((close.iloc[-1]/close.iloc[-5]-1)*100),2)  if len(close)>5  else None
    t["chg_1m"]  = round(float((close.iloc[-1]/close.iloc[-22]-1)*100),2) if len(close)>22 else None
    t["chg_3m"]  = round(float((close.iloc[-1]/close.iloc[-66]-1)*100),2) if len(close)>66 else None
    window = min(252, len(close))
    t["high_52w"]          = round(float(close.rolling(window).max().iloc[-1]),2)
    t["low_52w"]           = round(float(close.rolling(window).min().iloc[-1]),2)
    t["pct_from_52w_high"] = round(float((close.iloc[-1]/t["high_52w"]-1)*100),2)
    avg10 = float(vol.rolling(10).mean().iloc[-1])
    avg30 = float(vol.rolling(30).mean().iloc[-1])
    t["vol_trend"] = "increasing" if avg10>avg30*1.1 else "decreasing" if avg10<avg30*0.9 else "stable"
    if TA_AVAILABLE:
        try:
            rsi = ta.momentum.RSIIndicator(close,14).rsi()
            t["rsi"]          = round(float(rsi.iloc[-1]),1)
            t["rsi_sig"]      = "oversold" if t["rsi"]<30 else "overbought" if t["rsi"]>70 else "neutral"
            macd = ta.trend.MACD(close)
            t["macd"]         = round(float(macd.macd().iloc[-1]),4)
            t["macd_s"]       = round(float(macd.macd_signal().iloc[-1]),4)
            t["macd_bull"]    = t["macd"] > t["macd_s"]
            bb = ta.volatility.BollingerBands(close)
            t["bb_pct"]       = round(float(bb.bollinger_pband().iloc[-1]),3)
            t["bb_pos"]       = "near_upper" if t["bb_pct"]>0.8 else "near_lower" if t["bb_pct"]<0.2 else "middle"
            t["ema20"]        = round(float(ta.trend.EMAIndicator(close,20).ema_indicator().iloc[-1]),2)
            t["ema50"]        = round(float(ta.trend.EMAIndicator(close,50).ema_indicator().iloc[-1]),2)
            t["above_ema20"]  = float(close.iloc[-1]) > t["ema20"]
            t["above_ema50"]  = float(close.iloc[-1]) > t["ema50"]
            t["golden_cross"] = t["ema20"] > t["ema50"]
        except Exception as e:
            warn(f"TA partial failure: {e}")
    return t

def _fundamentals(ticker):
    f = {}
    try:
        info = yf.Ticker(ticker).info
        keys = {
            "trailingPE":"pe_trail","forwardPE":"pe_fwd","priceToBook":"pb",
            "enterpriseToEbitda":"ev_ebitda","debtToEquity":"debt_eq",
            "returnOnEquity":"roe","returnOnAssets":"roa",
            "revenueGrowth":"rev_growth","earningsGrowth":"earn_growth",
            "profitMargins":"profit_margin","grossMargins":"gross_margin",
            "currentRatio":"curr_ratio","marketCap":"mktcap",
            "dividendYield":"div_yield","beta":"beta",
            "shortName":"name","sector":"sector","industry":"industry",
            "recommendationKey":"analyst_rec","targetMeanPrice":"analyst_tgt",
            "numberOfAnalystOpinions":"analyst_n",
            "trailingEps":"eps","forwardEps":"eps_fwd","trailingPegRatio":"peg",
        }
        for src, dst in keys.items():
            v = info.get(src)
            if v is not None:
                f[dst] = round(v,4) if isinstance(v,float) else v
    except Exception as e:
        f["error"] = str(e)
    return f

def _llm_analyse(ticker, name, fund, tech):
    prompt = f"""You are a senior equity research analyst.

TICKER: {ticker} | COMPANY: {name}
SECTOR: {fund.get('sector','?')} | INDUSTRY: {fund.get('industry','?')}

PRICE:
- Current: {tech.get('price')} | 1W: {tech.get('chg_1w')}% | 1M: {tech.get('chg_1m')}% | 3M: {tech.get('chg_3m')}%
- 52W High: {tech.get('high_52w')} | 52W Low: {tech.get('low_52w')} | % from High: {tech.get('pct_from_52w_high')}%
- Volume trend: {tech.get('vol_trend')}

TECHNICALS:
- RSI(14): {tech.get('rsi')} [{tech.get('rsi_sig')}]
- MACD bullish: {tech.get('macd_bull')} (MACD={tech.get('macd')} Signal={tech.get('macd_s')})
- BB position: {tech.get('bb_pos')} (pct={tech.get('bb_pct')})
- EMA20={tech.get('ema20')} EMA50={tech.get('ema50')} | Golden cross: {tech.get('golden_cross')}

FUNDAMENTALS:
- P/E trail/fwd: {fund.get('pe_trail')} / {fund.get('pe_fwd')} | PEG: {fund.get('peg')}
- EV/EBITDA: {fund.get('ev_ebitda')} | P/B: {fund.get('pb')}
- Debt/Equity: {fund.get('debt_eq')} | Current Ratio: {fund.get('curr_ratio')}
- ROE: {fund.get('roe')} | ROA: {fund.get('roa')}
- Revenue Growth YoY: {fund.get('rev_growth')} | Earnings Growth: {fund.get('earn_growth')}
- Profit Margin: {fund.get('profit_margin')} | Beta: {fund.get('beta')}
- Dividend Yield: {fund.get('div_yield')} | Market Cap: {fund.get('mktcap')}
- Analyst consensus: {fund.get('analyst_rec')} | Target: {fund.get('analyst_tgt')} ({fund.get('analyst_n')} analysts)

Return ONLY valid JSON (no markdown fences):
{{"signal":"BUY|HOLD|SELL|AVOID","conviction":0.0-1.0,"risk":"LOW|MEDIUM|HIGH",
"strengths":["...","..."],"concerns":["...","..."],
"thesis":"2-3 sentence thesis","key_risk":"1-2 sentence key risk",
"valuation":"comment on current valuation vs fair value",
"time_horizon":"SHORT(1-3M)|MEDIUM(3-12M)|LONG(12M+)"}}"""

    try:
        resp = llm.invoke([
            SystemMessage(content="Senior equity analyst. Return ONLY valid JSON, no markdown."),
            HumanMessage(content=prompt),
        ])
        c = re.sub(r'^```json\s*|\s*```$', '', resp.content.strip())
        return json.loads(c)
    except Exception as e:
        warn(f"{ticker}: LLM parse failed — {e}")
        return {"signal":"HOLD","conviction":0.5,"risk":"MEDIUM",
                "strengths":[],"concerns":[],"thesis":"Analysis unavailable",
                "key_risk":"N/A","valuation":"N/A","time_horizon":"MEDIUM(3-12M)"}

# ════════════════════════════════════════════════════════════════
# NODE 1: PLAN
# ════════════════════════════════════════════════════════════════
def plan_watchlist(state: StockState) -> dict:
    sep("NODE 1 — PLAN")
    ui = state["user_input"]
    tickers = re.findall(r'\b[A-Z]{2,10}(?:\.[A-Z]{2})?\b', ui)
    if tickers:
        tickers = [t if "." in t else f"{t}.NS" for t in tickers]
    else:
        resp = llm_fast.invoke([
            SystemMessage(content=(
                "Expert on Indian and global stock markets. "
                "Given a research interest, return a JSON array of 6-8 tickers. "
                "Indian stocks: .NS suffix (e.g. RELIANCE.NS). "
                "US stocks: plain ticker (e.g. AAPL). "
                "Return ONLY a JSON array, no markdown."
            )),
            HumanMessage(content=f"Research interest: {ui}"),
        ])
        try:
            c = re.sub(r'^```json\s*|\s*```$', '', resp.content.strip())
            tickers = json.loads(c)
            if not isinstance(tickers, list): raise ValueError
        except:
            tickers = DEFAULT_WATCHLIST[:6]
            warn("LLM ticker resolution failed, using default watchlist")

    tickers = [str(t) for t in tickers[:10]]
    print(f"  Query: {ui}")
    print(f"  Tickers ({len(tickers)}): {tickers}")
    return {"tickers": tickers, "stock_analyses": [], "errors": []}

# ════════════════════════════════════════════════════════════════
# NODE 2: ANALYSE ALL — sequential loop through all tickers
# ════════════════════════════════════════════════════════════════
def analyse_all(state: StockState) -> dict:
    sep("NODE 2 — ANALYSE: fetching data and LLM signals")
    analyses = []
    errors   = []

    for idx, ticker in enumerate(state["tickers"]):
        print(f"\n  [{idx+1}/{len(state['tickers'])}] Analysing {ticker}...")

        df = _fetch_price_data(ticker)
        if df is None:
            warn(f"{ticker}: no price data — skipping")
            errors.append(f"{ticker}: failed to fetch price data")
            continue

        tech = _technicals(df)
        fund = _fundamentals(ticker)
        name = fund.get("name", ticker)

        llm_r = _llm_analyse(ticker, name, fund, tech)

        analysis = {
            "ticker": ticker, "name": name,
            "sector": fund.get("sector","?"),
            "tech": tech, "fund": fund, "llm": llm_r,
            "signal":     llm_r.get("signal","HOLD"),
            "conviction": float(llm_r.get("conviction", 0.5)),
            "risk":       llm_r.get("risk","MEDIUM"),
        }
        analyses.append(analysis)
        print(f"  {ticker} ({name}): {analysis['signal']} | "
              f"conviction={analysis['conviction']:.0%} | risk={analysis['risk']}")

    return {"stock_analyses": analyses, "errors": errors}

# ════════════════════════════════════════════════════════════════
# NODE 3: NEWS
# ════════════════════════════════════════════════════════════════
def fetch_news(state: StockState) -> dict:
    sep("NODE 3 — NEWS")
    analyses = state["stock_analyses"]
    news_map = {}

    candidates = sorted(
        [a for a in analyses if a.get("signal") in ("BUY","HOLD")],
        key=lambda x: x.get("conviction",0), reverse=True
    )[:5]

    for a in candidates:
        t, nm = a["ticker"], a.get("name", a["ticker"])
        print(f"  Fetching news: {nm} ({t})")
        try:
            query_str = f"{nm} {t} stock earnings forecast 2024"
            try:
                results = search.invoke({"query": query_str})
            except Exception:
                results = search.invoke(query_str)
            if isinstance(results, str):
                results = [{"title": nm, "content": results, "url": ""}]
            elif isinstance(results, dict):
                results = results.get("results", [])
            items = results if isinstance(results, list) else []
            lines = [
                f"- {r.get('title','')}: {r.get('content','')[:180]} [{r.get('url','')}]"
                for r in items[:4]
            ]
            news_map[t] = "\n".join(lines) or "No recent news."
        except Exception as e:
            news_map[t] = f"News fetch failed: {e}"
    print(f"  News fetched for {len(news_map)} stocks")
    return {"news_map": news_map}

# ════════════════════════════════════════════════════════════════
# NODE 4: RANK
# ════════════════════════════════════════════════════════════════
def rank_stocks(state: StockState) -> dict:
    sep("NODE 4 — RANK")
    analyses = state["stock_analyses"]
    news     = state.get("news_map", {})

    if not analyses:
        print("  No analyses to rank.")
        return {"ranked_stocks": []}

    summaries = []
    for a in analyses:
        t = a["ticker"]
        summaries.append(
            f"TICKER:{t}|{a.get('name','')}|{a.get('sector','')}\n"
            f"Signal:{a.get('signal')} Conviction:{a.get('conviction'):.2f} Risk:{a.get('risk')}\n"
            f"3M:{a['tech'].get('chg_3m')}% RSI:{a['tech'].get('rsi')} MACD_bull:{a['tech'].get('macd_bull')}\n"
            f"PE_fwd:{a['fund'].get('pe_fwd')} DebtEq:{a['fund'].get('debt_eq')} RevGrowth:{a['fund'].get('rev_growth')}\n"
            f"Thesis:{a['llm'].get('thesis','')}\n"
            f"News:{news.get(t,'')[:200]}"
        )

    resp = llm.invoke([
        SystemMessage(content="Senior portfolio manager. Return ONLY valid JSON, no markdown."),
        HumanMessage(content=(
            "Rank ALL these stocks from most to least recommended.\n\n"
            "STOCKS:\n" + "\n---\n".join(summaries) + "\n\n"
            "Return a JSON array ranked #1=best:\n"
            '[{"rank":1,"ticker":"X","final_signal":"STRONG BUY|BUY|HOLD|SELL|AVOID",'
            '"conviction":0.0-1.0,"rationale":"2 sentences",'
            '"allocation_pct":0-25,"stop_loss":"stop-loss guidance"}]'
        )),
    ])
    try:
        c = re.sub(r'^```json\s*|\s*```$', '', resp.content.strip())
        ranked = json.loads(c)
        if not isinstance(ranked, list): raise ValueError
    except Exception as e:
        warn(f"Ranking LLM failed: {e} — using conviction sort")
        ranked = [
            {"rank": i+1, "ticker": a["ticker"],
              "final_signal": a.get("signal","HOLD"),
              "conviction": a.get("conviction",0.5),
              "rationale": a["llm"].get("thesis",""),
              "allocation_pct": 10,
              "stop_loss": "Set stop-loss 7-10% below entry"}
            for i, a in enumerate(sorted(analyses,
                                          key=lambda x: x.get("conviction",0),
                                          reverse=True))
        ]

    by_ticker = {a["ticker"]: a for a in analyses}
    for r in ranked:
        r["analysis"] = by_ticker.get(r["ticker"], {})

    print(f"  Ranked {len(ranked)} stocks")
    for r in ranked[:5]:
        print(f"    #{r['rank']:2} {r['ticker']:<18} {r['final_signal']:<12} "
              f"conviction={r['conviction']:.0%} alloc={r.get('allocation_pct','?')}%")
    return {"ranked_stocks": ranked}

# ════════════════════════════════════════════════════════════════
# NODE 5: GENERATE REPORT
# ════════════════════════════════════════════════════════════════
def generate_report(state: StockState) -> dict:
    sep("NODE 5 — REPORT")
    ranked = state["ranked_stocks"]
    ts     = state["run_ts"]
    ui     = state["user_input"]
    news   = state.get("news_map", {})

    lines = [
        f"# Stock Analysis Report\n",
        f"**Generated:** {ts}  \n**Query:** {ui}  \n**Stocks analysed:** {len(ranked)}\n\n",
        "> **DISCLAIMER:** For research and informational purposes only. ",
        "Not financial advice. Not a recommendation to buy or sell. ",
        "Consult a SEBI-registered advisor before investing.\n\n---\n\n",
        "## Executive Summary\n\n",
    ]

    sig_counts = Counter(r.get("final_signal","HOLD") for r in ranked)
    lines.append("| Signal | Count |\n|---|---|\n")
    for sig, cnt in sorted(sig_counts.items()):
        lines.append(f"| {sig} | {cnt} |\n")
    lines.append("\n")

    buys = [r for r in ranked if r.get("final_signal") in ("STRONG BUY","BUY")]
    if buys:
        lines.append("### Top Buy Candidates\n")
        for r in buys[:3]:
            a = r.get("analysis",{})
            lines.append(f"- **{r['ticker']}** ({a.get('name','')}) — "
                          f"{r['final_signal']} | conviction {r['conviction']:.0%} | "
                          f"suggest {r.get('allocation_pct','?')}%\n")
        lines.append("\n")

    lines.append("---\n\n## Detailed Analysis\n\n")
    for r in ranked:
        a    = r.get("analysis",{})
        llm_r= a.get("llm",{})
        tech = a.get("tech",{})
        fund = a.get("fund",{})
        ticker = r["ticker"]
        sig  = r.get("final_signal","HOLD")
        badge = {"STRONG BUY":"🟢","BUY":"🟩","HOLD":"🟡",
                  "SELL":"🔴","AVOID":"⛔"}.get(sig,"⚪")

        lines.append(f"### {badge} #{r['rank']} — {ticker}: {a.get('name',ticker)}\n\n")
        lines.append(f"**Signal:** {sig}  |  **Conviction:** {r['conviction']:.0%}  |  "
                      f"**Risk:** {a.get('risk','?')}  |  **Sector:** {a.get('sector','?')}\n\n")
        lines.append(f"**Thesis:**  \n{llm_r.get('thesis','')}\n\n")
        lines.append(f"**Key Risk:**  \n{llm_r.get('key_risk','')}\n\n")
        lines.append(f"**Valuation:**  \n{llm_r.get('valuation','')}\n\n")
        lines.append(f"**Time Horizon:** {llm_r.get('time_horizon','')}  |  "
                      f"**Suggested Allocation:** {r.get('allocation_pct','?')}%  |  "
                      f"**Stop-Loss:** {r.get('stop_loss','7-10% below entry')}\n\n")

        lines.append("| Price Metric | Value |\n|---|---|\n")
        for lbl, key in [("Current Price","price"),("1W Change%","chg_1w"),
                           ("1M Change%","chg_1m"),("3M Change%","chg_3m"),
                           ("% from 52W High","pct_from_52w_high"),
                           ("52W High","high_52w"),("52W Low","low_52w")]:
            v = tech.get(key)
            if v is not None: lines.append(f"| {lbl} | {v} |\n")
        lines.append("\n")

        if TA_AVAILABLE:
            lines.append("| Technical | Value | Signal |\n|---|---|---|\n")
            if tech.get("rsi"):
                lines.append(f"| RSI(14) | {tech['rsi']} | {tech.get('rsi_sig','').upper()} |\n")
            if tech.get("macd_bull") is not None:
                lines.append(f"| MACD | {tech.get('macd')} | {'BULLISH' if tech['macd_bull'] else 'BEARISH'} |\n")
            if tech.get("bb_pos"):
                lines.append(f"| Bollinger | pct={tech.get('bb_pct')} | {tech['bb_pos'].upper()} |\n")
            if tech.get("golden_cross") is not None:
                lines.append(f"| EMA20 vs EMA50 | {tech.get('ema20')} vs {tech.get('ema50')} | "
                               f"{'GOLDEN CROSS' if tech['golden_cross'] else 'DEATH CROSS'} |\n")
            lines.append(f"| Volume | — | {tech.get('vol_trend','?').upper()} |\n\n")

        lines.append("| Fundamental | Value |\n|---|---|\n")
        for lbl, key in [("P/E Trailing","pe_trail"),("P/E Forward","pe_fwd"),
                           ("EV/EBITDA","ev_ebitda"),("P/B","pb"),("PEG","peg"),
                           ("Debt/Equity","debt_eq"),("Current Ratio","curr_ratio"),
                           ("ROE","roe"),("ROA","roa"),
                           ("Revenue Growth","rev_growth"),("Earnings Growth","earn_growth"),
                           ("Profit Margin","profit_margin"),("Dividend Yield","div_yield"),
                           ("Beta","beta"),("Analyst Consensus","analyst_rec"),
                           ("Analyst Target","analyst_tgt")]:
            v = fund.get(key)
            if v is not None: lines.append(f"| {lbl} | {v} |\n")
        lines.append("\n")

        if llm_r.get("strengths"):
            lines.append("**Strengths:**\n")
            for s in llm_r["strengths"]: lines.append(f"- {s}\n")
            lines.append("\n")
        if llm_r.get("concerns"):
            lines.append("**Concerns:**\n")
            for c in llm_r["concerns"]: lines.append(f"- {c}\n")
            lines.append("\n")

        if ticker in news:
            lines.append(f"**Recent News:**  \n{news[ticker]}\n\n")
        lines.append("---\n\n")

    if buys:
        lines.append("## Portfolio Allocation — Buy Candidates\n\n")
        lines.append("| Rank | Ticker | Company | Signal | Allocation % | Stop-Loss |\n")
        lines.append("|---|---|---|---|---|---|\n")
        for r in buys:
            a = r.get("analysis",{})
            lines.append(f"| #{r['rank']} | {r['ticker']} | {a.get('name','')} | "
                          f"{r['final_signal']} | {r.get('allocation_pct','?')}% | "
                          f"{r.get('stop_loss','7-10% below entry')} |\n")
        lines.append("\n> Research-based suggestions only. Adjust for your risk tolerance.\n\n")

    if state.get("errors"):
        lines.append("## Data Warnings\n\n")
        for e in state["errors"]: lines.append(f"- {e}\n")

    return {"report_md": "".join(lines)}

# ════════════════════════════════════════════════════════════════
# NODE 6: SAVE
# ════════════════════════════════════════════════════════════════
def save_report(state: StockState) -> dict:
    sep("NODE 6 — SAVE")
    ts   = state["run_ts"].replace(":","").replace(" ","_")
    path = Path(__file__).parent / f"stock_report_{ts}.md"
    path.write_text(state["report_md"], encoding="utf-8")
    wc   = len(state["report_md"].split())
    print(f"  Saved: {path.name}  ({wc} words)")
    return {"report_path": str(path)}

# ════════════════════════════════════════════════════════════════
# BUILD GRAPH — clean linear chain
# ════════════════════════════════════════════════════════════════
def build_graph():
    b = StateGraph(StockState)
    b.add_node("plan_watchlist",  plan_watchlist)
    b.add_node("analyse_all",     analyse_all)
    b.add_node("fetch_news",      fetch_news)
    b.add_node("rank_stocks",     rank_stocks)
    b.add_node("generate_report", generate_report)
    b.add_node("save_report",     save_report)

    b.set_entry_point("plan_watchlist")
    b.add_edge("plan_watchlist",  "analyse_all")
    b.add_edge("analyse_all",     "fetch_news")
    b.add_edge("fetch_news",      "rank_stocks")
    b.add_edge("rank_stocks",     "generate_report")
    b.add_edge("generate_report", "save_report")
    b.add_edge("save_report",     END)
    return b.compile()

# ════════════════════════════════════════════════════════════════
# MAIN
# ════════════════════════════════════════════════════════════════
def run_analysis(user_input: str) -> dict:
    print(f"\n{'='*66}")
    print(f"  STOCK MARKET ANALYSIS AGENT")
    print(f"  Query: {user_input}")
    print(f"  Time:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  DISCLAIMER: Research only. Not financial advice.")
    print(f"{'='*66}")

    t0   = time.time()
    init: StockState = {
        "user_input":     user_input,
        "tickers":        [],
        "stock_analyses": [],
        "news_map":       {},
        "ranked_stocks":  [],
        "report_md":      None,
        "report_path":    None,
        "run_ts":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "errors":         [],
    }

    final = build_graph().invoke(init)
    elapsed = round(time.time()-t0, 1)

    print(f"\n{'='*66}")
    print(f"  DONE in {elapsed}s")
    n_buy = sum(1 for r in final["ranked_stocks"]
                  if r.get("final_signal") in ("STRONG BUY","BUY"))
    print(f"  Stocks analysed: {len(final['stock_analyses'])} | BUY signals: {n_buy}")
    print(f"  Report: {final.get('report_path','not saved')}")
    print(f"{'='*66}\n")

    print("  TOP PICKS:\n")
    for r in final["ranked_stocks"][:5]:
        a = r.get("analysis",{})
        print(f"  #{r['rank']:2} {r['ticker']:<18} {r['final_signal']:<12} "
              f"conviction={r['conviction']:.0%}  alloc={r.get('allocation_pct','?')}%")
        print(f"       {a.get('name','')}")
        print(f"       {r.get('rationale','')[:110]}\n")

    return final


if __name__ == "__main__":
    user_input = " ".join(sys.argv[1:]) if len(sys.argv) > 1 \
        else "Top Indian large cap stocks for long term investment"
    run_analysis(user_input)