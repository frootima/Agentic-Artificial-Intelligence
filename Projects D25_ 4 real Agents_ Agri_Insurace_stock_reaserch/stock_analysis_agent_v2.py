"""
stock_analysis_agent.py — Personal Stock Market Analysis Agent (v2)
====================================================================
LangGraph 6-node pipeline:
  1. PLAN          — LLM resolves query into tickers
  2. ANALYSE ALL   — yfinance OHLCV + TA + fundamentals + LLM signal per stock
  3. VALUATE       — Deep fundamental valuation: DCF, Graham Number, intrinsic
                     value, PEG-based target + price projections 1M/3M/6M/12M
  4. NEWS          — Tavily real financial news for top candidates
  5. RANK          — LLM cross-stock conviction ranking + sector-wise top picks
  6. REPORT        — Full markdown: growth tiers (50%+/40%+/30%+/20%+),
                     sector leaderboard, price projection table, detailed cards
  7. SAVE          — Timestamped markdown file

REQUIRES:
  pip install langgraph langchain-openai langchain-tavily langchain-core
              yfinance ta pandas numpy python-dotenv

  OPENAI_API_KEY + TAVILY_API_KEY in .env

RUN:
  python stock_analysis_agent.py
  python stock_analysis_agent.py "INFY TCS WIPRO HDFCBANK ICICIBANK"
  python stock_analysis_agent.py "top Indian IT stocks"

DISCLAIMER: Research only. Not financial advice. Not a buy/sell recommendation.
"""
import os, sys, json, time, re, math
from pathlib import Path
from typing import TypedDict, List, Optional, Dict, Any
from datetime import datetime
from collections import Counter, defaultdict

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
    warn("ta library not installed — TA indicators skipped.\n  Run: pip install ta")
    TA_AVAILABLE = False

try:
    import langchain_tavily as _lt
    print(f"  langchain_tavily version: {_lt.__version__}")
except Exception:
    pass

# ── LLM + Search ──────────────────────────────────────────────────────
llm      = ChatOpenAI(model="gpt-4o",      temperature=0.2)
llm_fast = ChatOpenAI(model="gpt-4o-mini", temperature=0)
search   = TavilySearch(max_results=5)

def sep(t, w=66): print(f"\n{'─'*w}\n  {t}\n{'─'*w}")

DEFAULT_WATCHLIST = [
    "RELIANCE.NS","TCS.NS","INFY.NS","HDFCBANK.NS","ICICIBANK.NS",
    "HINDUNILVR.NS","ITC.NS","SBIN.NS","WIPRO.NS","BAJFINANCE.NS",
]

# ── State ──────────────────────────────────────────────────────────────
class StockState(TypedDict):
    user_input:       str
    tickers:          List[str]
    stock_analyses:   List[Dict]
    valuations:       List[Dict]      # NEW: deep valuation + price projections
    news_map:         Dict[str, str]
    ranked_stocks:    List[Dict]
    sector_picks:     Dict[str, Dict] # NEW: best stock per sector
    growth_tiers:     Dict[str, List] # NEW: 50%+ / 40%+ / 30%+ / 20%+ upside
    report_md:        Optional[str]
    report_path:      Optional[str]
    run_ts:           str
    errors:           List[str]

# ════════════════════════════════════════════════════════════════
# HELPERS
# ════════════════════════════════════════════════════════════════
def _fetch_price_data(ticker, period="1y"):
    try:
        df = yf.download(ticker, period=period, progress=False, auto_adjust=True)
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
    t["chg_6m"]  = round(float((close.iloc[-1]/close.iloc[-132]-1)*100),2) if len(close)>132 else None
    t["chg_1y"]  = round(float((close.iloc[-1]/close.iloc[-252]-1)*100),2) if len(close)>252 else None
    window = min(252, len(close))
    t["high_52w"]          = round(float(close.rolling(window).max().iloc[-1]),2)
    t["low_52w"]           = round(float(close.rolling(window).min().iloc[-1]),2)
    t["pct_from_52w_high"] = round(float((close.iloc[-1]/t["high_52w"]-1)*100),2)
    avg10 = float(vol.rolling(10).mean().iloc[-1])
    avg30 = float(vol.rolling(min(30,len(vol))).mean().iloc[-1])
    t["vol_trend"] = "increasing" if avg10>avg30*1.1 else "decreasing" if avg10<avg30*0.9 else "stable"
    # Historical volatility (annualised)
    returns = close.pct_change().dropna()
    t["volatility_annual"] = round(float(returns.std() * math.sqrt(252) * 100), 2)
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
            t["ema200"]       = round(float(ta.trend.EMAIndicator(close,200).ema_indicator().iloc[-1]),2) if len(close)>=200 else None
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
            "operatingMargins":"op_margin",
            "currentRatio":"curr_ratio","quickRatio":"quick_ratio",
            "marketCap":"mktcap","enterpriseValue":"ev",
            "dividendYield":"div_yield","beta":"beta",
            "shortName":"name","sector":"sector","industry":"industry",
            "country":"country","currency":"currency",
            "recommendationKey":"analyst_rec","targetMeanPrice":"analyst_tgt",
            "targetHighPrice":"analyst_tgt_high","targetLowPrice":"analyst_tgt_low",
            "numberOfAnalystOpinions":"analyst_n",
            "trailingEps":"eps","forwardEps":"eps_fwd",
            "trailingPegRatio":"peg","priceToSalesTrailing12Months":"ps",
            "totalRevenue":"revenue","totalDebt":"total_debt",
            "freeCashflow":"fcf","operatingCashflow":"ocf",
            "bookValue":"book_value","sharesOutstanding":"shares",
            "fiftyTwoWeekHigh":"high_52w_fund","fiftyTwoWeekLow":"low_52w_fund",
        }
        for src, dst in keys.items():
            v = info.get(src)
            if v is not None:
                f[dst] = round(v,4) if isinstance(v,float) else v
    except Exception as e:
        f["error"] = str(e)
    return f

def _deep_valuation(ticker, fund, tech):
    """
    Compute multiple valuation methods to triangulate fair value:
    1. Analyst consensus target (direct)
    2. Graham Number (sqrt of 22.5 * EPS * Book Value)
    3. PEG-based target (EPS_fwd * growth_rate * 15)
    4. DCF-lite (FCF / (WACC - g), simplified)
    5. EV/EBITDA peer multiple implied price
    Then compute implied upside % for each method.
    """
    v = {"ticker": ticker, "methods": {}, "fair_value_avg": None,
          "upside_pct": None, "growth_tier": None}
    current = tech.get("price")
    if not current or current <= 0:
        return v

    estimates = []

    # Method 1: Analyst mean target
    tgt = fund.get("analyst_tgt")
    if tgt and tgt > 0:
        v["methods"]["analyst_target"] = round(float(tgt), 2)
        estimates.append(float(tgt))

    # Method 2: Graham Number = sqrt(22.5 * EPS * Book Value)
    eps = fund.get("eps_fwd") or fund.get("eps")
    bv  = fund.get("book_value")
    if eps and eps > 0 and bv and bv > 0:
        graham = round(math.sqrt(22.5 * eps * bv), 2)
        v["methods"]["graham_number"] = graham
        estimates.append(graham)

    # Method 3: PEG-based target (forward EPS * sector median PE adjusted for growth)
    eps_fwd    = fund.get("eps_fwd")
    earn_growth= fund.get("earn_growth")  # decimal e.g. 0.18 = 18%
    if eps_fwd and eps_fwd > 0 and earn_growth and earn_growth > 0:
        # PEG-fair PE = growth rate as %, cap between 10-40
        fair_pe = min(40, max(10, earn_growth * 100))
        peg_target = round(eps_fwd * fair_pe, 2)
        v["methods"]["peg_based_target"] = peg_target
        estimates.append(peg_target)

    # Method 4: DCF-lite using FCF yield
    # fair_value = FCF_per_share / (discount_rate - growth)
    fcf    = fund.get("fcf")
    shares = fund.get("shares")
    if fcf and fcf > 0 and shares and shares > 0:
        fcf_per_share = fcf / shares
        g    = min(0.08, max(0.02, (earn_growth or 0.05)))  # terminal growth
        wacc = 0.12  # assumed 12% cost of capital for Indian mid-large caps
        if wacc > g:
            dcf_value = round(fcf_per_share / (wacc - g), 2)
            if dcf_value > 0:
                v["methods"]["dcf_lite"] = dcf_value
                estimates.append(dcf_value)

    # Method 5: EV/EBITDA reverse — estimate price from sector median EV/EBITDA
    ev_ebitda = fund.get("ev_ebitda")
    sector    = fund.get("sector", "")
    # Rough sector median EV/EBITDA benchmarks for Indian markets
    sector_ev_ebitda = {
        "Technology": 25, "Financial Services": 18, "Consumer Defensive": 30,
        "Healthcare": 28, "Energy": 12, "Industrials": 18,
        "Consumer Cyclical": 20, "Communication Services": 22,
        "Basic Materials": 14, "Real Estate": 20, "Utilities": 14,
    }
    benchmark = sector_ev_ebitda.get(sector, 18)
    if ev_ebitda and ev_ebitda > 0:
        # If trading at premium/discount to benchmark, imply a fair price
        premium_discount = benchmark / ev_ebitda
        implied_price = round(current * premium_discount, 2)
        v["methods"]["ev_ebitda_implied"] = implied_price
        estimates.append(implied_price)

    # Average all available estimates → fair value
    if estimates:
        # Weight analyst target higher if available (it incorporates many factors)
        if "analyst_target" in v["methods"] and len(estimates) > 1:
            fair_avg = (v["methods"]["analyst_target"] * 2 + sum(e for e in estimates if e != v["methods"]["analyst_target"])) / (len(estimates) + 1)
        else:
            fair_avg = sum(estimates) / len(estimates)

        v["fair_value_avg"]  = round(fair_avg, 2)
        v["upside_pct"]      = round((fair_avg / current - 1) * 100, 1)

        # Growth tier
        u = v["upside_pct"]
        if   u >= 50: v["growth_tier"] = "50%+ UPSIDE"
        elif u >= 40: v["growth_tier"] = "40%+ UPSIDE"
        elif u >= 30: v["growth_tier"] = "30%+ UPSIDE"
        elif u >= 20: v["growth_tier"] = "20%+ UPSIDE"
        elif u >= 10: v["growth_tier"] = "10%+ UPSIDE"
        elif u >= 0:  v["growth_tier"] = "FAIR VALUE"
        else:         v["growth_tier"] = "OVERVALUED"

    return v

def _price_projections(ticker, fund, tech, valuation):
    """
    Project prices at 1M, 3M, 6M, 12M using:
    - Analyst target as the 12M anchor
    - Historical growth trajectory to interpolate shorter horizons
    - Volatility-based confidence range (± 1 std dev)
    """
    proj = {}
    current    = tech.get("price")
    fair_value = valuation.get("fair_value_avg")
    if not current or not fair_value:
        return proj

    # Monthly growth rate implied by fair value over 12M
    implied_annual_return = (fair_value / current) - 1
    monthly_rate = (1 + implied_annual_return) ** (1/12) - 1

    # Annualised vol to monthly std dev
    vol_annual = tech.get("volatility_annual", 25)
    monthly_std = (vol_annual / 100) / math.sqrt(12)

    for months in [1, 3, 6, 12]:
        projected = current * ((1 + monthly_rate) ** months)
        std_range  = projected * monthly_std * math.sqrt(months)
        proj[f"{months}m"] = {
            "price":     round(projected, 2),
            "upside_pct": round((projected / current - 1) * 100, 1),
            "bull_case":  round(projected + std_range, 2),
            "bear_case":  round(max(projected - std_range, current * 0.5), 2),
        }
    return proj

def _llm_analyse(ticker, name, fund, tech):
    prompt = f"""You are a senior equity research analyst at a top Indian asset management firm.

TICKER: {ticker} | COMPANY: {name}
SECTOR: {fund.get('sector','?')} | INDUSTRY: {fund.get('industry','?')}

PRICE PERFORMANCE:
- Current: {tech.get('price')} | 1W: {tech.get('chg_1w')}% | 1M: {tech.get('chg_1m')}%
- 3M: {tech.get('chg_3m')}% | 6M: {tech.get('chg_6m')}% | 1Y: {tech.get('chg_1y')}%
- 52W High: {tech.get('high_52w')} | 52W Low: {tech.get('low_52w')}
- % from 52W High: {tech.get('pct_from_52w_high')}%
- Annual Volatility: {tech.get('volatility_annual')}%

TECHNICALS:
- RSI(14): {tech.get('rsi')} [{tech.get('rsi_sig')}]
- MACD bullish: {tech.get('macd_bull')}
- BB position: {tech.get('bb_pos')} (pct={tech.get('bb_pct')})
- EMA20={tech.get('ema20')} EMA50={tech.get('ema50')} EMA200={tech.get('ema200')}
- Golden cross: {tech.get('golden_cross')} | Volume: {tech.get('vol_trend')}

FUNDAMENTALS:
- P/E trail/fwd: {fund.get('pe_trail')} / {fund.get('pe_fwd')} | PEG: {fund.get('peg')}
- EV/EBITDA: {fund.get('ev_ebitda')} | P/B: {fund.get('pb')} | P/S: {fund.get('ps')}
- Debt/Equity: {fund.get('debt_eq')} | Current Ratio: {fund.get('curr_ratio')}
- ROE: {fund.get('roe')} | ROA: {fund.get('roa')} | Op Margin: {fund.get('op_margin')}
- Revenue Growth YoY: {fund.get('rev_growth')} | Earnings Growth: {fund.get('earn_growth')}
- Profit Margin: {fund.get('profit_margin')} | Free Cash Flow: {fund.get('fcf')}
- Dividend Yield: {fund.get('div_yield')} | Beta: {fund.get('beta')}
- Market Cap: {fund.get('mktcap')} | Enterprise Value: {fund.get('ev')}
- Analyst consensus: {fund.get('analyst_rec')} | Target: {fund.get('analyst_tgt')}
- Target High: {fund.get('analyst_tgt_high')} | Target Low: {fund.get('analyst_tgt_low')}
- Analyst count: {fund.get('analyst_n')}

Return ONLY valid JSON (no markdown fences):
{{
  "signal": "BUY|HOLD|SELL|AVOID",
  "conviction": 0.0-1.0,
  "risk": "LOW|MEDIUM|HIGH",
  "strengths": ["...","...","..."],
  "concerns": ["...","..."],
  "thesis": "3-4 sentence detailed investment thesis",
  "key_risk": "2 sentence key risk statement",
  "valuation": "2 sentence valuation commentary — cheap/fair/expensive vs sector peers",
  "growth_drivers": "2 sentence explanation of main growth catalysts",
  "price_target_12m": <number or null>,
  "price_target_rationale": "1 sentence explaining your 12M target",
  "time_horizon": "SHORT(1-3M)|MEDIUM(3-12M)|LONG(12M+)"
}}"""

    try:
        resp = llm.invoke([
            SystemMessage(content="Senior equity analyst at a top Indian AMC. Return ONLY valid JSON."),
            HumanMessage(content=prompt),
        ])
        c = re.sub(r'^```json\s*|\s*```$', '', resp.content.strip())
        return json.loads(c)
    except Exception as e:
        warn(f"{ticker}: LLM parse failed — {e}")
        return {
            "signal":"HOLD","conviction":0.5,"risk":"MEDIUM",
            "strengths":[],"concerns":[],"thesis":"Analysis unavailable",
            "key_risk":"N/A","valuation":"N/A","growth_drivers":"N/A",
            "price_target_12m": None,"price_target_rationale":"N/A",
            "time_horizon":"MEDIUM(3-12M)"
        }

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
                "Given a research interest, return a JSON array of 6-10 tickers. "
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
            tickers = DEFAULT_WATCHLIST[:8]
            warn("LLM ticker resolution failed, using default watchlist")

    tickers = [str(t) for t in tickers[:10]]
    print(f"  Query: {ui}")
    print(f"  Tickers ({len(tickers)}): {tickers}")
    return {"tickers": tickers, "stock_analyses": [], "errors": []}

# ════════════════════════════════════════════════════════════════
# NODE 2: ANALYSE ALL
# ════════════════════════════════════════════════════════════════
def analyse_all(state: StockState) -> dict:
    sep("NODE 2 — ANALYSE: live data + TA + fundamentals + LLM signal")
    analyses, errors = [], []

    for idx, ticker in enumerate(state["tickers"]):
        print(f"\n  [{idx+1}/{len(state['tickers'])}] {ticker}...")
        df = _fetch_price_data(ticker, period="1y")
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
            "sector": fund.get("sector","Unknown"),
            "industry": fund.get("industry","?"),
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
# NODE 3: VALUATE — deep valuation + price projections (NEW)
# ════════════════════════════════════════════════════════════════
def valuate_all(state: StockState) -> dict:
    sep("NODE 3 — VALUATE: DCF, Graham Number, PEG target, price projections")
    analyses   = state["stock_analyses"]
    valuations = []

    for a in analyses:
        ticker = a["ticker"]
        tech   = a["tech"]
        fund   = a["fund"]
        llm_r  = a["llm"]

        # If LLM provided a 12M price target, use it to anchor analyst_tgt
        llm_tgt = llm_r.get("price_target_12m")
        if llm_tgt and not fund.get("analyst_tgt"):
            fund["analyst_tgt"] = float(llm_tgt)

        val  = _deep_valuation(ticker, fund, tech)
        proj = _price_projections(ticker, fund, tech, val)
        val["projections"] = proj

        current = tech.get("price", 0)
        tier    = val.get("growth_tier","?")
        upside  = val.get("upside_pct")
        fv      = val.get("fair_value_avg")

        print(f"  {ticker:<18} current={current:>8}  fair_value={str(fv):>8}  "
              f"upside={str(upside)+'%':>8}  tier={tier}")
        valuations.append({"ticker": ticker, **val})

    # Build growth tier buckets
    tiers = {"50%+ UPSIDE":[], "40%+ UPSIDE":[], "30%+ UPSIDE":[],
              "20%+ UPSIDE":[], "10%+ UPSIDE":[], "FAIR VALUE":[], "OVERVALUED":[]}
    for v in valuations:
        t = v.get("growth_tier","OVERVALUED")
        if t in tiers:
            tiers[t].append(v["ticker"])

    return {"valuations": valuations, "growth_tiers": tiers}

# ════════════════════════════════════════════════════════════════
# NODE 4: NEWS
# ════════════════════════════════════════════════════════════════
def fetch_news(state: StockState) -> dict:
    sep("NODE 4 — NEWS")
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
            query_str = f"{nm} {t} stock earnings results outlook 2024 2025"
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
                f"- {r.get('title','')}: {r.get('content','')[:200]} [{r.get('url','')}]"
                for r in items[:4]
            ]
            news_map[t] = "\n".join(lines) or "No recent news."
        except Exception as e:
            news_map[t] = f"News fetch failed: {e}"
    print(f"  News fetched for {len(news_map)} stocks")
    return {"news_map": news_map}

# ════════════════════════════════════════════════════════════════
# NODE 5: RANK + SECTOR PICKS (NEW: sector-wise top picks)
# ════════════════════════════════════════════════════════════════
def rank_stocks(state: StockState) -> dict:
    sep("NODE 5 — RANK + SECTOR PICKS")
    analyses   = state["stock_analyses"]
    news       = state.get("news_map", {})
    valuations = {v["ticker"]: v for v in state.get("valuations",[])}

    if not analyses:
        return {"ranked_stocks": [], "sector_picks": {}}

    # Build summary for LLM ranking
    summaries = []
    for a in analyses:
        t  = a["ticker"]
        vl = valuations.get(t, {})
        summaries.append(
            f"TICKER:{t}|{a.get('name','')}|{a.get('sector','')}|{a.get('industry','')}\n"
            f"Signal:{a.get('signal')} Conviction:{a.get('conviction'):.2f} Risk:{a.get('risk')}\n"
            f"Price:{a['tech'].get('price')} 3M:{a['tech'].get('chg_3m')}% 1Y:{a['tech'].get('chg_1y')}%\n"
            f"RSI:{a['tech'].get('rsi')} MACD_bull:{a['tech'].get('macd_bull')} Vol:{a['tech'].get('volatility_annual')}%\n"
            f"PE_fwd:{a['fund'].get('pe_fwd')} ROE:{a['fund'].get('roe')} RevGrowth:{a['fund'].get('rev_growth')}\n"
            f"FairValue:{vl.get('fair_value_avg')} Upside:{vl.get('upside_pct')}% Tier:{vl.get('growth_tier')}\n"
            f"Thesis:{a['llm'].get('thesis','')[:150]}\n"
            f"News:{news.get(t,'')[:150]}"
        )

    resp = llm.invoke([
        SystemMessage(content="Senior portfolio manager at a top Indian AMC. Return ONLY valid JSON."),
        HumanMessage(content=(
            "Rank ALL these stocks from most to least recommended. "
            "Consider: conviction, upside potential, growth tier, fundamentals, technicals, news.\n\n"
            "STOCKS:\n" + "\n---\n".join(summaries) + "\n\n"
            "Return a JSON array ranked #1=best:\n"
            '[{"rank":1,"ticker":"X","final_signal":"STRONG BUY|BUY|HOLD|SELL|AVOID",'
            '"conviction":0.0-1.0,"rationale":"2-3 sentences covering valuation and growth",'
            '"allocation_pct":0-25,"stop_loss":"specific stop-loss level or % guidance",'
            '"catalyst":"main near-term catalyst to watch"}]'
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
              "stop_loss": "Set stop-loss 7-10% below entry",
              "catalyst": "Monitor quarterly earnings"}
            for i, a in enumerate(sorted(analyses,
                                          key=lambda x: x.get("conviction",0),
                                          reverse=True))
        ]

    by_ticker = {a["ticker"]: a for a in analyses}
    for r in ranked:
        r["analysis"]   = by_ticker.get(r["ticker"], {})
        r["valuation"]  = valuations.get(r["ticker"], {})

    # Sector-wise top picks — best-ranked stock per sector
    sector_picks = {}
    for r in ranked:
        sector = r.get("analysis",{}).get("sector","Unknown")
        if sector not in sector_picks:
            sector_picks[sector] = r   # first (highest-ranked) per sector

    print(f"  Ranked {len(ranked)} stocks across {len(sector_picks)} sectors")
    for r in ranked[:5]:
        a = r.get("analysis",{})
        v = r.get("valuation",{})
        print(f"    #{r['rank']:2} {r['ticker']:<18} {r['final_signal']:<12} "
              f"conviction={r['conviction']:.0%} upside={v.get('upside_pct','?')}% "
              f"tier={v.get('growth_tier','?')}")

    print("\n  Sector top picks:")
    for sector, r in sector_picks.items():
        print(f"    {sector:<30} → {r['ticker']} ({r['final_signal']})")

    return {"ranked_stocks": ranked, "sector_picks": sector_picks}

# ════════════════════════════════════════════════════════════════
# NODE 6: GENERATE REPORT (full upgrade)
# ════════════════════════════════════════════════════════════════
def generate_report(state: StockState) -> dict:
    sep("NODE 6 — REPORT")
    ranked       = state["ranked_stocks"]
    ts           = state["run_ts"]
    ui           = state["user_input"]
    news         = state.get("news_map", {})
    growth_tiers = state.get("growth_tiers", {})
    sector_picks = state.get("sector_picks", {})

    lines = [
        f"# Stock Market Analysis Report\n",
        f"**Generated:** {ts}  \n**Query:** {ui}  \n**Stocks analysed:** {len(ranked)}\n\n",
        "> **DISCLAIMER:** For research and informational purposes only. ",
        "Not financial advice. Not a recommendation to buy or sell any security. ",
        "Price projections are model-based estimates, not guarantees. ",
        "Consult a SEBI-registered investment advisor before investing.\n\n---\n\n",
    ]

    # ── EXECUTIVE SUMMARY ──────────────────────────────────────────────
    lines.append("## Executive Summary\n\n")
    sig_counts = Counter(r.get("final_signal","HOLD") for r in ranked)
    lines.append("| Signal | Count |\n|---|---|\n")
    for sig, cnt in sorted(sig_counts.items()):
        lines.append(f"| {sig} | {cnt} |\n")
    lines.append("\n")

    # ── GROWTH TIER CLASSIFICATION (NEW) ──────────────────────────────
    lines.append("---\n\n## Growth Tier Classification — Upside Potential\n\n")
    lines.append("> Based on weighted average of: analyst consensus target, Graham Number, "
                  "PEG-based fair value, DCF-lite, and EV/EBITDA peer multiple.\n\n")
    tier_order = ["50%+ UPSIDE","40%+ UPSIDE","30%+ UPSIDE","20%+ UPSIDE",
                   "10%+ UPSIDE","FAIR VALUE","OVERVALUED"]
    tier_icons = {"50%+ UPSIDE":"🚀","40%+ UPSIDE":"🟢","30%+ UPSIDE":"🟩",
                   "20%+ UPSIDE":"🟡","10%+ UPSIDE":"🔵","FAIR VALUE":"⚪","OVERVALUED":"🔴"}
    for tier in tier_order:
        tickers_in_tier = growth_tiers.get(tier, [])
        if tickers_in_tier:
            icon = tier_icons.get(tier,"")
            lines.append(f"### {icon} {tier}\n")
            lines.append("| Ticker | Company | Sector | Current Price | Fair Value | Upside | Signal |\n")
            lines.append("|---|---|---|---|---|---|---|\n")
            for ticker in tickers_in_tier:
                r = next((x for x in ranked if x["ticker"]==ticker), {})
                a = r.get("analysis",{})
                v = r.get("valuation",{})
                lines.append(
                    f"| **{ticker}** | {a.get('name','')} | {a.get('sector','')} | "
                    f"{a.get('tech',{}).get('price','?')} | "
                    f"{v.get('fair_value_avg','?')} | "
                    f"**{v.get('upside_pct','?')}%** | "
                    f"{r.get('final_signal','?')} |\n"
                )
            lines.append("\n")

    # ── PRICE PROJECTION TABLE (NEW) ──────────────────────────────────
    lines.append("---\n\n## Price Projections — 1M / 3M / 6M / 12M\n\n")
    lines.append("> Projections based on analyst targets, historical growth trajectory, "
                  "and volatility-adjusted confidence intervals.\n\n")
    lines.append("| Ticker | Company | Current | 1M Target | 3M Target | 6M Target | "
                  "12M Target | 12M Upside | Bull (12M) | Bear (12M) |\n")
    lines.append("|---|---|---|---|---|---|---|---|---|---|\n")
    for r in ranked:
        a  = r.get("analysis",{})
        v  = r.get("valuation",{})
        p  = v.get("projections",{})
        cur = a.get("tech",{}).get("price","?")
        p1m  = p.get("1m",{}).get("price","?")
        p3m  = p.get("3m",{}).get("price","?")
        p6m  = p.get("6m",{}).get("price","?")
        p12m = p.get("12m",{}).get("price","?")
        up12 = p.get("12m",{}).get("upside_pct","?")
        bull = p.get("12m",{}).get("bull_case","?")
        bear = p.get("12m",{}).get("bear_case","?")
        lines.append(
            f"| **{r['ticker']}** | {a.get('name','')} | {cur} | {p1m} | {p3m} | "
            f"{p6m} | {p12m} | **{up12}%** | {bull} | {bear} |\n"
        )
    lines.append("\n")

    # ── SECTOR-WISE TOP PICKS (NEW) ────────────────────────────────────
    lines.append("---\n\n## Sector-Wise Top Picks\n\n")
    lines.append("| Sector | Top Pick | Signal | Conviction | Upside | Rationale |\n")
    lines.append("|---|---|---|---|---|---|\n")
    for sector, r in sorted(sector_picks.items()):
        v = r.get("valuation",{})
        lines.append(
            f"| {sector} | **{r['ticker']}** | {r.get('final_signal','?')} | "
            f"{r.get('conviction',0):.0%} | {v.get('upside_pct','?')}% | "
            f"{r.get('rationale','')[:80]} |\n"
        )
    lines.append("\n")

    # ── PORTFOLIO ALLOCATION ───────────────────────────────────────────
    buys = [r for r in ranked if r.get("final_signal") in ("STRONG BUY","BUY")]
    if buys:
        lines.append("---\n\n## Suggested Portfolio Allocation — Buy Candidates\n\n")
        lines.append("| Rank | Ticker | Company | Signal | Allocation % | Stop-Loss | Catalyst |\n")
        lines.append("|---|---|---|---|---|---|---|\n")
        for r in buys:
            a = r.get("analysis",{})
            lines.append(
                f"| #{r['rank']} | **{r['ticker']}** | {a.get('name','')} | "
                f"{r['final_signal']} | {r.get('allocation_pct','?')}% | "
                f"{r.get('stop_loss','7-10% below entry')} | "
                f"{r.get('catalyst','Monitor earnings')} |\n"
            )
        lines.append("\n> Research-based suggestions only. Adjust for your risk tolerance.\n\n")

    # ── DETAILED PER-STOCK CARDS ───────────────────────────────────────
    lines.append("---\n\n## Detailed Stock Analysis Cards\n\n")
    for r in ranked:
        a      = r.get("analysis",{})
        llm_r  = a.get("llm",{})
        tech   = a.get("tech",{})
        fund   = a.get("fund",{})
        v      = r.get("valuation",{})
        proj   = v.get("projections",{})
        ticker = r["ticker"]
        sig    = r.get("final_signal","HOLD")
        badge  = {"STRONG BUY":"🚀","BUY":"🟢","HOLD":"🟡",
                   "SELL":"🔴","AVOID":"⛔"}.get(sig,"⚪")

        lines.append(f"### {badge} #{r['rank']} — {ticker}: {a.get('name',ticker)}\n\n")
        lines.append(
            f"**Signal:** {sig}  |  **Conviction:** {r['conviction']:.0%}  |  "
            f"**Risk:** {a.get('risk','?')}  |  **Sector:** {a.get('sector','?')}  |  "
            f"**Growth Tier:** {v.get('growth_tier','?')}\n\n"
        )
        lines.append(f"**Investment Thesis:**  \n{llm_r.get('thesis','')}\n\n")
        lines.append(f"**Growth Drivers:**  \n{llm_r.get('growth_drivers','')}\n\n")
        lines.append(f"**Key Risk:**  \n{llm_r.get('key_risk','')}\n\n")
        lines.append(f"**Valuation Commentary:**  \n{llm_r.get('valuation','')}\n\n")
        lines.append(
            f"**Suggested Allocation:** {r.get('allocation_pct','?')}%  |  "
            f"**Stop-Loss:** {r.get('stop_loss','7-10% below entry')}  |  "
            f"**Time Horizon:** {llm_r.get('time_horizon','')}  |  "
            f"**Key Catalyst:** {r.get('catalyst','Monitor quarterly earnings')}\n\n"
        )

        # Valuation methods
        methods = v.get("methods",{})
        if methods:
            lines.append("**Valuation Methods:**\n\n")
            lines.append("| Method | Implied Fair Value | Upside from Current |\n|---|---|---|\n")
            current = tech.get("price",0)
            for meth, fv in methods.items():
                upside = round((fv/current-1)*100,1) if current else "?"
                lines.append(f"| {meth.replace('_',' ').title()} | {fv} | {upside}% |\n")
            lines.append(f"| **Weighted Average** | **{v.get('fair_value_avg','?')}** | "
                          f"**{v.get('upside_pct','?')}%** |\n\n")

        # Price projections
        if proj:
            lines.append("**Price Projections:**\n\n")
            lines.append("| Horizon | Base Target | Upside | Bull Case | Bear Case |\n|---|---|---|---|---|\n")
            for months, label in [(1,"1 Month"),(3,"3 Months"),(6,"6 Months"),(12,"12 Months")]:
                p = proj.get(f"{months}m",{})
                lines.append(
                    f"| {label} | {p.get('price','?')} | {p.get('upside_pct','?')}% | "
                    f"{p.get('bull_case','?')} | {p.get('bear_case','?')} |\n"
                )
            lines.append("\n")

        # Price snapshot
        lines.append("**Price Snapshot:**\n\n")
        lines.append("| Metric | Value |\n|---|---|\n")
        for lbl, key in [("Current Price","price"),("1W Change%","chg_1w"),
                           ("1M Change%","chg_1m"),("3M Change%","chg_3m"),
                           ("6M Change%","chg_6m"),("1Y Change%","chg_1y"),
                           ("% from 52W High","pct_from_52w_high"),
                           ("52W High","high_52w"),("52W Low","low_52w"),
                           ("Annual Volatility%","volatility_annual")]:
            val = tech.get(key)
            if val is not None: lines.append(f"| {lbl} | {val} |\n")
        lines.append("\n")

        # Technicals
        if TA_AVAILABLE and tech.get("rsi"):
            lines.append("**Technical Indicators:**\n\n")
            lines.append("| Indicator | Value | Signal |\n|---|---|---|\n")
            lines.append(f"| RSI(14) | {tech.get('rsi')} | {tech.get('rsi_sig','').upper()} |\n")
            if tech.get("macd_bull") is not None:
                lines.append(f"| MACD | {tech.get('macd')} | {'BULLISH' if tech['macd_bull'] else 'BEARISH'} |\n")
            if tech.get("bb_pos"):
                lines.append(f"| Bollinger | pct={tech.get('bb_pct')} | {tech['bb_pos'].upper()} |\n")
            if tech.get("golden_cross") is not None:
                lines.append(
                    f"| EMA20 vs EMA50 | {tech.get('ema20')} vs {tech.get('ema50')} | "
                    f"{'GOLDEN CROSS' if tech['golden_cross'] else 'DEATH CROSS'} |\n"
                )
            lines.append(f"| Volume | — | {tech.get('vol_trend','?').upper()} |\n\n")

        # Fundamentals
        lines.append("**Fundamentals:**\n\n")
        lines.append("| Metric | Value |\n|---|---|\n")
        for lbl, key in [
            ("P/E Trailing","pe_trail"),("P/E Forward","pe_fwd"),
            ("EV/EBITDA","ev_ebitda"),("P/B","pb"),("P/S","ps"),("PEG","peg"),
            ("Debt/Equity","debt_eq"),("Current Ratio","curr_ratio"),("Quick Ratio","quick_ratio"),
            ("ROE","roe"),("ROA","roa"),("Operating Margin","op_margin"),
            ("Revenue Growth","rev_growth"),("Earnings Growth","earn_growth"),
            ("Profit Margin","profit_margin"),("Free Cash Flow","fcf"),
            ("Dividend Yield","div_yield"),("Beta","beta"),
            ("Analyst Consensus","analyst_rec"),("Analyst Target","analyst_tgt"),
            ("Target High","analyst_tgt_high"),("Target Low","analyst_tgt_low"),
        ]:
            val = fund.get(key)
            if val is not None: lines.append(f"| {lbl} | {val} |\n")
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

    if state.get("errors"):
        lines.append("## Data Warnings\n\n")
        for e in state["errors"]: lines.append(f"- {e}\n")

    return {"report_md": "".join(lines)}

# ════════════════════════════════════════════════════════════════
# NODE 7: SAVE
# ════════════════════════════════════════════════════════════════
def save_report(state: StockState) -> dict:
    sep("NODE 7 — SAVE")
    ts   = state["run_ts"].replace(":","").replace(" ","_")
    path = Path(__file__).parent / f"stock_report_{ts}.md"
    path.write_text(state["report_md"], encoding="utf-8")
    wc   = len(state["report_md"].split())
    print(f"  Saved: {path.name}  ({wc} words)")
    return {"report_path": str(path)}

# ════════════════════════════════════════════════════════════════
# BUILD GRAPH
# ════════════════════════════════════════════════════════════════
def build_graph():
    b = StateGraph(StockState)
    b.add_node("plan_watchlist",  plan_watchlist)
    b.add_node("analyse_all",     analyse_all)
    b.add_node("valuate_all",     valuate_all)
    b.add_node("fetch_news",      fetch_news)
    b.add_node("rank_stocks",     rank_stocks)
    b.add_node("generate_report", generate_report)
    b.add_node("save_report",     save_report)

    b.set_entry_point("plan_watchlist")
    b.add_edge("plan_watchlist",  "analyse_all")
    b.add_edge("analyse_all",     "valuate_all")   # NEW
    b.add_edge("valuate_all",     "fetch_news")    # NEW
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
    print(f"  STOCK MARKET ANALYSIS AGENT v2")
    print(f"  Query: {user_input}")
    print(f"  Time:  {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  DISCLAIMER: Research only. Not financial advice.")
    print(f"{'='*66}")

    t0   = time.time()
    init: StockState = {
        "user_input":     user_input,
        "tickers":        [],
        "stock_analyses": [],
        "valuations":     [],
        "news_map":       {},
        "ranked_stocks":  [],
        "sector_picks":   {},
        "growth_tiers":   {},
        "report_md":      None,
        "report_path":    None,
        "run_ts":         datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "errors":         [],
    }

    final = build_graph().invoke(init)
    elapsed = round(time.time()-t0, 1)

    print(f"\n{'='*66}")
    print(f"  DONE in {elapsed}s")
    print(f"  Stocks analysed: {len(final['stock_analyses'])}")
    print(f"  Report: {final.get('report_path','not saved')}")
    print(f"{'='*66}\n")

    # Print growth tier summary
    print("  GROWTH TIERS:\n")
    for tier in ["50%+ UPSIDE","40%+ UPSIDE","30%+ UPSIDE","20%+ UPSIDE","10%+ UPSIDE"]:
        tickers = final.get("growth_tiers",{}).get(tier,[])
        if tickers:
            print(f"  {tier:<18} → {', '.join(tickers)}")

    print("\n  TOP PICKS:\n")
    for r in final["ranked_stocks"][:5]:
        a = r.get("analysis",{})
        v = r.get("valuation",{})
        print(f"  #{r['rank']:2} {r['ticker']:<18} {r['final_signal']:<12} "
              f"conviction={r['conviction']:.0%}  "
              f"upside={v.get('upside_pct','?')}%  "
              f"tier={v.get('growth_tier','?')}")
        print(f"       {a.get('name','')}")
        p12 = v.get("projections",{}).get("12m",{})
        if p12:
            print(f"       Price now: {a.get('tech',{}).get('price','?')} → "
                  f"12M target: {p12.get('price','?')} "
                  f"(bull: {p12.get('bull_case','?')} / bear: {p12.get('bear_case','?')})")
        print()

    return final


if __name__ == "__main__":
    user_input = " ".join(sys.argv[1:]) if len(sys.argv) > 1 \
        else "Top Indian large cap stocks for long term investment"
    run_analysis(user_input)
