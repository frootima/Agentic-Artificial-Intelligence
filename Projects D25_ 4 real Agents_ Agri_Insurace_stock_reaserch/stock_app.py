"""
stock_app.py — Stock Analysis Agent: Streamlit UI
==================================================
Run: streamlit run stock_app.py
"""
import os, sys, time
from pathlib import Path
from datetime import datetime

try:
    from dotenv import load_dotenv
    for f in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (f/".env").exists(): load_dotenv(f/".env"); break
except ImportError:
    pass

import streamlit as st

OPENAI  = os.environ.get("OPENAI_API_KEY","")
TAVILY  = os.environ.get("TAVILY_API_KEY","")

st.set_page_config(page_title="Stock Analysis Agent",page_icon="📈",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E 0%,#0d1f3c 100%);
      padding:24px 32px;border-radius:12px;border-left:5px solid #F5A623;margin-bottom:24px}
.hero h1{color:#fff;font-size:26px;font-weight:800;margin:0}
.hero p{color:#8BA4C8;font-size:13px;margin:6px 0 0}
.node{background:#060d1a;border-radius:8px;padding:8px 14px;font-family:monospace;
      font-size:12px;color:#7ec8e3;margin:3px 0;border-left:4px solid #00C9A7}
.node.done{border-left-color:#27ae60;color:#a8e6c4}
.stock-card{background:#0d1b2e;border-radius:10px;padding:14px 18px;
            margin:8px 0;border-left:5px solid #F5A623}
.stock-card.buy{border-left-color:#27ae60}
.stock-card.hold{border-left-color:#F5A623}
.stock-card.sell{border-left-color:#e74c3c}
.stock-card.avoid{border-left-color:#8e44ad}
.stock-card h3{color:#fff;font-size:15px;margin:0 0 6px}
.stock-card p{color:#CBD5E0;font-size:12px;margin:2px 0}
.badge{font-size:11px;font-weight:700;padding:3px 10px;border-radius:12px;
       display:inline-block;margin-right:8px}
.badge.buy{background:#1a3a25;color:#27ae60}
.badge.strongbuy{background:#0d2a1a;color:#2ecc71}
.badge.hold{background:#3a2f1a;color:#F5A623}
.badge.sell{background:#3a1a1a;color:#e74c3c}
.badge.avoid{background:#2a1a3a;color:#9b59b6}
.metric{background:#080F1E;border-radius:10px;padding:12px;text-align:center;
        border:1px solid rgba(255,255,255,.08)}
.metric .val{font-size:24px;font-weight:800;color:#F5A623}
.metric .lbl{font-size:10px;color:#8BA4C8;margin-top:2px}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>📈 Stock Market Analysis Agent</h1>
<p>LangGraph · Yahoo Finance · Technical Analysis · Real Tavily News · GPT-4o Research · 10 Stocks in Parallel</p>
</div>
""", unsafe_allow_html=True)

if not OPENAI or not TAVILY:
    missing = [k for k,v in {"OPENAI_API_KEY":OPENAI,"TAVILY_API_KEY":TAVILY}.items() if not v]
    st.error(f"**Setup required** — missing: {', '.join(missing)}\n\n"
             "```\nOPENAI_API_KEY=sk-...\nTAVILY_API_KEY=tvly-...\n```\n"
             "Free Tavily key: https://tavily.com")
    st.stop()

try:
    from stock_analysis_agent import build_graph, StockState, DEFAULT_WATCHLIST
except ImportError as e:
    st.error(f"**Package missing:** {e}\n\n```\npip install langgraph langchain-openai "
             "langchain-tavily langchain-core yfinance ta pandas numpy python-dotenv\n```")
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown("### How it works")
    for n,d in [("1. PLAN","LLM resolves query to tickers"),
                 ("2. ANALYSE ALL","yfinance + TA + fundamentals + LLM per stock"),
                 ("3. NEWS","Tavily real news per top candidate"),
                 ("4. RANK","LLM cross-compares → conviction ranking"),
                 ("5. REPORT","Full markdown report saved")]:
        st.markdown(f'<div class="node"><b>{n}</b><br>{d}</div>',unsafe_allow_html=True)
    st.markdown("---")
    st.caption("DISCLAIMER: Research only. Not financial advice. "
               "Not a recommendation to buy or sell any security.")

# Input
st.markdown("### What do you want to research?")
c1,c2 = st.columns([3,1])
with c1:
    query = st.text_input("query",label_visibility="collapsed",
                           placeholder='e.g. "Top Indian IT stocks" or "INFY TCS WIPRO HDFCBANK"')
with c2:
    run_btn = st.button("Run Analysis",type="primary",use_container_width=True)

st.markdown("**Quick starts:**")
sc = st.columns(4)
samples = [
    "Top Indian large cap stocks",
    "INFY TCS WIPRO HDFCBANK ICICIBANK",
    "Indian banking sector stocks",
    "AAPL MSFT NVDA GOOGL AMZN",
]
for i,s in enumerate(samples):
    if sc[i].button(s,key=f"s{i}",use_container_width=True): query=s

# Run
if (run_btn and query) or (query in samples):
    if not query: st.warning("Enter a query first."); st.stop()
    st.markdown("---")
    st.markdown("### Agent Running")

    node_slots = {}
    for n in ["plan_watchlist", "analyse_all (sequential)",
               "fetch_news", "rank_stocks", "generate_report", "save_report"]:
        node_slots[n] = st.empty()
        node_slots[n].markdown(f'<div class="node">⏳ {n}</div>',unsafe_allow_html=True)

    prog = st.progress(0)
    init: StockState = {
        "user_input":query,"tickers":[],"stock_analyses":[],
        "news_map":{},"ranked_stocks":[],"report_md":None,
        "report_path":None,"run_ts":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "errors":[]
    }
    t0 = time.time()
    with st.spinner(f"Analysing... (2-4 minutes for {len(init.get('tickers', ['up to 10']))} stocks)"):
        try:
            final = build_graph().invoke(init)
        except Exception as e:
            st.error(f"Agent error: {e}"); st.stop()
    elapsed = round(time.time()-t0,1)
    prog.progress(100)
    for sl in node_slots.values():
        sl.markdown('<div class="node done">✓ done</div>',unsafe_allow_html=True)
    st.success(f"Analysis complete in {elapsed}s")

    ranked = final.get("ranked_stocks",[])
    analyses = {a["ticker"]:a for a in final.get("stock_analyses",[])}

    # Metrics
    buys = [r for r in ranked if r.get("final_signal") in ("STRONG BUY","BUY")]
    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f'<div class="metric"><div class="val">{elapsed}s</div><div class="lbl">TOTAL TIME</div></div>',unsafe_allow_html=True)
    c2.markdown(f'<div class="metric"><div class="val">{len(ranked)}</div><div class="lbl">STOCKS ANALYSED</div></div>',unsafe_allow_html=True)
    c3.markdown(f'<div class="metric"><div class="val">{len(buys)}</div><div class="lbl">BUY SIGNALS</div></div>',unsafe_allow_html=True)
    c4.markdown(f'<div class="metric"><div class="val">{len(final.get("errors",[]))}</div><div class="lbl">DATA WARNINGS</div></div>',unsafe_allow_html=True)

    # Tabs
    tab1,tab2,tab3,tab4 = st.tabs(["🏆 Rankings","📄 Full Report","📊 Charts","⚠️ Warnings"])

    with tab1:
        st.markdown("### Ranked Stocks")
        for r in ranked:
            a = analyses.get(r["ticker"],{})
            tech = a.get("tech",{})
            fund = a.get("fund",{})
            sig  = r.get("final_signal","HOLD")
            css_cls = {"STRONG BUY":"buy","BUY":"buy","HOLD":"hold",
                        "SELL":"sell","AVOID":"avoid"}.get(sig,"hold")
            badge_cls = sig.lower().replace(" ","")
            badge_map  = {"STRONG BUY":"🟢","BUY":"🟩","HOLD":"🟡","SELL":"🔴","AVOID":"⛔"}
            icon = badge_map.get(sig,"⚪")

            with st.expander(f"{icon} #{r['rank']:2} {r['ticker']} — {a.get('name','')} | {sig} | conviction {r['conviction']:.0%}"):
                rc1,rc2,rc3 = st.columns(3)
                rc1.metric("Signal",sig)
                rc2.metric("Conviction",f"{r['conviction']:.0%}")
                rc3.metric("Suggested Alloc",f"{r.get('allocation_pct','?')}%")

                st.markdown(f"**Rationale:** {r.get('rationale','')}")
                st.markdown(f"**Stop-Loss Guide:** {r.get('stop_loss','Set 7-10% below entry')}")

                pc1,pc2 = st.columns(2)
                with pc1:
                    st.markdown("**Price Performance**")
                    st.write({
                        "Price": tech.get("price"),
                        "1W %": tech.get("chg_1w"),
                        "1M %": tech.get("chg_1m"),
                        "3M %": tech.get("chg_3m"),
                        "% from 52W High": tech.get("pct_from_52w_high"),
                    })
                with pc2:
                    st.markdown("**Key Fundamentals**")
                    st.write({
                        "P/E (Fwd)": fund.get("pe_fwd"),
                        "ROE": fund.get("roe"),
                        "Rev Growth": fund.get("rev_growth"),
                        "Debt/Equity": fund.get("debt_eq"),
                        "Beta": fund.get("beta"),
                    })

                llm_r = a.get("llm",{})
                if llm_r.get("strengths"):
                    st.markdown("**Strengths:** " + " · ".join(llm_r["strengths"]))
                if llm_r.get("concerns"):
                    st.markdown("**Concerns:** " + " · ".join(llm_r["concerns"]))

    with tab2:
        st.markdown(final.get("report_md","No report generated."))
        if final.get("report_path"):
            st.download_button("⬇ Download Report (.md)",
                                data=final["report_md"],
                                file_name=Path(final["report_path"]).name,
                                mime="text/markdown")

    with tab3:
        st.markdown("### Conviction Scores")
        try:
            import pandas as pd
            df = pd.DataFrame([{
                "Ticker": r["ticker"],
                "Signal": r.get("final_signal","HOLD"),
                "Conviction": r.get("conviction",0.5),
                "Allocation %": r.get("allocation_pct",0),
                "3M Change %": analyses.get(r["ticker"],{}).get("tech",{}).get("chg_3m"),
                "RSI": analyses.get(r["ticker"],{}).get("tech",{}).get("rsi"),
            } for r in ranked])
            st.dataframe(df, use_container_width=True)
            st.bar_chart(df.set_index("Ticker")["Conviction"])
        except Exception as e:
            st.error(f"Chart error: {e}")

    with tab4:
        errors = final.get("errors",[])
        if errors:
            for e in errors: st.warning(e)
        else:
            st.success("No data warnings.")