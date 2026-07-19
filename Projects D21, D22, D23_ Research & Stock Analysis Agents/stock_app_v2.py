"""
stock_app.py — Stock Analysis Agent v2: Streamlit UI
=====================================================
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

OPENAI = os.environ.get("OPENAI_API_KEY","")
TAVILY = os.environ.get("TAVILY_API_KEY","")

st.set_page_config(page_title="Stock Analysis Agent v2",page_icon="📈",layout="wide")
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
.metric{background:#080F1E;border-radius:10px;padding:14px;text-align:center;
        border:1px solid rgba(255,255,255,.08)}
.metric .val{font-size:24px;font-weight:800;color:#F5A623}
.metric .lbl{font-size:10px;color:#8BA4C8;margin-top:3px}
.tier-50{background:#0d2a1a;border-left:4px solid #2ecc71;border-radius:8px;padding:12px;margin:4px 0}
.tier-40{background:#1a3a25;border-left:4px solid #27ae60;border-radius:8px;padding:12px;margin:4px 0}
.tier-30{background:#1a2e1a;border-left:4px solid #52be80;border-radius:8px;padding:12px;margin:4px 0}
.tier-20{background:#3a2f1a;border-left:4px solid #F5A623;border-radius:8px;padding:12px;margin:4px 0}
.tier-ov{background:#3a1a1a;border-left:4px solid #e74c3c;border-radius:8px;padding:12px;margin:4px 0}
.tier-label{color:#fff;font-size:13px;font-weight:700}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>📈 Stock Market Analysis Agent v2</h1>
<p>LangGraph · Yahoo Finance · Technical Analysis · DCF + Graham + PEG Valuation · Price Projections · Sector Picks · Real Tavily News · GPT-4o</p>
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
    st.markdown("### Pipeline (7 nodes)")
    for n,d in [
        ("1. PLAN",        "LLM resolves query to tickers"),
        ("2. ANALYSE ALL", "yfinance + TA + fundamentals + GPT-4o signal"),
        ("3. VALUATE",     "DCF, Graham, PEG, EV/EBITDA → fair value + projections"),
        ("4. NEWS",        "Tavily real news for top candidates"),
        ("5. RANK",        "LLM cross-stock ranking + sector picks"),
        ("6. REPORT",      "Growth tiers, projection table, sector leaderboard"),
        ("7. SAVE",        "Timestamped markdown file"),
    ]:
        st.markdown(f'<div class="node"><b>{n}</b><br>{d}</div>',unsafe_allow_html=True)
    st.markdown("---")
    st.caption("DISCLAIMER: Research only. Not financial advice.")

# Input
st.markdown("### What do you want to analyse?")
c1,c2 = st.columns([3,1])
with c1:
    query = st.text_input("query",label_visibility="collapsed",
                           placeholder='e.g. "INFY TCS WIPRO" or "top Indian IT stocks"')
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
    for n in ["plan_watchlist","analyse_all (sequential)","valuate_all",
               "fetch_news","rank_stocks","generate_report","save_report"]:
        node_slots[n] = st.empty()
        node_slots[n].markdown(f'<div class="node">⏳ {n}</div>',unsafe_allow_html=True)

    prog = st.progress(0)
    init: StockState = {
        "user_input":query,"tickers":[],"stock_analyses":[],
        "valuations":[],"news_map":{},"ranked_stocks":[],
        "sector_picks":{},"growth_tiers":{},
        "report_md":None,"report_path":None,
        "run_ts":datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "errors":[]
    }
    t0 = time.time()
    with st.spinner("Running... (3-5 minutes for a full 10-stock analysis)"):
        try:
            final = build_graph().invoke(init)
        except Exception as e:
            st.error(f"Agent error: {e}"); st.stop()
    elapsed = round(time.time()-t0,1)
    prog.progress(100)
    for sl in node_slots.values():
        sl.markdown('<div class="node done">✓ done</div>',unsafe_allow_html=True)
    st.success(f"Analysis complete in {elapsed}s")

    ranked      = final.get("ranked_stocks",[])
    analyses    = {a["ticker"]:a for a in final.get("stock_analyses",[])}
    valuations  = {v["ticker"]:v for v in final.get("valuations",[])}
    growth_tiers= final.get("growth_tiers",{})
    sector_picks= final.get("sector_picks",{})

    # Metrics row
    buys = [r for r in ranked if r.get("final_signal") in ("STRONG BUY","BUY")]
    high_upside = sum(1 for v in valuations.values()
                       if (v.get("upside_pct") or 0) >= 30)
    c1,c2,c3,c4,c5 = st.columns(5)
    c1.markdown(f'<div class="metric"><div class="val">{elapsed}s</div><div class="lbl">TIME</div></div>',unsafe_allow_html=True)
    c2.markdown(f'<div class="metric"><div class="val">{len(ranked)}</div><div class="lbl">ANALYSED</div></div>',unsafe_allow_html=True)
    c3.markdown(f'<div class="metric"><div class="val">{len(buys)}</div><div class="lbl">BUY SIGNALS</div></div>',unsafe_allow_html=True)
    c4.markdown(f'<div class="metric"><div class="val">{high_upside}</div><div class="lbl">30%+ UPSIDE</div></div>',unsafe_allow_html=True)
    c5.markdown(f'<div class="metric"><div class="val">{len(sector_picks)}</div><div class="lbl">SECTORS</div></div>',unsafe_allow_html=True)

    # Tabs
    tabs = st.tabs(["🚀 Growth Tiers","📊 Price Projections","🏆 Rankings",
                     "🗺️ Sector Picks","📄 Full Report","⚠️ Warnings"])

    # ── TAB 1: GROWTH TIERS ──────────────────────────────────────────
    with tabs[0]:
        st.markdown("### Stocks by Upside Potential")
        st.caption("Fair value = weighted average of: analyst target, Graham Number, PEG-based target, DCF-lite, EV/EBITDA peer multiple")
        tier_config = [
            ("50%+ UPSIDE","tier-50","🚀"),
            ("40%+ UPSIDE","tier-40","🟢"),
            ("30%+ UPSIDE","tier-30","🟩"),
            ("20%+ UPSIDE","tier-20","🟡"),
            ("10%+ UPSIDE","tier-20","🔵"),
            ("OVERVALUED","tier-ov","🔴"),
        ]
        for tier, css, icon in tier_config:
            tickers_in = growth_tiers.get(tier,[])
            if not tickers_in: continue
            st.markdown(f'<div class="{css}"><span class="tier-label">{icon} {tier} — {len(tickers_in)} stock(s)</span></div>',
                          unsafe_allow_html=True)
            import pandas as pd
            rows = []
            for t in tickers_in:
                a = analyses.get(t,{})
                v = valuations.get(t,{})
                r = next((x for x in ranked if x["ticker"]==t),{})
                rows.append({
                    "Ticker": t,
                    "Company": a.get("tech",{}).get("name","") or a.get("name",""),
                    "Sector": a.get("sector","?"),
                    "Current": a.get("tech",{}).get("price","?"),
                    "Fair Value": v.get("fair_value_avg","?"),
                    "Upside %": f"{v.get('upside_pct','?')}%",
                    "Signal": r.get("final_signal","?"),
                    "12M Target": v.get("projections",{}).get("12m",{}).get("price","?"),
                })
            st.dataframe(pd.DataFrame(rows),use_container_width=True)

    # ── TAB 2: PRICE PROJECTIONS ─────────────────────────────────────
    with tabs[1]:
        st.markdown("### Price Projections — 1M / 3M / 6M / 12M")
        st.caption("Based on analyst targets, historical trajectory, and volatility-adjusted confidence intervals")
        rows = []
        for r in ranked:
            a = r.get("analysis",{})
            v = r.get("valuation",{})
            p = v.get("projections",{})
            cur = a.get("tech",{}).get("price","?")
            rows.append({
                "Ticker": r["ticker"],
                "Company": a.get("name",""),
                "Current": cur,
                "1M →": p.get("1m",{}).get("price","?"),
                "3M →": p.get("3m",{}).get("price","?"),
                "6M →": p.get("6m",{}).get("price","?"),
                "12M →": p.get("12m",{}).get("price","?"),
                "12M Upside": f"{p.get('12m',{}).get('upside_pct','?')}%",
                "Bull (12M)": p.get("12m",{}).get("bull_case","?"),
                "Bear (12M)": p.get("12m",{}).get("bear_case","?"),
                "Tier": v.get("growth_tier","?"),
            })
        import pandas as pd
        st.dataframe(pd.DataFrame(rows),use_container_width=True)

        # Bar chart of 12M upside
        upside_data = {r["ticker"]: r.get("valuation",{}).get("upside_pct",0) or 0
                        for r in ranked}
        if upside_data:
            st.markdown("**12-Month Projected Upside %**")
            st.bar_chart(upside_data)

    # ── TAB 3: RANKINGS ──────────────────────────────────────────────
    with tabs[2]:
        st.markdown("### Conviction Rankings")
        for r in ranked:
            a = r.get("analysis",{})
            v = r.get("valuation",{})
            tech = a.get("tech",{})
            fund = a.get("fund",{})
            sig  = r.get("final_signal","HOLD")
            icon = {"STRONG BUY":"🚀","BUY":"🟢","HOLD":"🟡","SELL":"🔴","AVOID":"⛔"}.get(sig,"⚪")

            with st.expander(
                f"{icon} #{r['rank']:2} {r['ticker']} — {a.get('name','')} | "
                f"{sig} | conviction {r['conviction']:.0%} | "
                f"upside {v.get('upside_pct','?')}% | {v.get('growth_tier','?')}"
            ):
                rc1,rc2,rc3,rc4 = st.columns(4)
                rc1.metric("Signal",sig)
                rc2.metric("Conviction",f"{r['conviction']:.0%}")
                rc3.metric("Upside",f"{v.get('upside_pct','?')}%")
                rc4.metric("Allocation",f"{r.get('allocation_pct','?')}%")

                st.markdown(f"**Rationale:** {r.get('rationale','')}")
                st.markdown(f"**Stop-Loss:** {r.get('stop_loss','')}")
                st.markdown(f"**Key Catalyst:** {r.get('catalyst','')}")

                pc1,pc2,pc3 = st.columns(3)
                with pc1:
                    st.markdown("**Price Performance**")
                    st.write({
                        "Price":tech.get("price"),
                        "1M %":tech.get("chg_1m"),
                        "3M %":tech.get("chg_3m"),
                        "1Y %":tech.get("chg_1y"),
                        "Vol% ann":tech.get("volatility_annual"),
                    })
                with pc2:
                    st.markdown("**Valuation Methods**")
                    methods = v.get("methods",{})
                    st.write({k.replace("_"," ").title():val
                               for k,val in methods.items()})
                    st.write({"**Fair Value Avg**": v.get("fair_value_avg","?"),
                               "**Upside**": f"{v.get('upside_pct','?')}%"})
                with pc3:
                    st.markdown("**Key Fundamentals**")
                    st.write({
                        "P/E Fwd":fund.get("pe_fwd"),
                        "ROE":fund.get("roe"),
                        "Rev Growth":fund.get("rev_growth"),
                        "Debt/Equity":fund.get("debt_eq"),
                        "Beta":fund.get("beta"),
                    })

                # Projections
                proj = v.get("projections",{})
                if proj:
                    import pandas as pd
                    st.markdown("**Price Projections**")
                    pdf = pd.DataFrame([{
                        "Horizon": h,
                        "Base": proj.get(k,{}).get("price","?"),
                        "Upside %": f"{proj.get(k,{}).get('upside_pct','?')}%",
                        "Bull": proj.get(k,{}).get("bull_case","?"),
                        "Bear": proj.get(k,{}).get("bear_case","?"),
                    } for h,k in [("1 Month","1m"),("3 Months","3m"),
                                    ("6 Months","6m"),("12 Months","12m")]])
                    st.dataframe(pdf,use_container_width=True)

                llm_r = a.get("llm",{})
                if llm_r.get("thesis"):
                    st.markdown(f"**Thesis:** {llm_r['thesis']}")
                if llm_r.get("growth_drivers"):
                    st.markdown(f"**Growth Drivers:** {llm_r['growth_drivers']}")

    # ── TAB 4: SECTOR PICKS ──────────────────────────────────────────
    with tabs[3]:
        st.markdown("### Sector-Wise Top Picks")
        st.caption("Best-ranked stock per sector from the analysed universe")
        import pandas as pd
        sector_rows = []
        for sector, r in sorted(sector_picks.items()):
            a = r.get("analysis",{})
            v = r.get("valuation",{})
            sector_rows.append({
                "Sector": sector,
                "Top Pick": r["ticker"],
                "Company": a.get("name",""),
                "Signal": r.get("final_signal","?"),
                "Conviction": f"{r.get('conviction',0):.0%}",
                "Fair Value": v.get("fair_value_avg","?"),
                "Upside %": f"{v.get('upside_pct','?')}%",
                "Growth Tier": v.get("growth_tier","?"),
                "Rationale": r.get("rationale","")[:100],
            })
        st.dataframe(pd.DataFrame(sector_rows),use_container_width=True)

    # ── TAB 5: FULL REPORT ───────────────────────────────────────────
    with tabs[4]:
        st.markdown(final.get("report_md","No report generated."))
        if final.get("report_path"):
            st.download_button(
                "⬇ Download Full Report (.md)",
                data=final["report_md"],
                file_name=Path(final["report_path"]).name,
                mime="text/markdown",
            )

    # ── TAB 6: WARNINGS ──────────────────────────────────────────────
    with tabs[5]:
        errors = final.get("errors",[])
        if errors:
            for e in errors: st.warning(e)
        else:
            st.success("No data warnings.")
