"""
crop_agent_app.py — D25 Streamlit UI
Alternative to n8n for classroom use. Calls the LangGraph FastAPI server.
Run: streamlit run crop_agent_app.py
Requires: python crop_agent_server.py --serve  (in another terminal)
"""
import os, json, requests
from pathlib import Path
import streamlit as st
import pandas as pd

DATA_DIR = Path(__file__).parent / "data"

st.set_page_config(page_title="Food Security Alert", page_icon="🌾", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E,#1a3a1a);color:#fff;padding:24px 32px;
      border-radius:12px;border-left:6px solid #00C9A7;margin-bottom:20px}
.hero h1{font-size:24px;font-weight:800;margin:0}
.hero p{font-size:12px;color:#9bc;margin:6px 0 0}
.critical{background:#3a1a1a;border-left:5px solid #e74c3c;border-radius:8px;
           padding:16px;margin:8px 0;color:#ff9999}
.high{background:#3a2a1a;border-left:5px solid #F5A623;border-radius:8px;
       padding:16px;margin:8px 0;color:#ffd591}
.moderate{background:#1a2a3a;border-left:5px solid #3498db;border-radius:8px;
           padding:16px;margin:8px 0;color:#9bc}
.low{background:#1a3a1a;border-left:5px solid #00C9A7;border-radius:8px;
      padding:16px;margin:8px 0;color:#7ee3c8}
.metric{background:#080F1E;border-radius:10px;padding:12px;text-align:center}
.metric .val{font-size:22px;font-weight:800;color:#00C9A7}
.metric .lbl{font-size:10px;color:#8BA4C8;margin-top:3px}
.node{background:#0d1f0d;border-radius:8px;padding:8px 14px;font-family:monospace;
      font-size:11.5px;color:#7ee3c8;margin:2px 0;border-left:4px solid #00C9A7}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🌾 Crop Failure & Food Security Alert System</h1>
<p>Module 4 · D25 · LangGraph StateGraph + FastAPI + n8n · OpenMeteo live · NDVI + Mandi bundled</p>
</div>
""", unsafe_allow_html=True)

API_BASE = "http://localhost:8000"

with st.sidebar:
    st.markdown("### LangGraph State Machine")
    for node in ["fetch_signals","assess_ndvi","assess_climate","synthesise_alert"]:
        st.markdown(f'<div class="node">📍 {node}</div>', unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### n8n Integration")
    st.code("npx n8n\n# then import n8n_workflow.json", language="bash")
    st.markdown("---")
    st.markdown("### API Server")
    st.code("python crop_agent_server.py --serve", language="bash")
    st.caption("POST http://localhost:8000/assess")

# Check server health
try:
    health = requests.get(f"{API_BASE}/health", timeout=3).json()
    st.success(f"✅ LangGraph API server: running | {health.get('districts_available',0)} districts available")
    districts = requests.get(f"{API_BASE}/districts", timeout=3).json()["districts"]
except Exception:
    st.error("❌ LangGraph API server not running.\n\nStart it first: `python crop_agent_server.py --serve`")
    st.stop()

tab1, tab2, tab3 = st.tabs(["🛡️ Assess District", "📊 NDVI Data", "🏗️ How LangGraph Works"])

with tab1:
    st.markdown("### Assess a District")
    col1, col2 = st.columns([2,1])
    with col1:
        district = st.selectbox("District", districts,
                                 index=districts.index("Marathwada") if "Marathwada" in districts else 0)
    with col2:
        import datetime
        assess_date = st.date_input("Assessment date", datetime.date.today())

    st.info("⏱️ LangGraph runs 4 nodes in sequence: fetch → assess NDVI → assess climate → synthesise alert. ~15-30s.")

    if st.button("🌾 Run Food Security Assessment", type="primary"):
        with st.spinner("LangGraph state machine running — fetch_signals → assess_ndvi → assess_climate → synthesise_alert..."):
            try:
                resp = requests.post(f"{API_BASE}/assess",
                                      json={"district": district,
                                            "assessment_date": str(assess_date)},
                                      timeout=60)
                if resp.status_code == 200:
                    data = resp.json()
                    risk = data["risk_level"]
                    css_class = {"CRITICAL":"critical","HIGH":"high",
                                  "MODERATE":"moderate","LOW":"low"}.get(risk,"moderate")

                    c1,c2,c3,c4 = st.columns(4)
                    c1.markdown(f'<div class="metric"><div class="val">{risk}</div><div class="lbl">RISK LEVEL</div></div>',unsafe_allow_html=True)
                    c2.markdown(f'<div class="metric"><div class="val">{data["ndvi_status"]}</div><div class="lbl">NDVI STATUS</div></div>',unsafe_allow_html=True)
                    c3.markdown(f'<div class="metric"><div class="val">{data["rainfall_deficit_pct"]:.0f}%</div><div class="lbl">RAIN DEFICIT</div></div>',unsafe_allow_html=True)
                    c4.markdown(f'<div class="metric"><div class="val">{data["price_change_pct"]:+.0f}%</div><div class="lbl">MANDI PRICE Δ</div></div>',unsafe_allow_html=True)

                    st.markdown(f"<br>", unsafe_allow_html=True)
                    st.markdown(f'<div class="{css_class}"><pre>{data["alert"]}</pre></div>', unsafe_allow_html=True)
                    st.caption(f"Session: {data['session_id']} | Elapsed: {data['elapsed_s']}s | Crop: {data['primary_crop']}")
                else:
                    st.error(f"API error {resp.status_code}: {resp.text}")
            except Exception as e:
                st.error(f"Request failed: {e}")

with tab2:
    st.markdown("### NDVI Dataset (MODIS MOD13Q1 synthetic — real value range)")
    if (DATA_DIR/"ndvi_india_2024.csv").exists():
        df = pd.read_csv(DATA_DIR/"ndvi_india_2024.csv")
        c1,c2,c3,c4 = st.columns(4)
        c1.markdown(f'<div class="metric"><div class="val">{len(df)}</div><div class="lbl">RECORDS</div></div>',unsafe_allow_html=True)
        c2.markdown(f'<div class="metric"><div class="val">{df.district.nunique()}</div><div class="lbl">DISTRICTS</div></div>',unsafe_allow_html=True)
        c3.markdown(f'<div class="metric"><div class="val">{(df.ndvi_status=="CRITICAL").sum()}</div><div class="lbl">CRITICAL</div></div>',unsafe_allow_html=True)
        c4.markdown(f'<div class="metric"><div class="val">{(df.ndvi_status=="STRESS").sum()}</div><div class="lbl">STRESS</div></div>',unsafe_allow_html=True)
        district_filter = st.selectbox("Filter by district", ["All"] + sorted(df.district.unique()), key="ndvi_filter")
        view = df if district_filter=="All" else df[df.district==district_filter]
        st.dataframe(view, use_container_width=True)

with tab3:
    st.markdown("### How LangGraph Works (vs D21-D24)")
    st.markdown("""
**LangGraph's core idea:** the agent IS a state machine. You define nodes (Python functions),
edges (how state flows between them), and a typed `StateGraph`. The state is a TypedDict —
every field is explicit, typed, and inspectable after every node.

**D25 state machine:**
```
START
  └─► fetch_signals    — pulls NDVI (bundled) + weather (OpenMeteo live) + mandi prices
        └─► assess_ndvi    — scores NDVI: CRITICAL / HIGH / MODERATE / LOW
              └─► assess_climate  — scores rainfall deficit vs IMD normal
                    └─► synthesise_alert  — GPT-4o-mini combines all 3 → District Collector alert
                          └─► END
```

**Why FastAPI?** LangGraph runs inside Python. FastAPI exposes it over HTTP.
n8n then calls it like any other REST API — no Python in n8n, no agent code in n8n.
n8n's job is scheduling, routing (CRITICAL → alert), and visual orchestration.

**Why n8n?** It makes the orchestration layer *visual*. Students can see the workflow as
a diagram, drag in an email node, a Slack node, a database write — without touching Python.
This is the real enterprise pattern: AI agent (Python) + workflow automation (n8n).
""")
