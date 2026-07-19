"""
groundwater_app.py — D22 Groundwater Contamination Intelligence Streamlit UI
Run: streamlit run groundwater_app.py
"""
import os, sys, json, time
from pathlib import Path
from datetime import datetime

try:
    from dotenv import load_dotenv
    for f in [Path(__file__).parent, Path(__file__).parent.parent,
               Path(__file__).parent.parent.parent]:
        if (f/".env").exists(): load_dotenv(f/".env"); break
except ImportError:
    pass

import streamlit as st
import pandas as pd

OPENAI = os.environ.get("OPENAI_API_KEY","")
DATA_DIR = Path(__file__).parent / "data"
CSV_PATH = DATA_DIR / "cgwb_groundwater_2024.csv"
TRACE_PATH = DATA_DIR / "conversation_trace.json"

st.set_page_config(page_title="Groundwater Intelligence",page_icon="💧",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E,#0d2840);color:#fff;padding:24px 32px;
      border-radius:12px;border-left:6px solid #2196F3;margin-bottom:20px}
.hero h1{font-size:24px;font-weight:800;margin:0}
.hero p{font-size:12px;color:#8BA4C8;margin:6px 0 0}
.agent-node{background:#060d1a;border-radius:8px;padding:8px 14px;font-family:monospace;
            font-size:11.5px;color:#7ec8e3;margin:2px 0;border-left:4px solid #2196F3}
.metric{background:#080F1E;border-radius:10px;padding:12px;text-align:center}
.metric .val{font-size:22px;font-weight:800;color:#2196F3}
.metric .lbl{font-size:10px;color:#8BA4C8;margin-top:3px}
.danger{background:#3a1a1a;border-left:4px solid #e74c3c;border-radius:8px;padding:12px;margin:6px 0;color:#ff9999}
.safe{background:#1a3a25;border-left:4px solid #27ae60;border-radius:8px;padding:12px;margin:6px 0;color:#a8e6c4}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>💧 India Groundwater Contamination Intelligence</h1>
<p>Module 4 · D22 · AutoGen GroupChat · Live Code Execution · 15,368 CGWB Stations · 35 Districts</p>
</div>
""", unsafe_allow_html=True)

if not OPENAI:
    st.error("**Setup required** — missing OPENAI_API_KEY in .env")
    st.stop()

if not CSV_PATH.exists():
    st.error(f"Dataset not found: {CSV_PATH}. Re-download the D22 package.")
    st.stop()

df = pd.read_csv(CSV_PATH)
BIS_LIMITS = {"fluoride_mgl":1.5,"nitrate_mgl":45.0,"arsenic_mgl":0.01,
              "uranium_mgl":0.03,"iron_mgl":0.3,"tds_mgl":2000.0}

# Sidebar
with st.sidebar:
    st.markdown("### AutoGen Agents")
    for name, desc in [
        ("📥 DataIngestionAgent","Summarises district data"),
        ("🔬 AnomalyDetectionAgent","WRITES + RUNS Python code"),
        ("🗺️ SourceTracerAgent","Geogenic vs anthropogenic"),
        ("📈 PredictionAgent","WRITES + RUNS forecast code"),
        ("📋 PolicyBriefAgent","Collector action brief"),
        ("⚙️ CodeExecutor","Runs agent-written code"),
    ]:
        st.markdown(f'<div class="agent-node"><b>{name}</b><br>{desc}</div>',
                      unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### Module 4 · 4.2")
    st.markdown("**AutoGen** — GroupChat + live code execution")
    st.markdown("Key difference from CrewAI: agents write and RUN Python on the fly")
    st.caption("Data: CGWB 2024 structure")

tab1, tab2, tab3, tab4 = st.tabs(["🔬 Investigate","🗺️ District Explorer",
                                    "📊 Contamination Map","📁 Past Investigations"])

with tab1:
    st.markdown("### Run a Groundwater Investigation")
    DEMO = {
        "Nalgonda (Telangana) — Fluoride": ("Nalgonda","fluoride"),
        "Murshidabad (West Bengal) — Arsenic": ("Murshidabad","arsenic"),
        "Bathinda (Punjab) — Uranium": ("Bathinda","uranium"),
        "Guntur (Andhra Pradesh) — Nitrate": ("Guntur","nitrate"),
    }
    c1, c2 = st.columns([2,1])
    with c1:
        choice = st.selectbox("Demo district", ["Custom"] + list(DEMO.keys()))
    with c2:
        if choice == "Custom":
            district = st.selectbox("Pick district", sorted(df["district"].unique()))
            contaminant = "auto"
        else:
            district, contaminant = DEMO[choice]
            st.text_input("District", value=district, disabled=True)

    st.info("⏱️ A full AutoGen investigation runs the group chat with live code "
            "execution — takes 3-6 minutes. The agents write and run Python on the "
            "real CGWB dataset.")

    if st.button("🔬 Run AutoGen Investigation", type="primary"):
        st.markdown("---")
        agent_slots = {}
        for name in ["DataIngestionAgent","AnomalyDetectionAgent (writes code)",
                      "SourceTracerAgent","PredictionAgent (writes code)","PolicyBriefAgent"]:
            agent_slots[name] = st.empty()
            agent_slots[name].markdown(f'<div class="agent-node">⏳ {name}</div>',
                                        unsafe_allow_html=True)
        with st.spinner("Running AutoGen GroupChat with live code execution..."):
            try:
                from groundwater_agent import run_investigation
                result = run_investigation(district, contaminant)
            except Exception as e:
                st.error(f"Investigation error: {e}")
                result = None
        if result:
            for slot in agent_slots.values():
                slot.markdown('<div class="agent-node" style="border-left-color:#27ae60;color:#a8e6c4">✓ complete</div>',
                               unsafe_allow_html=True)
            c1,c2,c3 = st.columns(3)
            c1.markdown(f'<div class="metric"><div class="val">{result["elapsed_s"]}s</div><div class="lbl">ELAPSED</div></div>',unsafe_allow_html=True)
            c2.markdown(f'<div class="metric"><div class="val">{result["messages"]}</div><div class="lbl">MESSAGES</div></div>',unsafe_allow_html=True)
            c3.markdown(f'<div class="metric"><div class="val">5</div><div class="lbl">AGENTS</div></div>',unsafe_allow_html=True)
            st.markdown("### Policy Brief")
            st.markdown(f"```\n{result['policy_brief']}\n```")
            st.download_button("⬇ Download Brief", data=result["policy_brief"],
                                file_name=f"groundwater_brief_{district}_{datetime.now().strftime('%Y%m%d')}.txt")

with tab2:
    st.markdown("### District Contamination Explorer")
    district = st.selectbox("Select district", sorted(df["district"].unique()), key="explorer")
    sub = df[df["district"]==district]
    st.markdown(f"**{district}, {sub['state'].iloc[0]}** — {len(sub)} monitoring stations")

    cols = st.columns(3)
    params = [("fluoride_mgl","Fluoride",1.5),("arsenic_mgl","Arsenic",0.01),
              ("nitrate_mgl","Nitrate",45),("uranium_mgl","Uranium",0.03),
              ("iron_mgl","Iron",0.3),("tds_mgl","TDS",2000)]
    for i,(col,name,limit) in enumerate(params):
        mean_val = sub[col].mean()
        breaches = (sub[col]>limit).sum()
        pct = breaches/len(sub)*100
        with cols[i%3]:
            color = "#e74c3c" if pct>30 else "#F5A623" if pct>10 else "#27ae60"
            st.markdown(f'<div class="metric"><div class="val" style="color:{color}">{pct:.0f}%</div>'
                         f'<div class="lbl">{name} EXCEEDING<br>mean {mean_val:.3f} (limit {limit})</div></div>',
                         unsafe_allow_html=True)

    # Primary contaminant
    breach_pcts = {name:(sub[col]>limit).sum()/len(sub)*100 for col,name,limit in params}
    primary = max(breach_pcts.items(), key=lambda x:x[1])
    if primary[1]>30:
        st.markdown(f'<div class="danger">⚠️ PRIMARY CONCERN: {primary[0]} — '
                     f'{primary[1]:.0f}% of stations exceed safe limits</div>',unsafe_allow_html=True)
    else:
        st.markdown(f'<div class="safe">✓ No severe contamination — highest is {primary[0]} at {primary[1]:.0f}%</div>',
                     unsafe_allow_html=True)

with tab3:
    st.markdown("### Contamination Map — All Stations")
    contaminant = st.selectbox("Colour by contaminant",
                                 ["fluoride_mgl","arsenic_mgl","nitrate_mgl","uranium_mgl"])
    map_df = df[["latitude","longitude",contaminant]].copy()
    map_df.columns = ["lat","lon","value"]
    limit = BIS_LIMITS[contaminant]
    map_df["exceeds"] = map_df["value"] > limit
    st.map(map_df[map_df["exceeds"]][["lat","lon"]], color="#e74c3c", size=80)
    st.caption(f"Showing {map_df['exceeds'].sum():,} stations exceeding the BIS limit "
               f"for {contaminant.replace('_mgl','')} ({limit} mg/L)")

with tab4:
    st.markdown("### Past Investigations")
    if TRACE_PATH.exists():
        traces = json.loads(TRACE_PATH.read_text())
        for t in reversed(traces[-10:]):
            with st.expander(f"{t['district']} — {t.get('contaminant','auto')} "
                              f"({t['elapsed_s']}s, {t['total_messages']} messages)"):
                st.markdown(f"**Agents involved:** {', '.join(t.get('agents_involved',[]))}")
                st.markdown(f"```\n{t.get('policy_brief','')[:1500]}\n```")
    else:
        st.info("No investigations yet. Run one in Tab 1.")
