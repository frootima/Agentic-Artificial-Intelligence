"""
agriculture_app.py — D20 Precision Agriculture Advisory System: Streamlit UI
=============================================================================
Run: streamlit run agriculture_app.py
"""
import os, sys, asyncio, json, sqlite3, time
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
OWM     = os.environ.get("OPENWEATHER_API_KEY","")

st.set_page_config(
    page_title="Precision Agriculture Advisory System",
    page_icon="🌾", layout="wide"
)
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#0a1f0a 0%,#1a3a1a 100%);
      padding:24px 32px;border-radius:12px;border-left:5px solid #00C9A7;margin-bottom:24px}
.hero h1{color:#fff;font-size:26px;font-weight:800;margin:0}
.hero p{color:#8BA4C8;font-size:13px;margin:6px 0 0}
.node{background:#060d1a;border-radius:8px;padding:8px 14px;font-family:monospace;
      font-size:12px;color:#7ec8e3;margin:3px 0;border-left:4px solid #00C9A7}
.node.done{border-left-color:#27ae60;color:#a8e6c4}
.metric-box{background:#080F1E;border-radius:10px;padding:14px;text-align:center;
             border:1px solid rgba(255,255,255,.08)}
.metric-box .val{font-size:24px;font-weight:800;color:#00C9A7}
.metric-box .lbl{font-size:10px;color:#8BA4C8;margin-top:3px}
.tier-auto{background:#1a3a25;color:#2ecc71;font-weight:700;padding:4px 14px;
            border-radius:8px;display:inline-block}
.tier-agro{background:#3a2f1a;color:#F5A623;font-weight:700;padding:4px 14px;
            border-radius:8px;display:inline-block}
.tier-exp{background:#3a1a1a;color:#e74c3c;font-weight:700;padding:4px 14px;
           border-radius:8px;display:inline-block}
.crop-card{background:#0d2a1a;border-left:4px solid #00C9A7;border-radius:8px;
            padding:14px;margin:6px 0}
.scenario-opt{background:#0d2a1a;border-radius:8px;padding:10px;border-left:3px solid #2ecc71}
.scenario-base{background:#1a1a2a;border-radius:8px;padding:10px;border-left:3px solid #F5A623}
.scenario-pes{background:#2a1a1a;border-radius:8px;padding:10px;border-left:3px solid #e74c3c}
.memory-card{background:#1a1a2a;border-radius:8px;padding:12px;border-left:4px solid #9B59B6;margin:4px 0}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🌾 Precision Agriculture Advisory System</h1>
<p>D20 · 6 Specialist Agents + Orchestrator · RandomForest ML · Live Weather API · 
Episodic Memory · 3-Scenario ROI · LangGraph 3-Tier HITL · D16–D19 Patterns</p>
</div>
""", unsafe_allow_html=True)

if not OPENAI or not TAVILY:
    missing = [k for k,v in {"OPENAI_API_KEY":OPENAI,"TAVILY_API_KEY":TAVILY}.items() if not v]
    st.error(f"**Setup required** — missing: {', '.join(missing)}\n\n"
             "```\nOPENAI_API_KEY=sk-...\nTAVILY_API_KEY=tvly-...\n"
             "OPENWEATHER_API_KEY=...   (optional, free at openweathermap.org)\n```")
    st.stop()

try:
    from agriculture_agent import (
        CROP_DF, DB_PATH, run_advisory, predict_crops,
        MSP_2025_26, YIELD_ESTIMATES, CROPS_22,
        get_farmer_history, OWM_KEY
    )
except ImportError as e:
    st.error(f"**Package missing:** {e}\n\n"
             "```\npip install openai-agents langgraph langchain-openai langchain-tavily "
             "scikit-learn pandas numpy requests kaggle python-dotenv\n```")
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 6 Specialist Agents")
    agents = [
        ("🧪 SoilAnalysisAgent",  "Nutrient analysis + episodic memory recall"),
        ("🌤️ WeatherAgent",        f"Live OWM weather {'✓ LIVE' if OWM_KEY else '(synthetic)'}"),
        ("🤖 CropModelAgent",     "RandomForest 99%+ accuracy + 3 scenarios"),
        ("💰 MarketAgent",        "MSP 2025-26 + live commodity news"),
        ("⚠️  RiskAgent",          "D17 Reflection — challenges primary crop"),
        ("📋 AdvisoryAgent",      "Farmer-facing plain-language advisory"),
    ]
    for name, desc in agents:
        st.markdown(f'<div class="node"><b>{name}</b><br><span style="color:#8BA4C8">{desc}</span></div>',
                      unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### D16–D19 Patterns")
    st.markdown("""
    - **D16**: Agent anatomy, HITL basics
    - **D17**: Orchestrator planning + Risk reflection
    - **D18**: LangGraph 3-tier HITL + MemorySaver
    - **D19**: SDK Agents + Handoffs + Guardrails + Tracing
    - **D20 NEW**: Episodic memory · Live API · 3-scenario ML
    """)

    st.markdown("---")
    st.markdown("### Dataset")
    st.markdown(f"**{len(CROP_DF):,}** samples · **{CROP_DF['label'].nunique()}** crops")
    st.caption("Kaggle: atharvaingle/crop-recommendation-dataset")

# ── Main tabs ──────────────────────────────────────────────────────
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🌾 Get Advisory", "📊 Dataset Explorer", "🧠 Quick ML Scorer",
    "🕐 Farmer Memory", "📁 Advisory History", "📈 Observability"
])

# ════════════════════════════════════════════════════════════════
# TAB 1: GET ADVISORY
# ════════════════════════════════════════════════════════════════
with tab1:
    st.markdown("### Farm Details")
    c1, c2, c3 = st.columns(3)
    with c1:
        farmer_id = st.selectbox("Farmer ID", ["FARMER-001","FARMER-002","FARMER-003",
                                                  "FARMER-004","FARMER-005","FARMER-NEW"])
        district  = st.text_input("District", value="Warangal")
        land_acres= st.number_input("Land (acres)", min_value=0.5, max_value=100.0,
                                      value=3.0, step=0.5)
    with c2:
        st.markdown("**Soil Nutrients (kg/ha)**")
        N = st.slider("Nitrogen (N)", 0, 150, 90)
        P = st.slider("Phosphorus (P)", 0, 150, 42)
        K = st.slider("Potassium (K)", 0, 200, 43)
    with c3:
        st.markdown("**Soil & Climate**")
        ph          = st.slider("pH", 4.0, 9.0, 6.5, 0.1)
        temperature = st.slider("Temperature (°C)", 5.0, 45.0, 28.0, 0.5)
        humidity    = st.slider("Humidity (%)", 10.0, 100.0, 65.0, 1.0)
        rainfall    = st.slider("Annual Rainfall (mm)", 20.0, 300.0, 100.0, 5.0)

    auto_mode = st.checkbox("Auto-approve HITL (demo mode)", value=True)

    # Quick ML preview before full run
    st.markdown("---")
    st.markdown("**Quick ML Preview** (RandomForest prediction, no LLM call):")
    qc1, qc2, qc3 = st.columns(3)
    preds = predict_crops(N, P, K, temperature, humidity, ph, rainfall, top_n=3)
    tier_colors = ["🟢","🟡","🔵"]
    for i, (col, pred) in enumerate(zip([qc1,qc2,qc3], preds)):
        msp = MSP_2025_26.get(pred["crop"], 5000)
        base_yield = YIELD_ESTIMATES.get(pred["crop"], 8) * land_acres
        roi = round((base_yield * msp) - (9000 * land_acres), 0)
        col.markdown(f"""
<div class="crop-card">
<b>{tier_colors[i]} #{i+1} {pred['crop'].upper()}</b><br>
Confidence: {pred['confidence']:.0%}<br>
MSP: Rs.{msp:,}/qtl<br>
Est. profit: Rs.{roi:,}
</div>""", unsafe_allow_html=True)

    st.markdown("---")
    if st.button("🚀 Run Full Advisory (All 6 Agents)", type="primary",
                  use_container_width=True):
        st.markdown("### Agent Pipeline Running")

        node_slots = {}
        for n in ["OrchestratorAgent (Planning)","SoilAnalysisAgent + Episodic Memory",
                   "WeatherAgent (Live API)","CropModelAgent (ML + 3 Scenarios)",
                   "MarketAgent (MSP + News)","RiskAgent (D17 Reflection)",
                   "AdvisoryAgent (Handoff)","LangGraph HITL Gate"]:
            node_slots[n] = st.empty()
            node_slots[n].markdown(f'<div class="node">⏳ {n}</div>',
                                     unsafe_allow_html=True)

        prog = st.progress(0)
        soil = {"N":N,"P":P,"K":K,"ph":ph,"temperature":temperature,
                 "humidity":humidity,"rainfall":rainfall}

        with st.spinner("Running full 6-agent advisory pipeline (2-4 minutes)..."):
            try:
                result = asyncio.run(run_advisory(
                    farmer_id=farmer_id, district=district,
                    soil=soil, land_acres=land_acres, auto_approve=auto_mode
                ))
            except Exception as e:
                st.error(f"Advisory error: {e}"); st.stop()

        prog.progress(100)
        for sl in node_slots.values():
            sl.markdown('<div class="node done">✓ complete</div>',
                          unsafe_allow_html=True)
        st.success(f"Advisory complete in {result.get('elapsed_s',0)}s ✓")

        # Results
        conf  = result.get("confidence", 0.5)
        tier  = result.get("tier","AGRONOMIST_REVIEW")
        crop  = result.get("crop","rice")
        risk  = result.get("risk","MEDIUM")
        msp   = MSP_2025_26.get(crop, 5000)
        base_y= YIELD_ESTIMATES.get(crop, 8) * land_acres
        roi_b = round((base_y * msp) - (9000 * land_acres), 0)
        roi_o = round((base_y * 1.25 * msp * 1.1) - (9000 * land_acres), 0)
        roi_p = round((base_y * 0.75 * msp * 0.9) - (9000 * land_acres), 0)

        c1,c2,c3,c4,c5 = st.columns(5)
        c1.markdown(f'<div class="metric-box"><div class="val">{crop.upper()}</div>'
                     f'<div class="lbl">RECOMMENDED</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-box"><div class="val">{conf:.0%}</div>'
                     f'<div class="lbl">ML CONFIDENCE</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-box"><div class="val">{risk}</div>'
                     f'<div class="lbl">RISK LEVEL</div></div>', unsafe_allow_html=True)
        tier_css = "tier-auto" if tier=="AUTO_ADVISE" else "tier-agro" if tier=="AGRONOMIST_REVIEW" else "tier-exp"
        c4.markdown(f'<div class="metric-box"><div class="val">'
                     f'<span class="{tier_css}">{tier.replace("_"," ")}</span></div>'
                     f'<div class="lbl">HITL TIER</div></div>', unsafe_allow_html=True)
        c5.markdown(f'<div class="metric-box"><div class="val">Rs.{roi_b:,}</div>'
                     f'<div class="lbl">EST. BASE PROFIT</div></div>', unsafe_allow_html=True)

        st.markdown("**3-Scenario Projection:**")
        sc1, sc2, sc3 = st.columns(3)
        with sc1:
            st.markdown(f'<div class="scenario-opt">🟢 <b>Optimistic</b><br>'
                         f'Rs.{roi_o:,} profit<br><small>{base_y*1.25:.1f} quintals</small></div>',
                          unsafe_allow_html=True)
        with sc2:
            st.markdown(f'<div class="scenario-base">🟡 <b>Base Case</b><br>'
                         f'Rs.{roi_b:,} profit<br><small>{base_y:.1f} quintals</small></div>',
                          unsafe_allow_html=True)
        with sc3:
            st.markdown(f'<div class="scenario-pes">🔴 <b>Pessimistic</b><br>'
                         f'Rs.{roi_p:,} profit<br><small>{base_y*0.75:.1f} quintals</small></div>',
                          unsafe_allow_html=True)

        with st.expander("📄 Full Advisory Text", expanded=True):
            st.text(result.get("advisory","")[:6000])

# ════════════════════════════════════════════════════════════════
# TAB 2: DATASET EXPLORER
# ════════════════════════════════════════════════════════════════
with tab2:
    import pandas as pd
    st.markdown("### Crop Recommendation Dataset")
    c1,c2,c3,c4 = st.columns(4)
    c1.metric("Total Samples", f"{len(CROP_DF):,}")
    c2.metric("Unique Crops", CROP_DF["label"].nunique())
    c3.metric("Samples/Crop", f"{len(CROP_DF)//CROP_DF['label'].nunique()}")
    c4.metric("Features", "7 (N,P,K,temp,humidity,pH,rainfall)")

    crop_filter = st.selectbox("Filter by crop", ["All"] + sorted(CROPS_22))
    df_show = CROP_DF if crop_filter == "All" else CROP_DF[CROP_DF["label"]==crop_filter]
    st.dataframe(df_show.head(50), use_container_width=True)

    st.markdown("**Nutrient ranges by crop:**")
    agg = CROP_DF.groupby("label")[["N","P","K","temperature","humidity","ph","rainfall"]].mean().round(1)
    st.dataframe(agg, use_container_width=True)

    st.markdown("**MSP 2025-26 (Government of India — CACP)**")
    msp_df = pd.DataFrame([{"Crop":k,"MSP Rs/quintal":v} for k,v in MSP_2025_26.items()])
    st.dataframe(msp_df.sort_values("MSP Rs/quintal", ascending=False), use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 3: QUICK ML SCORER
# ════════════════════════════════════════════════════════════════
with tab3:
    st.markdown("### Quick ML Crop Scorer")
    st.caption("Tests the RandomForest model directly — no LLM call, instant result")

    qc1, qc2 = st.columns(2)
    with qc1:
        qN  = st.number_input("N (Nitrogen)",      0,150,90)
        qP  = st.number_input("P (Phosphorus)",    0,150,42)
        qK  = st.number_input("K (Potassium)",     0,200,43)
        qph = st.number_input("pH",                4.0,9.0,6.5,0.1)
    with qc2:
        qtmp= st.number_input("Temperature (°C)",  5,45,28)
        qhum= st.number_input("Humidity (%)",      10,100,65)
        qrn = st.number_input("Rainfall (mm)",     20,300,100)
        qac = st.number_input("Land acres",        0.5,50.0,3.0,0.5)

    if st.button("Run ML Prediction", type="primary"):
        preds = predict_crops(qN, qP, qK, qtmp, qhum, qph, qrn, top_n=5)
        st.markdown("**Top 5 Crop Recommendations:**")
        for i, p in enumerate(preds):
            crop = p["crop"]
            conf = p["confidence"]
            msp  = MSP_2025_26.get(crop, 5000)
            y    = YIELD_ESTIMATES.get(crop, 8) * qac
            roi  = round((y * msp) - (9000 * qac), 0)
            bar  = "█" * int(conf * 20) + "░" * (20 - int(conf * 20))
            st.markdown(f"""
**#{i+1} {crop.upper()}**  
`{bar}` {conf:.1%} confidence  
MSP: Rs.{msp:,}/quintal | Yield: {y:.1f} quintals | Est. profit: Rs.{roi:,}
""")

# ════════════════════════════════════════════════════════════════
# TAB 4: FARMER MEMORY (Episodic Memory)
# ════════════════════════════════════════════════════════════════
with tab4:
    import pandas as pd
    st.markdown("### Episodic Memory — Farmer Advisory History")
    st.caption("This is the D20 new concept: agents recall past sessions to improve advice")

    sel_farmer = st.selectbox("Select farmer", ["FARMER-001","FARMER-002","FARMER-003",
                                                   "FARMER-004","FARMER-005"])
    history = get_farmer_history(sel_farmer)
    if history:
        st.markdown(f"**{len(history)} past sessions found for {sel_farmer}:**")
        for h in history:
            st.markdown(f"""
<div class="memory-card">
📅 <b>{h.get('date','?')}</b> — Recommended: <b>{h.get('crop','?').upper()}</b><br>
Confidence: {h.get('confidence',0):.0%} | Est. ROI/acre: Rs.{h.get('roi_per_acre',0):,.0f}<br>
Actual crop grown: {h.get('actual_crop','Not recorded') or 'Not recorded'} | 
Actual yield: {h.get('actual_yield','Not recorded') or 'Not recorded'}
</div>""", unsafe_allow_html=True)
    else:
        st.info(f"No previous advisory sessions for {sel_farmer}. Run the advisory first.")

    # All farmers overview
    st.markdown("---")
    st.markdown("**All Farmers:**")
    conn = sqlite3.connect(DB_PATH)
    farmers = conn.execute("SELECT * FROM farmers").fetchall()
    conn.close()
    if farmers:
        fdf = pd.DataFrame(farmers, columns=["ID","Name","District","State","Acres","Created"])
        st.dataframe(fdf, use_container_width=True)

# ════════════════════════════════════════════════════════════════
# TAB 5: ADVISORY HISTORY
# ════════════════════════════════════════════════════════════════
with tab5:
    import pandas as pd
    st.markdown("### All Advisory Sessions")
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT session_id, farmer_id, district, recommended_crop, confidence, "
        "msp_per_quintal, roi_per_acre, session_date FROM advisory_sessions "
        "ORDER BY session_date DESC LIMIT 50"
    ).fetchall()
    conn.close()
    if rows:
        df = pd.DataFrame(rows, columns=["Session","Farmer","District","Crop",
                                           "Confidence","MSP","ROI/acre","Date"])
        df["Confidence"] = df["Confidence"].apply(lambda x: f"{x:.0%}" if x else "?")
        df["MSP"]        = df["MSP"].apply(lambda x: f"Rs.{x:,}" if x else "?")
        df["ROI/acre"]   = df["ROI/acre"].apply(lambda x: f"Rs.{x:,.0f}" if x else "?")
        st.dataframe(df, use_container_width=True)
    else:
        st.info("No advisory sessions yet. Run the advisory in Tab 1.")

# ════════════════════════════════════════════════════════════════
# TAB 6: OBSERVABILITY DASHBOARD
# ════════════════════════════════════════════════════════════════
with tab6:
    import json as _json
    import pandas as pd
    st.markdown("### Observability Dashboard")
    st.caption("AgentOps-style: per-agent cost, latency, HITL tier distribution, LangSmith link")

    obs_path = Path(__file__).parent / "data" / "observability.json"
    if not obs_path.exists():
        st.info("No observability data yet. Run an advisory in Tab 1 first.")
    else:
        try:
            sessions = _json.loads(obs_path.read_text())
        except Exception:
            sessions = []

        if not sessions:
            st.info("No sessions recorded yet.")
        else:
            # Summary metrics
            costs  = [s.get("total_cost_rs",0) for s in sessions]
            times  = [s.get("elapsed_total_s",0) for s in sessions]
            tiers  = [s.get("hitl_tier","?") for s in sessions]

            c1,c2,c3,c4 = st.columns(4)
            c1.metric("Total Sessions",   len(sessions))
            c2.metric("Avg Cost",         f"Rs.{sum(costs)/len(costs):.4f}" if costs else "—")
            c3.metric("Avg Elapsed",      f"{sum(times)/len(times):.1f}s" if times else "—")
            c4.metric("Total Cost",       f"Rs.{sum(costs):.4f}")

            st.markdown("### HITL Tier Distribution")
            tier_counts = {t: tiers.count(t) for t in set(tiers)}
            tier_df = pd.DataFrame({"Tier": list(tier_counts.keys()),
                                     "Count": list(tier_counts.values())})
            st.bar_chart(tier_df.set_index("Tier"))

            st.markdown("### Per-Session Detail")
            for s in reversed(sessions[-10:]):
                with st.expander(f"{s['session_id']} | {s.get('district','?')} | "
                                  f"crop={s.get('recommended_crop','?')} | "
                                  f"Rs.{s.get('total_cost_rs',0):.4f}"):
                    steps = s.get("agent_steps",[])
                    if steps:
                        sdf = pd.DataFrame(steps)
                        cols_show = [c for c in ["agent","elapsed_s","cost_rs",
                                                   "confidence","finding"] if c in sdf.columns]
                        st.dataframe(sdf[cols_show], use_container_width=True)

                        # Bar chart of per-agent latency
                        if "agent" in sdf.columns and "elapsed_s" in sdf.columns:
                            st.markdown("**Agent latency (seconds):**")
                            st.bar_chart(sdf.set_index("agent")["elapsed_s"])

    if LANGSMITH_ON:
        st.success("✅ LangSmith tracing active — "
                   "[View full traces →](https://smith.langchain.com)")
    else:
        st.info("ℹ️ Add LANGCHAIN_API_KEY to .env for LangSmith web UI traces")
