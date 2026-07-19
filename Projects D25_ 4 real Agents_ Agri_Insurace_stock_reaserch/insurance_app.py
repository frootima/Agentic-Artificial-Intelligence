"""
insurance_app.py — Insurance Claim Investigation System: Streamlit UI
=====================================================================
Run: streamlit run insurance_app.py
"""
import os, sys, time, asyncio, json, sqlite3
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

st.set_page_config(page_title="Insurance Claim Investigator",page_icon="🛡️",layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E 0%,#0d1f3c 100%);
      padding:24px 32px;border-radius:12px;border-left:5px solid #e74c3c;margin-bottom:24px}
.hero h1{color:#fff;font-size:26px;font-weight:800;margin:0}
.hero p{color:#8BA4C8;font-size:13px;margin:6px 0 0}
.node{background:#060d1a;border-radius:8px;padding:8px 14px;font-family:monospace;
      font-size:12px;color:#7ec8e3;margin:3px 0;border-left:4px solid #00C9A7}
.node.done{border-left-color:#27ae60;color:#a8e6c4}
.node.warn{border-left-color:#F5A623;color:#F5A623}
.metric{background:#080F1E;border-radius:10px;padding:14px;text-align:center;
        border:1px solid rgba(255,255,255,.08)}
.metric .val{font-size:24px;font-weight:800;color:#F5A623}
.metric .lbl{font-size:10px;color:#8BA4C8;margin-top:3px}
.fraud-high{background:#3a1a1a;border-left:4px solid #e74c3c;border-radius:8px;padding:12px;margin:6px 0}
.fraud-med{background:#3a2f1a;border-left:4px solid #F5A623;border-radius:8px;padding:12px;margin:6px 0}
.fraud-low{background:#1a3a25;border-left:4px solid #27ae60;border-radius:8px;padding:12px;margin:6px 0}
.tier-auto{background:#1a3a25;color:#2ecc71;font-weight:700;padding:4px 12px;border-radius:8px;display:inline-block}
.tier-adj{background:#3a2f1a;color:#F5A623;font-weight:700;padding:4px 12px;border-radius:8px;display:inline-block}
.tier-com{background:#3a1a1a;color:#e74c3c;font-weight:700;padding:4px 12px;border-radius:8px;display:inline-block}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🛡️ Insurance Claim Investigation System</h1>
<p>Module 3 Capstone · 7 Specialist Agents · IsolationForest + Rule Engine · 3-Tier HITL · D16–D19 Patterns · Kaggle Dataset</p>
</div>
""", unsafe_allow_html=True)

if not OPENAI or not TAVILY:
    missing = [k for k,v in {"OPENAI_API_KEY":OPENAI,"TAVILY_API_KEY":TAVILY}.items() if not v]
    st.error(f"**Setup required** — missing: {', '.join(missing)}\n\n"
             "```\nOPENAI_API_KEY=sk-...\nTAVILY_API_KEY=tvly-...\n```")
    st.stop()

try:
    from insurance_claim_agent import (
        CLAIMS_DF, DB_PATH, investigate_claim,
        score_claim_ml, rule_engine_score, FRAUD_MODEL
    )
except ImportError as e:
    st.error(f"**Package missing:** {e}\n\n"
             "```\npip install openai-agents langgraph langchain-openai langchain-tavily "
             "scikit-learn pandas numpy shap kaggle python-dotenv\n```")
    st.stop()

# Sidebar
with st.sidebar:
    st.markdown("### 7 Specialist Agents")
    agents = [
        ("🔍 DataIngestAgent","Fetch + validate claim from SQLite"),
        ("🤖 FraudScorerAgent","IsolationForest + 8 fraud rules + SHAP"),
        ("📋 PolicyMatcherAgent","Coverage check + exclusion detection"),
        ("🌐 MarketContextAgent","Live fraud news via Tavily"),
        ("⚖️ CriticAgent","Independent re-score (D17 Reflection)"),
        ("📦 EvidencePackagerAgent","Assembles full case file"),
        ("💰 SettlementAgent","Fair settlement computation"),
    ]
    for name, desc in agents:
        st.markdown(f'<div class="node"><b>{name}</b><br>{desc}</div>',unsafe_allow_html=True)
    st.markdown("---")
    st.markdown("### D16–D19 Patterns Used")
    st.markdown("""
    - **D16**: Agent anatomy, HITL gate
    - **D17**: ReAct + Reflection (CriticAgent) + Planning (Orchestrator)
    - **D18**: LangGraph 3-tier HITL + MemorySaver
    - **D19**: Agents SDK + Handoffs + Guardrails + Tracing
    """)
    st.caption("DISCLAIMER: Research/educational demo only.")

# Main content
tab1, tab2, tab3, tab4 = st.tabs(["🔬 Investigate","📊 Dataset","🧠 ML Scorer","📁 Evidence DB"])

with tab1:
    st.markdown("### Select a Claim to Investigate")
    col1, col2 = st.columns([2,1])
    with col1:
        claim_id = st.text_input("Claim ID", placeholder="e.g. CLM-5000")
    with col2:
        auto_mode = st.checkbox("Auto-approve (demo mode)", value=True)

    st.markdown("**Quick picks from dataset:**")
    sc = st.columns(3)
    conn = sqlite3.connect(DB_PATH)
    fraud_samples = [r[0] for r in conn.execute(
        "SELECT claim_id FROM claims WHERE fraud_reported='Y' LIMIT 3").fetchall()]
    clean_samples = [r[0] for r in conn.execute(
        "SELECT claim_id FROM claims WHERE fraud_reported='N' LIMIT 2").fetchall()]
    conn.close()

    for i, cid in enumerate(fraud_samples):
        if sc[i % 3].button(f"🔴 {cid} (fraud)", key=f"f{i}", use_container_width=True):
            claim_id = cid
    for i, cid in enumerate(clean_samples):
        if sc[i % 3].button(f"🟢 {cid} (clean)", key=f"c{i}", use_container_width=True):
            claim_id = cid

    if st.button("🔬 Run Full Investigation", type="primary") and claim_id:
        st.markdown("---")
        st.markdown("### Agent Pipeline Running")

        node_slots = {}
        for n in ["OrchestratorAgent (Planning)","DataIngestAgent","FraudScorerAgent",
                   "PolicyMatcherAgent","MarketContextAgent","CriticAgent (Reflection)",
                   "EvidencePackagerAgent","LangGraph HITL Gate"]:
            node_slots[n] = st.empty()
            node_slots[n].markdown(f'<div class="node">⏳ {n}</div>',unsafe_allow_html=True)

        output_area = st.empty()
        prog = st.progress(0)

        with st.spinner("Investigating... (1-3 minutes for full multi-agent pipeline)"):
            try:
                result = asyncio.run(investigate_claim(claim_id, auto_approve=auto_mode))
            except Exception as e:
                st.error(f"Investigation error: {e}"); st.stop()

        prog.progress(100)
        for slot in node_slots.values():
            slot.markdown('<div class="node done">✓ complete</div>',unsafe_allow_html=True)
        st.success(f"Investigation complete in {result.get('elapsed_s',0)}s")

        # Results
        fraud_score = result.get("fraud_score",0.5)
        tier        = result.get("hitl_tier","ADJUSTER")
        settlement  = result.get("settlement",0)

        c1,c2,c3,c4 = st.columns(4)
        c1.markdown(f'<div class="metric"><div class="val">{fraud_score:.0%}</div><div class="lbl">FRAUD SCORE</div></div>',unsafe_allow_html=True)
        tier_css = "tier-auto" if tier=="AUTO" else "tier-adj" if tier=="ADJUSTER" else "tier-com"
        c2.markdown(f'<div class="metric"><div class="val"><span class="{tier_css}">{tier}</span></div><div class="lbl">HITL TIER</div></div>',unsafe_allow_html=True)
        c3.markdown(f'<div class="metric"><div class="val">Rs.{settlement:,.0f}</div><div class="lbl">SETTLEMENT</div></div>',unsafe_allow_html=True)
        c4.markdown(f'<div class="metric"><div class="val">{"⚠️ YES" if result.get("agents_disagree") else "✓ NO"}</div><div class="lbl">AGENTS DISAGREE</div></div>',unsafe_allow_html=True)

        fraud_css = "fraud-high" if fraud_score>0.7 else "fraud-med" if fraud_score>0.4 else "fraud-low"
        st.markdown(f'<div class="{fraud_css}"><b>Final Status:</b> {result.get("final_status","unknown")}</div>',
                      unsafe_allow_html=True)

        with st.expander("Full Investigation Transcript", expanded=True):
            st.text(result.get("investigation","No output captured.")[:5000])

with tab2:
    st.markdown("### Dataset Overview")
    c1,c2,c3 = st.columns(3)
    fraud_rate = (CLAIMS_DF["fraud_reported"]=="Y").mean()
    c1.markdown(f'<div class="metric"><div class="val">{len(CLAIMS_DF):,}</div><div class="lbl">TOTAL CLAIMS</div></div>',unsafe_allow_html=True)
    c2.markdown(f'<div class="metric"><div class="val">{fraud_rate:.1%}</div><div class="lbl">FRAUD RATE</div></div>',unsafe_allow_html=True)
    c3.markdown(f'<div class="metric"><div class="val">{len(CLAIMS_DF.columns)}</div><div class="lbl">FEATURES</div></div>',unsafe_allow_html=True)
    st.dataframe(CLAIMS_DF.head(20), use_container_width=True)
    st.markdown("**Dataset source:** Kaggle Auto Insurance Claims (buntyshah/auto-insurance-claims-data) "
                "or synthetic equivalent (same 40-column schema)")

with tab3:
    st.markdown("### Live ML Fraud Scorer")
    st.caption("Tests the IsolationForest + Rule Engine on any claim")
    conn = sqlite3.connect(DB_PATH)
    sample_ids = [r[0] for r in conn.execute("SELECT claim_id FROM claims LIMIT 20").fetchall()]
    conn.close()
    test_id = st.selectbox("Select claim to score", sample_ids)
    if st.button("Run ML + Rule Engine"):
        conn = sqlite3.connect(DB_PATH)
        row  = conn.execute("SELECT * FROM claims WHERE claim_id=?", (test_id,)).fetchone()
        cols = [d[0] for d in conn.execute("PRAGMA table_info(claims)").fetchall()]
        conn.close()
        if row:
            claim = dict(zip(cols, row))
            ml_r   = score_claim_ml(claim)
            rule_r = rule_engine_score(claim)
            combined = ml_r["fraud_probability"]*0.6 + rule_r["rule_score"]*0.4
            st.metric("ML Fraud Probability", f"{ml_r['fraud_probability']:.1%}")
            st.metric("Rule Engine Score",     f"{rule_r['rule_score']:.1%}")
            st.metric("Combined Score",        f"{combined:.1%}")
            if rule_r["triggered_rules"]:
                st.markdown("**Triggered Rules:**")
                for rule in rule_r["triggered_rules"]:
                    st.markdown(f"- 🚩 {rule}")
            if ml_r["shap_top_factors"]:
                st.markdown("**SHAP Top Factors:**")
                for f in ml_r["shap_top_factors"]:
                    st.markdown(f"- {f}")

with tab4:
    st.markdown("### Evidence Database")
    conn = sqlite3.connect(DB_PATH)
    evidence = conn.execute("SELECT * FROM evidence_log ORDER BY timestamp DESC LIMIT 50").fetchall()
    investigations = conn.execute("SELECT * FROM investigations ORDER BY created_at DESC LIMIT 20").fetchall()
    conn.close()

    if evidence:
        import pandas as pd
        ev_df = pd.DataFrame(evidence, columns=["id","claim_id","agent","finding","score","timestamp"])
        st.dataframe(ev_df, use_container_width=True)
    else:
        st.info("No evidence logged yet. Run an investigation first.")

    st.markdown("### Closed Investigations")
    if investigations:
        import pandas as pd
        inv_df = pd.DataFrame(investigations,
                               columns=["id","claim_id","status","tier","decision","settlement","created","closed"])
        st.dataframe(inv_df, use_container_width=True)
