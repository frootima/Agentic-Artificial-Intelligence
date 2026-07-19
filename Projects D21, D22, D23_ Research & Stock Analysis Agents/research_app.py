"""
research_app.py — TechCorp Research Agent: Streamlit UI
========================================================
Interactive interface for the research agent.
Run: streamlit run research_app.py

Same requirements as research_agent.py — real API keys required.
"""
import os, sys, time
from pathlib import Path

try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env")
            break
except ImportError:
    pass

import streamlit as st

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

st.set_page_config(page_title="TechCorp Research Agent", page_icon="🔬", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@300;400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E 0%,#0d1f3c 100%);
      padding:24px 32px;border-radius:12px;border-left:5px solid #00C9A7;margin-bottom:24px}
.hero h1{color:#fff;font-size:26px;font-weight:800;margin:0}
.hero p{color:#8BA4C8;font-size:13px;margin:6px 0 0}
.node-box{background:#060d1a;border-radius:8px;padding:10px 16px;
          font-family:monospace;font-size:12px;color:#7ec8e3;
          margin:4px 0;border-left:4px solid #00C9A7;line-height:1.6}
.node-box.done{border-left-color:#27ae60;color:#a8e6c4}
.source-card{background:#0d1b2e;border-radius:8px;padding:12px 16px;
             margin:6px 0;border-left:3px solid #9B59B6}
.source-card h4{color:#c89fe0;font-size:13px;margin:0 0 4px}
.source-card p{color:#CBD5E0;font-size:12px;margin:0}
.metric-box{background:#080F1E;border-radius:10px;padding:14px;
            text-align:center;border:1px solid rgba(255,255,255,.08)}
.metric-box .val{font-size:26px;font-weight:800;color:#F5A623}
.metric-box .lbl{font-size:10px;color:#8BA4C8;margin-top:3px}
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="hero">
<h1>🔬 TechCorp Research Agent</h1>
<p>LangGraph · Parallel Web Search (Tavily) · Self-RAG Grading · GPT-4o-mini Synthesis · Real API calls</p>
</div>
""", unsafe_allow_html=True)

if not OPENAI_API_KEY or not TAVILY_API_KEY:
    missing = [k for k, v in {"OPENAI_API_KEY": OPENAI_API_KEY,
                                "TAVILY_API_KEY": TAVILY_API_KEY}.items() if not v]
    st.error(
        f"**Setup required** — missing: {', '.join(missing)}\n\n"
        "Add to your `.env` file:\n```\nOPENAI_API_KEY=sk-...\n"
        "TAVILY_API_KEY=tvly-...\n```\nFree Tavily key: https://tavily.com"
    )
    st.stop()

try:
    from research_agent import build_graph, ResearchState
except ImportError as e:
    st.error(
        f"**Package missing:** {e}\n\n"
        "```\npip install langgraph langchain-openai langchain-tavily "
        "langchain-core python-dotenv\n```"
    )
    st.stop()

# ── Sidebar ──────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### How the agent works")
    for name, desc in [
        ("1. PLAN", "LLM breaks topic into 3-4 targeted queries"),
        ("2. SEARCH ALL", "Tavily searches all queries sequentially"),
        ("3. GRADE", "LLM grades every result for relevance"),
        ("4. SYNTHESISE", "LLM writes the structured report"),
        ("5. SAVE", "Report saved as a markdown file"),
    ]:
        st.markdown(f'<div class="node-box"><b>{name}</b><br>{desc}</div>',
                      unsafe_allow_html=True)
    st.markdown("---")
    st.caption("Graph: plan_research → search_all → "
               "evaluate_sources → synthesise_report → format_and_save → END")

# ── Input ────────────────────────────────────────────────────────────────
st.markdown("### Enter a Research Topic")
col1, col2 = st.columns([3, 1])
with col1:
    topic = st.text_input("topic", label_visibility="collapsed",
                            placeholder="e.g. Impact of generative AI on Indian IT workforce")
with col2:
    run_btn = st.button("Run Agent", type="primary", use_container_width=True)

st.markdown("**Sample topics:**")
sc = st.columns(4)
samples = ["AI impact on HR in India 2024", "LangGraph vs AutoGen comparison",
            "India SaaS market growth 2024", "Agentic AI enterprise adoption"]
for i, s in enumerate(samples):
    if sc[i].button(s, key=f"s{i}", use_container_width=True):
        topic = s

# ── Run ──────────────────────────────────────────────────────────────────
if (run_btn or topic in samples) and topic:
    st.markdown("---")
    st.markdown("### Agent Trace")

    node_slots = {}
    for n in ["plan_research", "search_all",
               "evaluate_sources", "synthesise_report", "format_and_save"]:
        node_slots[n] = st.empty()
        node_slots[n].markdown(f'<div class="node-box">⏳ {n}</div>',
                                 unsafe_allow_html=True)

    progress = st.progress(0)

    graph = build_graph()
    initial: ResearchState = {
        "topic": topic, "sub_queries": [], "raw_results": [],
        "graded_sources": [], "report_markdown": None,
        "report_path": None, "elapsed_s": None,
    }

    t0 = time.time()
    with st.spinner("Running... (30–90 seconds depending on topic)"):
        try:
            final = graph.invoke(initial)
        except Exception as e:
            st.error(f"Agent error: {e}")
            st.stop()

    elapsed = round(time.time() - t0, 1)
    progress.progress(100)

    for slot in node_slots.values():
        slot.markdown('<div class="node-box done">✓ done</div>', unsafe_allow_html=True)

    st.success(f"Done in {elapsed}s")

    tab_report, tab_sources, tab_meta = st.tabs(["📄 Report", "🔗 Sources", "📊 Run Info"])

    with tab_report:
        st.markdown(final["report_markdown"])
        if final.get("report_path"):
            st.download_button(
                "⬇ Download as Markdown",
                data=final["report_markdown"],
                file_name=Path(final["report_path"]).name,
                mime="text/markdown",
            )

    with tab_sources:
        sources = final.get("graded_sources", [])
        st.markdown(f"**{len(sources)} sources graded KEEP and used in the report**")
        for i, s in enumerate(sources, 1):
            score = s.get("relevance_score", 0)
            st.markdown(
                f'<div class="source-card">'
                f'<h4>[{i}] {s["title"]}</h4>'
                f'<p>Score: <b>{score:.2f}</b> &nbsp;|&nbsp; '
                f'<a href="{s["url"]}" target="_blank">{s["url"]}</a></p>'
                f'<p style="margin-top:4px;color:#8BA4C8">{s.get("grade_reason","")}</p>'
                f'</div>', unsafe_allow_html=True)

    with tab_meta:
        c1, c2, c3, c4 = st.columns(4)
        c1.markdown(f'<div class="metric-box"><div class="val">{elapsed}s</div>'
                      f'<div class="lbl">TOTAL TIME</div></div>', unsafe_allow_html=True)
        c2.markdown(f'<div class="metric-box"><div class="val">{len(final.get("raw_results",[]))}</div>'
                      f'<div class="lbl">RAW RESULTS</div></div>', unsafe_allow_html=True)
        c3.markdown(f'<div class="metric-box"><div class="val">{len(final.get("graded_sources",[]))}</div>'
                      f'<div class="lbl">KEPT SOURCES</div></div>', unsafe_allow_html=True)
        c4.markdown(f'<div class="metric-box"><div class="val">{len(final.get("sub_queries",[]))}</div>'
                      f'<div class="lbl">SEARCH QUERIES</div></div>', unsafe_allow_html=True)

        st.markdown("**Sub-queries the planner generated:**")
        for i, q in enumerate(final.get("sub_queries", []), 1):
            st.markdown(f'<div class="node-box">{i}. {q}</div>', unsafe_allow_html=True)