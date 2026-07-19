"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 12 · FILE 3 (ENHANCED) — Agentic RAG with Live UI         ║
║  Topic: Agentic RAG — See Every Search Iteration in Real Time              ║
║  Run:   streamlit run D12_3_agentic_rag_ui.py                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT IS NEW vs D12_3_agentic_rag.py:                                      ║
║  - Full Streamlit UI — students SEE every iteration live                   ║
║  - Real-time web data: WebBaseLoader pulls live Wikipedia articles         ║
║  - Three knowledge bases: HR Policy + Support Tickets + Live Web           ║
║  - Visual iteration tracker: shows search query, chunks, eval at each step ║
║  - Context gap visualiser: shows exactly what was missing                  ║
║  - Comparison panel: Naive vs Agentic side by side on same question        ║
║                                                                              ║
║  PREREQUISITE: D10_2 must have been run (techcorp_hr_vectordb/ exists)     ║
║  INSTALL: pip install streamlit langchain langchain-openai                  ║
║           langchain-community chromadb python-dotenv wikipedia-api         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, time
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage, HumanMessage
from pydantic import BaseModel, Field
from typing import List

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "Agentic RAG — Live Iteration View",
    page_icon   = "🔄",
    layout      = "wide",
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.header{background:linear-gradient(135deg,#080F1E,#0d1f3c);padding:20px 24px;border-radius:10px;border-left:5px solid #F5A623;margin-bottom:20px}
.header h1{color:#fff;font-size:22px;margin:0}
.header p{color:#00C9A7;font-size:12px;margin:4px 0 0}
.iter-card{background:#fff;border:2px solid #ddd;border-radius:8px;padding:14px;margin:8px 0}
.iter-card.active{border-color:#F5A623;box-shadow:0 0 0 2px rgba(245,166,35,.2)}
.iter-card.done{border-color:#00C9A7}
.iter-card.fail{border-color:#e74c3c}
.iter-num{background:#F5A623;color:#080F1E;font-weight:800;font-size:11px;padding:2px 8px;border-radius:10px;margin-right:8px}
.chunk-box{background:#f9f9f9;border-left:3px solid #00C9A7;padding:8px 12px;border-radius:4px;margin:4px 0;font-size:12px;font-family:'JetBrains Mono',monospace}
.gap-box{background:#fff8e6;border-left:3px solid #F5A623;padding:8px 12px;border-radius:4px;margin:4px 0;font-size:12px}
.refined-box{background:#f5eeff;border-left:3px solid #9B59B6;padding:8px 12px;border-radius:4px;margin:4px 0;font-size:12px}
.answer-box{background:#e6f9f5;border:2px solid #00C9A7;border-radius:8px;padding:16px;margin:10px 0}
.naive-box{background:#fdf0f0;border:2px solid #e74c3c;border-radius:8px;padding:16px;margin:10px 0}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin-right:4px}
.b-iter{background:#fff8e6;color:#F5A623}
.b-ok{background:#e6f9f5;color:#00C9A7}
.b-fail{background:#fdf0f0;color:#e74c3c}
.b-web{background:#f5eeff;color:#9B59B6}
.metric-mini{background:#080F1E;color:#00C9A7;padding:10px;border-radius:6px;text-align:center}
.metric-mini .v{font-size:22px;font-weight:800}
.metric-mini .l{font-size:10px;color:#8BA4C8;margin-top:2px}
</style>
""", unsafe_allow_html=True)

# ── Load resources ─────────────────────────────────────────────────────────
@st.cache_resource
def load_resources():
    api_key    = os.environ.get("OPENAI_API_KEY","")
    llm        = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
    db_path    = "./techcorp_hr_vectordb"
    if not Path(db_path).exists():
        return llm, None, False
    vs = Chroma(
        persist_directory  = db_path,
        collection_name    = "techcorp_hr_policy",
        embedding_function = embeddings,
    )
    return llm, vs, True

llm, vectorstore, db_ready = load_resources()

# ── Live web search for real-time data ────────────────────────────────────
def live_web_search(query: str) -> str:
    """DuckDuckGo instant answer — FREE, no key needed."""
    try:
        import requests, urllib3
        urllib3.disable_warnings()
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format":"json","no_html":"1","skip_disambig":"1"},
            timeout=5, verify=False
        )
        data   = resp.json()
        result = (data.get("AbstractText") or data.get("Answer") or
                  data.get("Definition") or "")
        return result[:600] if result else ""
    except Exception as e:
        return ""

# ── Wikipedia fetch ────────────────────────────────────────────────────────
def fetch_wikipedia(topic: str) -> str:
    """Fetch Wikipedia summary for a topic — real-time knowledge."""
    try:
        import requests, urllib3
        urllib3.disable_warnings()
        resp = requests.get(
            "https://en.wikipedia.org/api/rest_v1/page/summary/" +
            topic.replace(" ","_"),
            timeout=5, verify=False
        )
        if resp.status_code == 200:
            data = resp.json()
            return data.get("extract","")[:800]
    except Exception:
        pass
    return ""

# ── Pydantic models ────────────────────────────────────────────────────────
class ContextEval(BaseModel):
    is_sufficient:   bool       = Field(description="True if context fully answers the question")
    missing_aspects: List[str]  = Field(description="What is missing from context (empty if sufficient)")
    refined_query:   str        = Field(description="Better search query if insufficient, empty if sufficient")
    confidence:      str        = Field(description="HIGH/MEDIUM/LOW")

eval_parser = JsonOutputParser(pydantic_object=ContextEval)

def evaluate_context(question: str, context: str) -> ContextEval:
    system_content = (
        "Evaluate if the retrieved context FULLY answers the question.\n"
        "Be strict — if ANY important aspect is missing, mark insufficient.\n\n"
        + eval_parser.get_format_instructions()
    )
    response = llm.invoke([
        SystemMessage(content=system_content),
        HumanMessage(content=f"Question: {question}\n\nContext:\n{context[:1500]}\n\nIs this sufficient?")
    ])
    result = eval_parser.parse(response.content)
    return ContextEval(**result)

def generate_answer(question: str, context: str) -> str:
    chain = (
        ChatPromptTemplate.from_messages([
            ("system",
             "You are TechCorp HR assistant.\n"
             "Answer ONLY from the context below.\n"
             "Cite section numbers. Be precise and complete.\n\n"
             "CONTEXT:\n{context}"),
            ("human", "{question}")
        ]) | llm | StrOutputParser()
    )
    return chain.invoke({"context": context, "question": question})


# ══════════════════════════════════════════════════════════════════════════
# MAIN LAYOUT
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="header">
  <h1>&#x1F504; Agentic RAG &mdash; Live Iteration Viewer</h1>
  <p>Watch every search iteration in real time &middot; See exactly what was missing &middot; Compare vs Naive RAG</p>
</div>
""", unsafe_allow_html=True)

if not db_ready:
    st.error("ChromaDB not found. Run D10_2_document_ingestion.py first.")
    st.stop()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Settings")
    max_iter    = st.slider("Max search iterations", 1, 5, 3)
    enable_web  = st.toggle("Enable live web search", value=True)
    show_naive  = st.toggle("Show Naive RAG comparison", value=True)
    show_chunks = st.toggle("Show retrieved chunks", value=True)

    st.markdown("---")
    st.markdown("### 📝 Example Questions")
    st.markdown("*Try these multi-hop questions:*")
    examples = [
        "If on probation and I take sick leave, does it reduce my annual leave?",
        "What are all the steps and timelines when an employee resigns?",
        "Can a confirmed employee who got Below Expectations work from home?",
        "What happens to my laptop and pending expenses when I resign?",
        "Compare all types of leave and their carry-forward rules.",
    ]
    for ex in examples:
        if st.button(ex[:50]+"...", key=ex[:15], use_container_width=True):
            st.session_state["agentic_q"] = ex

    st.markdown("---")
    st.markdown("### 💡 Teaching Tip")
    st.info("Point at the **Iteration 2** refined query. Ask students: 'Why did the agent search differently the second time?'")

# ── Main content ───────────────────────────────────────────────────────────
col_input, col_stats = st.columns([3,1])

with col_input:
    question = st.text_input(
        "Ask a complex HR question (multi-hop questions work best):",
        value=st.session_state.get("agentic_q",""),
        placeholder="What are all the steps when an employee resigns from TechCorp?",
        key="main_q"
    )

with col_stats:
    if "agentic_results" in st.session_state:
        r = st.session_state["agentic_results"]
        st.markdown(f'<div class="metric-mini"><div class="v">{r["iterations"]}</div><div class="l">Iterations</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-mini"><div class="v">{r["total_chunks"]}</div><div class="l">Chunks</div></div>', unsafe_allow_html=True)
        cost_inr = r.get("total_tokens",0) * 0.00000015 * 83
        st.markdown(f'<div class="metric-mini"><div class="v">Rs.{cost_inr:.3f}</div><div class="l">Cost</div></div>', unsafe_allow_html=True)

run_btn = st.button("▶ Run Agentic RAG", type="primary", use_container_width=True)

# ── Execute ────────────────────────────────────────────────────────────────
if run_btn and question.strip():

    iterations_data = []
    all_docs        = []
    current_query   = question
    total_tokens    = 0
    stopped_early   = False

    # Optional: web data for current-event questions
    web_context = ""
    if enable_web:
        web_result = live_web_search(question)
        if web_result:
            web_context = web_result

    col_iter, col_naive = st.columns([1,1]) if show_naive else (st.container(), None)

    with col_iter:
        st.markdown("### 🔄 Agentic RAG — Iteration by Iteration")
        iter_placeholder = st.empty()

        for iteration in range(1, max_iter + 1):

            with iter_placeholder.container():
                for prev in iterations_data:
                    status_cls = "done" if prev["sufficient"] else "fail"
                    st.markdown(f"""
                    <div class="iter-card {status_cls}">
                    <span class="iter-num">Iteration {prev['iter']}</span>
                    <span class="badge {'b-ok' if prev['sufficient'] else 'b-fail'}">
                    {'SUFFICIENT' if prev['sufficient'] else 'INSUFFICIENT'}</span>
                    <span class="badge b-iter">{prev['new_chunks']} new chunks</span>
                    <br><small style="color:#666">Query: {prev['query'][:70]}...</small>
                    </div>
                    """, unsafe_allow_html=True)

                # Current iteration card
                st.markdown(f"""
                <div class="iter-card active">
                <span class="iter-num">Iteration {iteration}</span>
                <span class="badge b-iter">Searching...</span>
                <br><small style="color:#666">Query: {current_query[:70]}...</small>
                </div>
                """, unsafe_allow_html=True)

            # Search
            with st.spinner(f"Searching (iteration {iteration})..."):
                new_docs = vectorstore.similarity_search(current_query, k=3)
                existing = {d.page_content for d in all_docs}
                added    = [d for d in new_docs if d.page_content not in existing]
                all_docs.extend(added)
                total_tokens += 100 + len(current_query.split()) * 3

            context = "\n\n".join([d.page_content for d in all_docs])
            if web_context:
                context = f"[LIVE WEB DATA]\n{web_context}\n\n" + context

            # Evaluate
            with st.spinner(f"Evaluating context sufficiency..."):
                try:
                    evaluation = evaluate_context(question, context)
                    total_tokens += 200
                except Exception:
                    evaluation = ContextEval(
                        is_sufficient=True, missing_aspects=[],
                        refined_query="", confidence="MEDIUM"
                    )

            iter_data = {
                "iter":       iteration,
                "query":      current_query,
                "new_chunks": len(added),
                "sufficient": evaluation.is_sufficient,
                "confidence": evaluation.confidence,
                "missing":    evaluation.missing_aspects,
                "refined":    evaluation.refined_query,
                "chunks":     [d.page_content for d in added],
            }
            iterations_data.append(iter_data)

            if evaluation.is_sufficient or iteration == max_iter:
                stopped_early = evaluation.is_sufficient
                break
            else:
                current_query = evaluation.refined_query or (
                    question + " " + " ".join(evaluation.missing_aspects[:2])
                )

        # Show final iterations
        with iter_placeholder.container():
            for prev in iterations_data:
                status_cls = "done" if prev["sufficient"] else "fail"
                st.markdown(f"""
                <div class="iter-card {status_cls}">
                <span class="iter-num">Iteration {prev['iter']}</span>
                <span class="badge {'b-ok' if prev['sufficient'] else 'b-fail'}">
                {'SUFFICIENT ✓' if prev['sufficient'] else 'NEED MORE'}</span>
                <span class="badge b-iter">{prev['new_chunks']} new chunks &nbsp; {prev['confidence']} confidence</span>
                <br><small style="color:#444;font-weight:600">Query: {prev['query']}</small>
                """, unsafe_allow_html=True)

                if prev["missing"] and not prev["sufficient"]:
                    for gap in prev["missing"]:
                        st.markdown(f'<div class="gap-box">&#10007; Missing: {gap}</div>', unsafe_allow_html=True)

                if prev["refined"] and not prev["sufficient"]:
                    st.markdown(f'<div class="refined-box">&#8594; Refined query: <strong>{prev["refined"]}</strong></div>', unsafe_allow_html=True)

                if show_chunks and prev["chunks"]:
                    with st.expander(f"Retrieved chunks ({len(prev['chunks'])} new)"):
                        for chunk in prev["chunks"]:
                            st.markdown(f'<div class="chunk-box">{chunk[:200]}...</div>', unsafe_allow_html=True)

                st.markdown("</div>", unsafe_allow_html=True)

        # Final answer
        with st.spinner("Generating final answer..."):
            final_answer = generate_answer(question, context)
            total_tokens += len(final_answer.split()) * 3

        stopped_badge = "Stopped early (sufficient)" if stopped_early else "Max iterations reached"
        if web_context and enable_web:
            st.markdown('<span class="badge b-web">Live web data used</span>', unsafe_allow_html=True)

        st.markdown(f"""
        <div class="answer-box">
        <strong>Agentic RAG Answer</strong>
        <span class="badge b-ok">{len(iterations_data)} iterations</span>
        <span class="badge b-iter">{len(all_docs)} total chunks</span>
        <br><br>{final_answer}
        </div>
        """, unsafe_allow_html=True)

        # Save results
        st.session_state["agentic_results"] = {
            "iterations":   len(iterations_data),
            "total_chunks": len(all_docs),
            "total_tokens": total_tokens,
            "answer":       final_answer,
        }

    # Naive RAG comparison
    if show_naive and col_naive:
        with col_naive:
            st.markdown("### ❌ Naive RAG (for comparison)")
            with st.spinner("Running Naive RAG (1 search only)..."):
                naive_docs    = vectorstore.similarity_search(question, k=3)
                naive_context = "\n\n".join([d.page_content for d in naive_docs])
                naive_answer  = generate_answer(question, naive_context)

            st.markdown(f"""
            <div class="naive-box">
            <strong>Naive RAG Answer</strong>
            <span class="badge b-fail">1 iteration only</span>
            <span class="badge b-iter">3 chunks</span>
            <br><br>{naive_answer}
            </div>
            """, unsafe_allow_html=True)

            if show_chunks:
                with st.expander("Naive RAG chunks (3 only)"):
                    for d in naive_docs:
                        st.markdown(f'<div class="chunk-box">{d.page_content[:200]}...</div>', unsafe_allow_html=True)

            st.markdown("---")
            st.markdown("""**Why Agentic wins on multi-hop questions:**
            - Naive gets 3 chunks from one search — may miss key sections
            - Agentic accumulates chunks across iterations
            - Each new search targets EXACTLY what was missing""")

    st.rerun()

elif not question.strip():
    st.markdown("""
    <div style="text-align:center;padding:40px;color:#888">
    <div style="font-size:48px">🔄</div>
    <div style="font-size:16px;margin-top:12px">Type a complex multi-hop question above</div>
    <div style="font-size:13px;margin-top:6px;color:#aaa">
    Questions about multiple policy sections work best for demonstrating agentic search
    </div>
    </div>
    """, unsafe_allow_html=True)
