"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 12 · FILE 4 (ENHANCED) — Multi-Document RAG Live UI       ║
║  Topic: Query Across 3 Live Knowledge Sources Simultaneously               ║
║  Run:   streamlit run D12_4_multi_doc_rag_ui.py                            ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  REAL-TIME DATA SOURCES:                                                    ║
║  1. HR Policy (local)    — techcorp_hr_policy_2025.txt                    ║
║  2. Support Tickets (local) — techcorp_support_tickets.csv               ║
║  3. Live Web (DuckDuckGo) — real-time search results                     ║
║  4. Wikipedia API        — dynamic knowledge articles                     ║
║                                                                              ║
║  UI FEATURES:                                                               ║
║  - 3-column source panel: HR | Tickets | Web                               ║
║  - Routing decision shown visually with colour flow                        ║
║  - Every retrieved chunk colour-coded by source                           ║
║  - Live source ingestion status                                            ║
║  - Side-by-side: single-source vs multi-source answer quality             ║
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
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders.csv_loader import CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

st.set_page_config(
    page_title="Multi-Document RAG — 3 Live Sources",
    page_icon="📚",
    layout="wide"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Sora', sans-serif; }
.header{background:linear-gradient(135deg,#080F1E,#0d1f3c);padding:20px 24px;border-radius:10px;border-left:5px solid #00C9A7;margin-bottom:20px}
.header h1{color:#fff;font-size:22px;margin:0}
.header p{color:#F5A623;font-size:12px;margin:4px 0 0}
.src-hr{background:#e6f9f5;border:2px solid #00C9A7;border-radius:8px;padding:14px}
.src-tk{background:#fff8e6;border:2px solid #F5A623;border-radius:8px;padding:14px}
.src-web{background:#f5eeff;border:2px solid #9B59B6;border-radius:8px;padding:14px}
.src-hr h4{color:#00C9A7;font-size:13px;font-weight:700;margin-bottom:8px}
.src-tk h4{color:#F5A623;font-size:13px;font-weight:700;margin-bottom:8px}
.src-web h4{color:#9B59B6;font-size:13px;font-weight:700;margin-bottom:8px}
.chunk-hr{background:#d4f5ec;border-left:3px solid #00C9A7;padding:8px;border-radius:4px;margin:4px 0;font-size:11.5px}
.chunk-tk{background:#fff3d4;border-left:3px solid #F5A623;padding:8px;border-radius:4px;margin:4px 0;font-size:11.5px}
.chunk-web{background:#ede5ff;border-left:3px solid #9B59B6;padding:8px;border-radius:4px;margin:4px 0;font-size:11.5px}
.route-flow{background:#080F1E;padding:14px;border-radius:8px;font-family:monospace;font-size:12px;color:#00FF00;margin:10px 0}
.answer-box{background:#fff;border:2px solid #080F1E;border-radius:8px;padding:16px;margin:10px 0}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin:2px}
.b-hr{background:#e6f9f5;color:#00C9A7}
.b-tk{background:#fff8e6;color:#e09612}
.b-web{background:#f5eeff;color:#9B59B6}
.sim-score{font-size:10px;color:#888;font-family:monospace}
.active-src{border-width:3px!important;box-shadow:0 0 12px rgba(0,201,167,.3)}
.stat-pill{background:#080F1E;color:#00C9A7;padding:4px 12px;border-radius:20px;font-size:12px;font-weight:700;display:inline-block;margin:2px}
</style>
""", unsafe_allow_html=True)


# ── Load LLM ───────────────────────────────────────────────────────────────
@st.cache_resource
def load_llm():
    return ChatOpenAI(model="gpt-4o-mini", temperature=0)

llm = load_llm()


# ── Real-time web search ───────────────────────────────────────────────────
def web_search(query: str) -> list:
    """DuckDuckGo search — returns list of text snippets."""
    try:
        import requests, urllib3
        urllib3.disable_warnings()
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q":query,"format":"json","no_html":"1","skip_disambig":"1"},
            timeout=5, verify=False
        )
        data    = resp.json()
        results = []
        abstract = data.get("AbstractText","")
        if abstract:
            results.append({"text": abstract[:500], "source": data.get("AbstractURL","Web")})
        answer = data.get("Answer","")
        if answer:
            results.append({"text": answer[:300], "source": "DuckDuckGo Direct Answer"})
        for topic in data.get("RelatedTopics",[])[:3]:
            text = topic.get("Text","")
            if text:
                results.append({"text": text[:300], "source": topic.get("FirstURL","Web")})
        return results[:4]
    except Exception:
        return []

def wikipedia_fetch(topic: str) -> str:
    try:
        import requests, urllib3
        urllib3.disable_warnings()
        resp = requests.get(
            f"https://en.wikipedia.org/api/rest_v1/page/summary/{topic.replace(' ','_')}",
            timeout=5, verify=False
        )
        if resp.status_code == 200:
            return resp.json().get("extract","")[:600]
    except Exception:
        pass
    return ""


# ── Build local collections ────────────────────────────────────────────────
@st.cache_resource
def build_collections():
    """Build ChromaDB collections from local files."""
    api_key      = os.environ.get("OPENAI_API_KEY","")
    ef           = OpenAIEmbeddingFunction(api_key=api_key, model_name="text-embedding-3-small")
    db           = chromadb.PersistentClient(path="./techcorp_multi_ui_db")
    splitter     = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60)
    collections  = {}

    # HR Policy
    hr_path = Path(__file__).parent / "techcorp_hr_policy_2025.txt"
    if hr_path.exists():
        try: db.delete_collection("ui_hr_policy")
        except: pass
        hr_col = db.get_or_create_collection("ui_hr_policy", embedding_function=ef,
                                              metadata={"hnsw:space":"cosine"})
        chunks = splitter.split_documents(TextLoader(str(hr_path), encoding="utf-8").load())
        hr_col.upsert(
            ids       = [f"hr_{i}" for i in range(len(chunks))],
            documents = [c.page_content for c in chunks],
            metadatas = [{"source":"HR Policy","section":c.page_content[:40]} for c in chunks]
        )
        collections["HR Policy"] = hr_col

    # Support Tickets
    tk_path = Path(__file__).parent / "techcorp_support_tickets.csv"
    if tk_path.exists():
        try: db.delete_collection("ui_tickets")
        except: pass
        tk_col = db.get_or_create_collection("ui_tickets", embedding_function=ef,
                                              metadata={"hnsw:space":"cosine"})
        ticket_docs = CSVLoader(str(tk_path), encoding="utf-8").load()
        tk_col.upsert(
            ids       = [f"tk_{i}" for i in range(len(ticket_docs))],
            documents = [d.page_content for d in ticket_docs],
            metadatas = [{"source":"Support Tickets","row":i} for i in range(len(ticket_docs))]
        )
        collections["Support Tickets"] = tk_col

    return collections

# ── Query router ───────────────────────────────────────────────────────────
def route_query(question: str, collections: dict, enable_web: bool) -> dict:
    """Decide which sources to search."""
    q = question.lower()
    hr_kw      = ["leave","wfh","work from home","salary","expense","appraisal",
                  "performance","notice","probation","resign","policy","allowance"]
    ticket_kw  = ["login","sso","error","not working","slow","crash","issue",
                  "broken","failed","fix","resolve","dashboard","api","billing"]
    web_kw     = ["latest","current","today","2024","2025","2026","news",
                  "update","recent","publicly","industry"]

    routes  = {}
    reasons = []

    hr_score     = sum(1 for k in hr_kw     if k in q)
    ticket_score = sum(1 for k in ticket_kw if k in q)
    web_score    = sum(1 for k in web_kw    if k in q)

    if hr_score >= 1 and "HR Policy" in collections:
        routes["HR Policy"] = True
        reasons.append(f"HR keywords detected ({hr_score} matches)")
    if ticket_score >= 1 and "Support Tickets" in collections:
        routes["Support Tickets"] = True
        reasons.append(f"Tech support keywords ({ticket_score} matches)")
    if (web_score >= 1 or not routes) and enable_web:
        routes["Live Web"] = True
        reasons.append("Live web for current/supplementary data")
    if not routes and "HR Policy" in collections:
        routes["HR Policy"] = True
        reasons.append("Default: HR Policy")

    return {"routes": routes, "reasons": reasons}


# ══════════════════════════════════════════════════════════════════════════
# MAIN UI
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="header">
  <h1>&#x1F4DA; Multi-Document RAG &mdash; 3 Live Knowledge Sources</h1>
  <p>HR Policy &bull; Support Ticket History &bull; Real-Time Web Search</p>
</div>
""", unsafe_allow_html=True)

# Build collections with progress
with st.spinner("Loading knowledge bases..."):
    try:
        collections = build_collections()
        status_parts = []
        for name, col in collections.items():
            count = col.count()
            status_parts.append(f"**{name}**: {count} chunks")
        st.markdown(" &nbsp;|&nbsp; ".join(status_parts))
    except Exception as e:
        st.error(f"Error building collections: {e}")
        st.stop()

st.markdown("---")

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### ⚙️ Sources")
    enable_hr     = st.toggle("HR Policy",       value=True)
    enable_tickets= st.toggle("Support Tickets", value=True)
    enable_web    = st.toggle("Live Web Search",  value=True)

    st.markdown("---")
    st.markdown("### 💡 Try These")
    examples = [
        "My SSO login stopped working. What do I do?",
        "What is the WFH policy and have there been SSO issues before?",
        "How many leave days do I get and what are common leave-related issues?",
        "Dashboard loading slowly — any known fixes and relevant IT policy?",
        "What are the latest best practices for employee leave management?",
    ]
    for ex in examples:
        if st.button(ex[:45]+"...", key=ex[:12], use_container_width=True):
            st.session_state["mdoc_q"] = ex

# ── Filter collections ─────────────────────────────────────────────────────
active_collections = {}
if enable_hr      and "HR Policy"       in collections: active_collections["HR Policy"]       = collections["HR Policy"]
if enable_tickets and "Support Tickets" in collections: active_collections["Support Tickets"] = collections["Support Tickets"]

# ── Question input ─────────────────────────────────────────────────────────
question = st.text_input(
    "Ask a question that may span multiple knowledge sources:",
    value=st.session_state.get("mdoc_q",""),
    placeholder="My SSO stopped working. What should I do and is there a known fix?",
    key="mdoc_main"
)

run_btn = st.button("▶ Search All Sources", type="primary", use_container_width=True)

if run_btn and question.strip():

    # Step 1: Route
    routing = route_query(question, active_collections, enable_web)
    routes  = routing["routes"]

    st.markdown("### 🚦 Routing Decision")
    route_code = f"Question: {question[:60]}...\n\n"
    for reason in routing["reasons"]:
        route_code += f"-> {reason}\n"
    route_code += f"\nSearching: {', '.join(routes.keys())}"
    st.markdown(f'<div class="route-flow">{route_code}</div>', unsafe_allow_html=True)

    for reason in routing["reasons"]:
        st.markdown(f"- {reason}")

    st.markdown("---")
    st.markdown("### 📊 Results by Source")

    # Step 2: Search each source
    all_results = []
    source_results = {}

    # Determine columns
    n_sources = sum([
        1 if "HR Policy" in routes else 0,
        1 if "Support Tickets" in routes else 0,
        1 if "Live Web" in routes else 0,
    ])
    if n_sources == 0: n_sources = 1
    cols = st.columns(n_sources)
    col_idx = 0

    # HR Policy
    if "HR Policy" in routes and "HR Policy" in active_collections:
        hr_col_ui = active_collections["HR Policy"]
        with cols[col_idx]:
            col_idx += 1
            st.markdown('<div class="src-hr"><h4>&#128196; HR Policy</h4>', unsafe_allow_html=True)
            with st.spinner("Searching HR Policy..."):
                results = hr_col_ui.query(query_texts=[question], n_results=3)
            for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
                sim = round(max(0.0, 1-dist), 3)
                st.markdown(f"""
                <div class="chunk-hr">
                <span class="badge b-hr">HR Policy</span>
                <span class="sim-score">sim: {sim}</span>
                <br>{doc[:200]}...
                </div>
                """, unsafe_allow_html=True)
                all_results.append({"text":doc,"source":"HR Policy","sim":sim})
            source_results["HR Policy"] = results["documents"][0]
            st.markdown('</div>', unsafe_allow_html=True)

    # Support Tickets
    if "Support Tickets" in routes and "Support Tickets" in active_collections:
        tk_col_ui = active_collections["Support Tickets"]
        with cols[col_idx]:
            col_idx += 1
            st.markdown('<div class="src-tk"><h4>&#127979; Support Tickets</h4>', unsafe_allow_html=True)
            with st.spinner("Searching Ticket History..."):
                results = tk_col_ui.query(query_texts=[question], n_results=3)
            for doc, meta, dist in zip(results["documents"][0], results["metadatas"][0], results["distances"][0]):
                sim = round(max(0.0, 1-dist), 3)
                st.markdown(f"""
                <div class="chunk-tk">
                <span class="badge b-tk">Past Ticket</span>
                <span class="sim-score">sim: {sim}</span>
                <br>{doc[:200]}...
                </div>
                """, unsafe_allow_html=True)
                all_results.append({"text":doc,"source":"Support Tickets","sim":sim})
            source_results["Support Tickets"] = results["documents"][0]
            st.markdown('</div>', unsafe_allow_html=True)

    # Live Web
    if "Live Web" in routes and enable_web:
        with cols[col_idx]:
            col_idx += 1
            st.markdown('<div class="src-web"><h4>&#127760; Live Web Search</h4>', unsafe_allow_html=True)
            with st.spinner("Searching live web..."):
                web_results = web_search(question)

            if web_results:
                for wr in web_results[:3]:
                    st.markdown(f"""
                    <div class="chunk-web">
                    <span class="badge b-web">Live Web</span>
                    <span class="sim-score">{wr['source'][:40]}</span>
                    <br>{wr['text'][:200]}...
                    </div>
                    """, unsafe_allow_html=True)
                    all_results.append({"text":wr["text"],"source":"Live Web","sim":0.7})
                source_results["Live Web"] = [r["text"] for r in web_results[:3]]
            else:
                st.info("No live web results (check internet connection)")
            st.markdown('</div>', unsafe_allow_html=True)

    # Step 3: Merge and generate answer
    all_results.sort(key=lambda x: x["sim"], reverse=True)
    top_results = all_results[:6]

    context_parts = []
    for r in top_results:
        label = r["source"]
        context_parts.append(f"[FROM: {label}]\n{r['text']}")
    context = "\n\n".join(context_parts)

    st.markdown("---")
    st.markdown("### 💬 Answer (from all sources combined)")

    with st.spinner("Generating answer from combined sources..."):
        chain = (
            ChatPromptTemplate.from_messages([
                ("system",
                 "You are TechCorp's intelligent HR and support assistant.\n"
                 "Answer using ALL the context below.\n"
                 "For each key point, mention which source it came from (HR Policy / Support Tickets / Live Web).\n"
                 "If not in any context: 'Not found in available sources.'\n\n"
                 "CONTEXT:\n{context}"),
                ("human", "{question}")
            ]) | llm | StrOutputParser()
        )
        answer = chain.invoke({"context": context, "question": question})

    sources_used = list(routes.keys())
    badges = ""
    for s in sources_used:
        cls = {"HR Policy":"b-hr","Support Tickets":"b-tk","Live Web":"b-web"}.get(s,"b-hr")
        badges += f'<span class="badge {cls}">{s}</span> '

    st.markdown(f"""
    <div class="answer-box">
    {badges}
    <br><br>{answer}
    </div>
    """, unsafe_allow_html=True)

    # Stats
    st.markdown("---")
    c1,c2,c3,c4 = st.columns(4)
    c1.markdown(f'<div class="stat-pill">Sources searched: {len(routes)}</div>', unsafe_allow_html=True)
    c2.markdown(f'<div class="stat-pill">Chunks retrieved: {len(top_results)}</div>', unsafe_allow_html=True)
    c3.markdown(f'<div class="stat-pill">Avg similarity: {sum(r["sim"] for r in top_results)/len(top_results):.3f}</div>', unsafe_allow_html=True)
    est_cost = (len(question.split())*3 + len(answer.split())*3) * 0.00000015 * 83
    c4.markdown(f'<div class="stat-pill">Est. cost: Rs.{est_cost:.4f}</div>', unsafe_allow_html=True)

    st.rerun()

elif not question.strip():
    c1,c2,c3 = st.columns(3)
    with c1:
        st.markdown("""
        <div class="src-hr" style="min-height:160px">
        <h4>📄 HR Policy</h4>
        <p style="font-size:12px">techcorp_hr_policy_2025.txt<br>Leave, WFH, Expenses, Performance<br>8 sections, 28 chunks</p>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown("""
        <div class="src-tk" style="min-height:160px">
        <h4>🎫 Support Tickets</h4>
        <p style="font-size:12px">techcorp_support_tickets.csv<br>15 past resolved issues<br>Login, Billing, Performance, Data</p>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown("""
        <div class="src-web" style="min-height:160px">
        <h4>🌐 Live Web Search</h4>
        <p style="font-size:12px">DuckDuckGo instant answers<br>Real-time data, no API key<br>Current events and supplementary info</p>
        </div>
        """, unsafe_allow_html=True)
    st.markdown("""
    <div style="text-align:center;padding:30px;color:#888">
    <div style="font-size:13px">Type a question above to search all sources simultaneously</div>
    </div>
    """, unsafe_allow_html=True)
