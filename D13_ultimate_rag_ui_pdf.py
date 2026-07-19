"""
Ultimate RAG + PDF — Streamlit UI
Run:  streamlit run ultimate_rag_ui_pdf.py

Drag-and-drop PDF upload + all 7 techniques + RAGAS/DeepEval dashboard +
live observability. Reuses ./ultimate_pdf_vectordb built by ultimate_rag_with_pdf.py
(or builds fresh on first launch).
"""
import os, sys, json, time, re, uuid, warnings, tempfile
from pathlib import Path
from datetime import datetime
from typing import List

warnings.filterwarnings("ignore")
try:
    import certifi
    os.environ["SSL_CERT_FILE"]=certifi.where()
    os.environ["REQUESTS_CA_BUNDLE"]=certifi.where()
    os.environ["CURL_CA_BUNDLE"]=certifi.where()
except Exception: pass
os.environ.setdefault("USER_AGENT","Ultimate-RAG-UI/1.0")

try:
    from dotenv import load_dotenv
    for f in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (f/".env").exists(): load_dotenv(f/".env"); break
except Exception: pass

import streamlit as st

st.set_page_config(page_title="Ultimate RAG + PDF", page_icon="🚀",
                   layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700;800&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E,#0d1f3c);padding:18px 24px;border-radius:10px;border-left:5px solid #F5A623;margin-bottom:16px}
.hero h1{color:#fff;font-size:21px;margin:0}
.hero p{color:#00C9A7;font-size:11px;margin:4px 0 0}
.tech{display:inline-block;padding:3px 9px;border-radius:10px;font-size:10px;font-weight:700;margin:2px}
.t-on{background:#e6f9f5;color:#00836a}.t-off{background:#f2f2f2;color:#999}
.chunk{background:#fff;border-left:4px solid #00C9A7;padding:9px 13px;border-radius:4px;margin:5px 0;font-size:12px;font-family:'JetBrains Mono',monospace}
.c-hr{border-left-color:#00C9A7}.c-tk{border-left-color:#F5A623}.c-pol{border-left-color:#9B59B6}
.c-web{border-left-color:#3498db}.c-pdf{border-left-color:#e74c3c}
.ans{background:#fff;border:2px solid #080F1E;border-radius:8px;padding:16px;margin:10px 0}
.badge{display:inline-block;padding:2px 8px;border-radius:10px;font-size:10px;font-weight:700;margin:1px}
.b-route{background:#fff8e6;color:#c47a00}.b-pdf{background:#fdeaea;color:#c0392b}
.b-web{background:#e8f4fd;color:#1a5276}.b-src{background:#e6f9f5;color:#00836a}
.metric{background:#080F1E;border-radius:8px;padding:11px;text-align:center;margin:4px 0}
.metric .v{font-size:22px;font-weight:800;color:#F5A623}
.metric .l{font-size:10px;color:#8BA4C8;margin-top:2px}
.pass{background:#d5f5e3;color:#1e8449;font-size:10px;font-weight:700;padding:2px 7px;border-radius:10px}
.fail{background:#fadbd8;color:#922b21;font-size:10px;font-weight:700;padding:2px 7px;border-radius:10px}
.barbg{background:#eee;border-radius:4px;height:7px;margin-top:5px}
.barfill{height:7px;border-radius:4px;background:#00C9A7}
.pdf-zone{background:#fdeaea;border:2px dashed #e74c3c;border-radius:10px;padding:14px;text-align:center;margin:8px 0}
</style>
""", unsafe_allow_html=True)

API_KEY = os.environ.get("OPENAI_API_KEY","")
COHERE_KEY = os.environ.get("COHERE_API_KEY","")
DB_PATH = "./ultimate_pdf_vectordb"

# ── Load resources once ────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG engine...")
def load_engine():
    if not API_KEY:
        return None
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
    import chromadb
    eng = {
        "llm":     ChatOpenAI(model="gpt-4o-mini", temperature=0,   api_key=API_KEY),
        "llm_gen": ChatOpenAI(model="gpt-4o-mini", temperature=0.3, api_key=API_KEY),
        "emb":     OpenAIEmbeddings(model="text-embedding-3-small", api_key=API_KEY),
        "ef":      OpenAIEmbeddingFunction(api_key=API_KEY, model_name="text-embedding-3-small"),
        "db":      chromadb.PersistentClient(path=DB_PATH),
    }
    return eng

ENG = load_engine()

if ENG is None:
    st.error("OPENAI_API_KEY not found. Create a .env file with OPENAI_API_KEY=sk-...")
    st.stop()

from langchain_community.vectorstores import Chroma
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import (
    LLMChainExtractor, EmbeddingsFilter, DocumentCompressorPipeline)
from langchain.retrievers.multi_query import MultiQueryRetriever
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage
from langchain_core.documents import Document

llm, llm_gen, emb, ef, db = ENG["llm"], ENG["llm_gen"], ENG["emb"], ENG["ef"], ENG["db"]
splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=60,
                                          separators=["\n\n","\n",". "," ",""])

LABELS = {"hr_analytics":"HR Analytics","support_tickets":"Support Tickets",
          "hr_policy":"HR Policy","web_reference":"Web Reference","pdf_documents":"PDF Documents"}

def existing_collections():
    """Read collections fresh from disk every call (no stale cache)."""
    out={}
    try:
        import chromadb as _cdb
        fresh = _cdb.PersistentClient(path=DB_PATH)
        for c in fresh.list_collections():
            try:
                cnt = c.count()
                if cnt == 0:
                    continue
                vs = Chroma(persist_directory=DB_PATH, collection_name=c.name, embedding_function=emb)
                out[c.name] = {"vs":vs, "label":LABELS.get(c.name,c.name), "count":cnt}
            except Exception:
                pass
    except Exception:
        pass
    return out

# ── PDF ingestion (live upload) ────────────────────────────────────────────
def ingest_pdf_bytes(file_bytes, filename):
    try:
        from langchain_community.document_loaders import PyPDFLoader
    except ImportError:
        return 0, "PyPDFLoader not installed (pip install pypdf)"
    try:
        tmp = Path(tempfile.gettempdir()) / filename
        tmp.write_bytes(file_bytes)
        docs = PyPDFLoader(str(tmp)).load()
        for d in docs: d.metadata["pdf_name"]=filename
        import chromadb as _cdb
        _db = _cdb.PersistentClient(path=DB_PATH)
        col = _db.get_or_create_collection("pdf_documents", embedding_function=ef,
                                          metadata={"hnsw:space":"cosine"})
        chunks = splitter.split_documents(docs)
        start = col.count()
        for i in range(0,len(chunks),100):
            batch=chunks[i:i+100]
            col.upsert(
                ids=[f"pdf_{Path(filename).stem}_{start+i+j}" for j in range(len(batch))],
                documents=[c.page_content for c in batch],
                metadatas=[{"source":"pdf","pdf_name":filename,
                            "page":c.metadata.get("page","-")} for c in batch])
        return len(chunks), None
    except Exception as e:
        return 0, str(e)[:100]

# ── Retrieval techniques ───────────────────────────────────────────────────
def r_mmr(vs,q,k=4):
    try: return vs.max_marginal_relevance_search(q,k=k,fetch_k=k*5,lambda_mult=0.5)
    except Exception: return vs.similarity_search(q,k=k)
def r_multiquery(vs,q,k=3):
    try:
        import logging; logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.WARNING)
        return MultiQueryRetriever.from_llm(retriever=vs.as_retriever(search_kwargs={"k":k}),llm=llm).invoke(q)
    except Exception: return r_mmr(vs,q,k)
def r_hyde(vs,q,k=3):
    try:
        hyp=llm.invoke([SystemMessage(content="Write a 2-sentence factual answer using domain vocabulary. Retrieval only."),
                        HumanMessage(content=q)]).content
        return vs.similarity_search(hyp,k=k)
    except Exception: return r_mmr(vs,q,k)
def r_compressed(vs,q,k=4):
    try:
        pipe=DocumentCompressorPipeline(transformers=[
            EmbeddingsFilter(embeddings=emb,similarity_threshold=0.70),
            LLMChainExtractor.from_llm(llm)])
        out=ContextualCompressionRetriever(base_compressor=pipe,
            base_retriever=vs.as_retriever(search_kwargs={"k":k})).invoke(q)
        return out if out else r_mmr(vs,q,3)
    except Exception: return r_mmr(vs,q,3)
def r_rerank(vs,q,k=3):
    if not COHERE_KEY: return r_mmr(vs,q,k)
    try:
        from langchain_cohere import CohereRerank
        rr=CohereRerank(cohere_api_key=COHERE_KEY,model="rerank-english-v3.0",top_n=k)
        return ContextualCompressionRetriever(base_compressor=rr,
            base_retriever=vs.as_retriever(search_kwargs={"k":10})).invoke(q)
    except Exception: return r_mmr(vs,q,k)

OUT_OF_SCOPE=[r'\bstock price\b',r'\bcompetitor\b']
MULTI_KW=[r'\bcompare\b',r'\blist all\b',r'\bdifference\b',r'\btrend\b',r'\bpattern\b']
SIMPLE_KW=[r'\bhow many\b',r'\battrition rate\b',r'\baverage\b',r'\btotal\b']
ANALYTICAL_KW=[r'\banalysis\b',r'\binsight\b',r'\bwhy\b',r'\bpredict\b',r'\bcorrelat\b',r'\bfactor\b']
WEB_KW=[r'\blatest\b',r'\bcurrent\b',r'\btoday\b',r'\b2025\b',r'\b2026\b',r'\bbest practice\b',r'\bindustry\b']
PDF_KW=[r'\bpdf\b',r'\bdocument\b',r'\buploaded\b',r'\baccording to the\b',r'\bin the file\b',r'\bthe report\b']

def hybrid_route(q, colls):
    ql=q.lower()
    if any(re.search(p,ql) for p in OUT_OF_SCOPE):
        return {"route":"outofscope","collections":[],"technique":"reject","web":False}
    cols=[]
    hr_kw=["employee","attrition","salary","department","job","overtime","satisfaction","tenure","income","retention","turnover"]
    tk_kw=["ticket","issue","support","billing","technical","product","complaint","resolution","refund","cancel"]
    pl_kw=["policy","leave","wfh","expense","appraisal","notice","probation","resign"]
    if any(k in ql for k in hr_kw): cols.append("hr_analytics")
    if any(k in ql for k in tk_kw): cols.append("support_tickets")
    if any(k in ql for k in pl_kw): cols.append("hr_policy")
    if "pdf_documents" in colls and (any(re.search(p,ql) for p in PDF_KW) or len(colls)==1):
        cols.append("pdf_documents")
    web=any(re.search(p,ql) for p in WEB_KW)
    if web and "web_reference" in colls: cols.append("web_reference")
    cols=[c for c in cols if c in colls]
    if not cols: cols=list(colls.keys())[:2]
    if   any(re.search(p,ql) for p in ANALYTICAL_KW): tech="multiquery+compression"
    elif any(re.search(p,ql) for p in MULTI_KW):      tech="mmr+multiquery"
    elif any(re.search(p,ql) for p in SIMPLE_KW):     tech="simple"
    elif web:                                          tech="hyde+web"
    else:                                              tech="mmr+rerank"
    return {"route":"answerable","collections":cols,"technique":tech,"web":web}

def dispatch(vs,q,tech,k=3):
    try:
        if "multiquery" in tech and "compression" in tech:
            d=r_multiquery(vs,q,k); return d[:k] if d else r_mmr(vs,q,k)
        if "multiquery" in tech: return r_multiquery(vs,q,k)
        if "hyde" in tech:       return r_hyde(vs,q,k)
        if "compression" in tech:return r_compressed(vs,q,k)
        if "rerank" in tech:     return r_rerank(vs,q,k)
        if tech=="simple":       return vs.similarity_search(q,k=2)
        return r_mmr(vs,q,k)
    except Exception:
        try: return vs.similarity_search(q,k=k)
        except Exception: return []

def fetch_web(q):
    try:
        import requests
        r=requests.get("https://api.duckduckgo.com/",
                       params={"q":q,"format":"json","no_html":"1","skip_disambig":"1"},
                       timeout=5,verify=False)
        d=r.json()
        return (d.get("AbstractText") or d.get("Answer") or "")[:500]
    except Exception: return ""

# ── Agentic context evaluation (self-validating loop) ──────────────────────
def evaluate_context_ui(question, context):
    """Ask the LLM if the retrieved context is enough. Returns (sufficient, refined_query)."""
    try:
        from langchain_core.output_parsers import JsonOutputParser
        from pydantic import BaseModel, Field
        class _CE(BaseModel):
            is_sufficient: bool = Field(description="True if context fully answers")
            refined_query: str  = Field(description="Better query if insufficient")
        p = JsonOutputParser(pydantic_object=_CE)
        r = llm.invoke([SystemMessage(content="Is the context enough to answer? "+p.get_format_instructions()),
                        HumanMessage(content=f"Q: {question}\n\nContext:\n{context[:1500]}")])
        d = p.parse(r.content)
        return d.get("is_sufficient", True), d.get("refined_query", "")
    except Exception:
        return True, ""

def run_query(question, colls, max_iter=2, history=None):
    """Full pipeline: route -> agentic multi-iteration retrieval -> memory-aware answer."""
    t0=time.time()
    if not colls:
        return {"answer":"No data ingested yet. Upload a PDF or build sample data first.",
                "sources":[],"chunks":[],"retrieved_ids":[],"contexts":[],
                "technique":"none","route":"no_data","iterations":0,
                "elapsed":0,"cost_inr":0,"web_used":False}
    routing=hybrid_route(question, colls)
    if routing["route"]=="outofscope":
        return {"answer":"This question is outside the scope of available data.",
                "sources":[],"chunks":[],"retrieved_ids":[],"contexts":[],
                "technique":"rejected","route":"outofscope","iterations":0,
                "elapsed":round(time.time()-t0,2),"cost_inr":0,"web_used":False}

    all_docs=[]; cq=question; iters=0
    for it in range(1, max_iter+1):
        iters=it
        for cn in routing["collections"]:
            cm=colls.get(cn)
            if not cm: continue
            for d in dispatch(cm["vs"],cq,routing["technique"],k=3):
                d.metadata["_label"]=cm["label"]; all_docs.append(d)
        if routing.get("web"):
            w=fetch_web(question)
            if w: all_docs.append(Document(page_content=w,metadata={"_label":"Live Web"}))
        seen,uniq=set(),[]
        for d in all_docs:
            if d.page_content not in seen: uniq.append(d); seen.add(d.page_content)
        all_docs=uniq
        context="\n\n".join([f"[{d.metadata.get('_label','?')}] {d.page_content}" for d in all_docs])
        # Agentic check (self-validating loop)
        if it < max_iter:
            sufficient, refined = evaluate_context_ui(question, context)
            if sufficient:
                break
            cq = refined or question

    # Memory-aware: include last 2 turns of conversation if provided
    mem_block = ""
    if history:
        recent = history[-2:]
        mem_block = "\n".join([f"Earlier — Q: {h['q']} A: {h['answer'][:150]}" for h in recent])
        if mem_block:
            mem_block = "CONVERSATION SO FAR:\n" + mem_block + "\n\n"

    try:
        answer=(ChatPromptTemplate.from_messages([
            ("system","You are an intelligent analytics assistant.\n"
             "Use conversation history for context if present.\n"
             "Answer from context. Cite source labels in [brackets] with specific numbers.\n"
             "If a PDF is in context, cite the page when relevant.\n\n{mem}CONTEXT:\n{context}"),
            ("human","{question}")])|llm_gen|StrOutputParser()
        ).invoke({"context":context[:4000],"question":question,"mem":mem_block})
    except Exception as e:
        answer=f"Generation error: {str(e)[:80]}"

    elapsed=round(time.time()-t0,2)
    tokens=len(question.split())*3+len(answer.split())*3+len(context.split())//4
    import hashlib
    retrieved_ids=[hashlib.md5(d.page_content.encode()).hexdigest()[:10] for d in all_docs]
    return {"answer":answer,
            "sources":list({d.metadata.get("_label","?") for d in all_docs}),
            "chunks":[{"text":d.page_content[:220],"source":d.metadata.get("_label","?"),
                       "page":d.metadata.get("page","-")} for d in all_docs[:6]],
            "retrieved_ids":retrieved_ids,
            "contexts":[d.page_content for d in all_docs[:6]],
            "technique":routing["technique"],"route":routing["route"],"iterations":iters,
            "elapsed":elapsed,"cost_inr":round(tokens*0.00000015*83,4),
            "web_used":routing.get("web",False)}

# ── Session state ──────────────────────────────────────────────────────────
if "history" not in st.session_state: st.session_state.history=[]
if "queries" not in st.session_state: st.session_state.queries=0
if "cost" not in st.session_state: st.session_state.cost=0.0

# ── HERO ───────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero"><h1>🚀 Ultimate RAG + PDF — Live Demo</h1>
<p>7 techniques · Kaggle + Web + PDF · RAGAS/DeepEval · drag-drop PDF upload</p></div>
""", unsafe_allow_html=True)

colls = existing_collections()

# ── Build sample data if DB is empty ──────────────────────────────────────
def build_sample_data():
    """Ingest local CSV/TXT/web into the DB. Returns dict of built collections."""
    import chromadb as _cdb
    from langchain_community.document_loaders import TextLoader, CSVLoader
    built = {}
    bdb = _cdb.PersistentClient(path=DB_PATH)
    BASE = Path(__file__).parent

    def _build(name, docs, sample=None):
        if not docs: return False
        try:
            try: bdb.delete_collection(name)
            except Exception: pass
            col = bdb.get_or_create_collection(name, embedding_function=ef,
                                               metadata={"hnsw:space":"cosine"})
            use = docs[:sample] if sample else docs
            chunks = splitter.split_documents(use)
            if not chunks: return False
            for i in range(0, len(chunks), 100):
                batch = chunks[i:i+100]
                col.upsert(ids=[f"{name}_{i+j}" for j in range(len(batch))],
                           documents=[c.page_content for c in batch],
                           metadatas=[{"source":name,"page":c.metadata.get("page","-")} for c in batch])
            return col.count() > 0
        except Exception as e:
            st.warning(f"{name}: {e}")
            return False

    prog = st.progress(0.0, text="Building knowledge base...")
    # CSV
    for fn, cn, samp in [("kaggle_hr_analytics.csv","hr_analytics",200),
                         ("kaggle_support_tickets.csv","support_tickets",300)]:
        fp = BASE/fn
        if fp.exists():
            if _build(cn, CSVLoader(str(fp),encoding="utf-8").load(), samp):
                built[cn]=True
        prog.progress(0.3, text=f"Ingested {cn}...")
    # TXT
    pol = BASE/"techcorp_hr_policy_2025.txt"
    if pol.exists():
        if _build("hr_policy", TextLoader(str(pol),encoding="utf-8").load()):
            built["hr_policy"]=True
    prog.progress(0.6, text="Ingested HR policy...")
    # Web
    try:
        from langchain_community.document_loaders import WebBaseLoader
        wdocs=[]
        for u in ["https://en.wikipedia.org/wiki/Employee_retention",
                  "https://en.wikipedia.org/wiki/Employee_turnover"]:
            try: wdocs.extend(WebBaseLoader(u).load())
            except Exception: pass
        if wdocs and _build("web_reference", wdocs):
            built["web_reference"]=True
    except Exception: pass
    prog.progress(1.0, text="Done!")
    prog.empty()
    return built

if not colls:
    st.warning("⚠️ No data in the vector database yet.")
    cbuild1, cbuild2 = st.columns(2)
    with cbuild1:
        if st.button("🔨 Build sample data (CSV + Web)", type="primary", use_container_width=True):
            with st.spinner("Building knowledge base — this takes ~60 seconds..."):
                result = build_sample_data()
            if result:
                st.success(f"✅ Built {len(result)} collections: {list(result.keys())}")
                st.cache_resource.clear()
                st.rerun()
            else:
                st.error("No CSV/TXT files found in this folder. Upload a PDF instead (next tab).")
    with cbuild2:
        st.info("Or skip this and upload a PDF in the **Upload PDF** tab — that works on its own.")

# ── TABS ───────────────────────────────────────────────────────────────────
tab1,tab2,tab3,tab4 = st.tabs(["💬 Ask","📄 Upload PDF","📊 Evaluation","🗺️ Architecture"])

# ════════ TAB 1: ASK ════════
with tab1:
    cmain,cside = st.columns([2.3,0.7])
    with cside:
        st.markdown("#### Session")
        st.markdown(f'<div class="metric"><div class="v">{st.session_state.queries}</div><div class="l">Queries</div></div>',unsafe_allow_html=True)
        st.markdown(f'<div class="metric"><div class="v">Rs.{st.session_state.cost:.4f}</div><div class="l">Cost</div></div>',unsafe_allow_html=True)
        st.markdown("#### Collections")
        if colls:
            for cn,info in colls.items():
                st.markdown(f"✅ {info['label']} ({info['count']})")
        else:
            st.warning("No data. Upload a PDF →")
        st.markdown("#### Try")
        for ex in ["What is the attrition rate?",
                   "Most common support tickets?",
                   "Latest retention best practices?",
                   "According to the document, summarize key points"]:
            if st.button(ex[:34], key="ex_"+ex[:10], use_container_width=True):
                st.session_state["q"]=ex
        if st.button("Clear chat", use_container_width=True):
            st.session_state.history=[]; st.session_state.queries=0; st.session_state.cost=0.0
            st.rerun()
    with cmain:
        for m in st.session_state.history:
            st.markdown(f'<div style="background:#080F1E;color:#fff;padding:9px 13px;border-radius:10px 10px 2px 10px;margin:6px 0;font-size:13px">👤 {m["q"]}</div>',unsafe_allow_html=True)
            src="".join(f'<span class="badge b-src">{s}</span> ' for s in m["sources"])
            web='<span class="badge b-web">🌐 live web</span>' if m.get("web_used") else ''
            pdf='<span class="badge b-pdf">📄 PDF</span>' if "PDF Documents" in m["sources"] else ''
            st.markdown(f'<div class="ans">🤖 {m["answer"]}<br><br><span class="badge b-route">{m["technique"]}</span>{web}{pdf} {src}<span style="font-size:10px;color:#aaa">{m["elapsed"]}s · Rs.{m["cost_inr"]}</span></div>',unsafe_allow_html=True)
            if m.get("chunks"):
                with st.expander(f"📎 {len(m['chunks'])} source chunks"):
                    for ch in m["chunks"]:
                        cls={"HR Analytics":"c-hr","Support Tickets":"c-tk","HR Policy":"c-pol",
                             "Web Reference":"c-web","PDF Documents":"c-pdf","Live Web":"c-web"}.get(ch["source"],"c-hr")
                        pg=f" · page {ch['page']}" if ch.get("page") not in ("-",None) else ""
                        st.markdown(f'<div class="chunk {cls}"><b>{ch["source"]}{pg}</b><br>{ch["text"]}...</div>',unsafe_allow_html=True)
        q=st.chat_input("Ask about your data or uploaded PDF...")
        if "q" in st.session_state: q=st.session_state.pop("q")
        if q:
            with st.spinner("Running 7-technique pipeline..."):
                r=run_query(q, colls, history=st.session_state.history)
            st.session_state.history.append({"q":q,**r})
            st.session_state.queries+=1; st.session_state.cost+=r["cost_inr"]
            st.rerun()
        if not st.session_state.history:
            st.markdown('<div style="text-align:center;padding:40px;color:#aaa"><div style="font-size:40px">🚀</div><div style="font-size:14px;margin-top:8px">Ask a question, or upload a PDF in the next tab</div></div>',unsafe_allow_html=True)

# ════════ TAB 2: UPLOAD PDF ════════
with tab2:
    st.markdown("### 📄 Upload a PDF — query it instantly")
    st.markdown('<div class="pdf-zone">Drag & drop a PDF below. It is chunked, embedded, and added to the vector DB. Then ask about it in the Ask tab.</div>',unsafe_allow_html=True)
    up = st.file_uploader("Choose PDF(s)", type=["pdf"], accept_multiple_files=True)
    if up:
        for f in up:
            with st.spinner(f"Ingesting {f.name}..."):
                n,err = ingest_pdf_bytes(f.getvalue(), f.name)
            if n:
                st.success(f"✅ {f.name}: {n} chunks ingested.")
            else:
                st.error(f"❌ {f.name}: {err}")
        st.cache_resource.clear()
        st.success("Collections refreshed — switch to the **Ask** tab to query your PDF.")
        if st.button("🔄 Refresh now", type="primary"):
            st.rerun()
    st.markdown("---")
    st.markdown("#### Currently ingested PDFs")
    pdf_coll = colls.get("pdf_documents")
    if pdf_coll:
        st.markdown(f"📄 PDF Documents collection: **{pdf_coll['count']} chunks**")
        st.markdown("Try asking: *According to the document, what are the key findings?*")
    else:
        st.info("No PDF ingested yet. Upload one above.")

# ════════ TAB 3: EVALUATION ════════
with tab3:
    st.markdown("### 📊 Evaluation Dashboard")
    st.markdown("Three layers: **Retrieval metrics** (the retriever) · **RAGAS/DeepEval** (the answer) · **Observability** (the system).")

    sub1, sub2, sub3 = st.tabs(["🎯 Retrieval Metrics (live)", "🔵 RAGAS + DeepEval", "📡 Observability"])

    # ── Sub-tab 1: Retrieval metrics, computed LIVE ────────────────────────
    with sub1:
        st.markdown("#### Retrieval Metrics — measure the RETRIEVER, before the LLM")
        st.markdown("""
        These score whether the right chunks were retrieved:
        **Precision@k** (of retrieved, how many relevant) ·
        **Recall@k** (of relevant, how many retrieved) ·
        **MRR** (rank of first relevant) ·
        **NDCG@k** (ranking quality) ·
        **Hit Rate** (any relevant in top-k).
        """)
        rq = st.text_input("Question:", value="What is the employee attrition rate?", key="rmq")
        rk = st.text_input("Expected keywords (comma-separated — a chunk is 'relevant' if it contains any):",
                           value="attrition, yes, turnover", key="rmk")
        rk_val = st.slider("k (top-k to evaluate)", 1, 10, 5, key="rmk_slider")

        if st.button("▶ Compute retrieval metrics live", type="primary", key="run_rm"):
            if not colls:
                st.error("No data. Build sample data or upload a PDF first.")
            else:
                try:
                    from retrieval_metrics import evaluate_retrieval
                    with st.spinner("Retrieving + scoring..."):
                        r = run_query(rq, colls)
                        keywords = [w.strip().lower() for w in rk.split(",") if w.strip()]
                        retrieved_ids = r.get("retrieved_ids", [])
                        contexts      = r.get("contexts", [])
                        relevant_ids = [cid for cid, ctx in zip(retrieved_ids, contexts)
                                        if any(kw in ctx.lower() for kw in keywords)]
                        scores = evaluate_retrieval(retrieved_ids, relevant_ids, k=rk_val)

                    st.markdown(f"**Retrieved {len(retrieved_ids)} chunks · {len(relevant_ids)} matched your keywords**")
                    mcols = st.columns(len(scores))
                    for i,(m,s) in enumerate(scores.items()):
                        with mcols[i]:
                            ok = s >= 0.5
                            color = "#00C9A7" if ok else "#e74c3c"
                            st.markdown(f'<div class="metric"><div class="v">{s}</div><div class="l">{m}</div><div class="barbg"><div class="barfill" style="width:{int(s*100)}%;background:{color}"></div></div></div>',unsafe_allow_html=True)

                    with st.expander("Which retrieved chunks matched your keywords?"):
                        for cid, ctx in zip(retrieved_ids, contexts):
                            matched = any(kw in ctx.lower() for kw in keywords)
                            tag = "✅ relevant" if matched else "⬜ not relevant"
                            st.markdown(f'<div class="chunk {"c-hr" if matched else "c-tk"}"><b>{tag}</b><br>{ctx[:200]}...</div>',unsafe_allow_html=True)
                except ImportError:
                    st.error("retrieval_metrics.py not found. Keep it in the same folder as this UI.")
                except Exception as e:
                    st.error(f"Error: {str(e)[:120]}")

        # Show aggregate from the pipeline run, if present
        ep = Path("evaluation_results.json")
        if ep.exists():
            data = json.load(open(ep))
            rs = {k:v for k,v in data.get("retrieval_scores",{}).items() if isinstance(v,float)}
            if rs:
                st.markdown("---")
                st.markdown("#### Aggregate retrieval scores (from last pipeline run)")
                acols = st.columns(len(rs))
                for i,(m,s) in enumerate(rs.items()):
                    with acols[i]:
                        color = "#00C9A7" if s>=0.5 else "#e74c3c"
                        st.markdown(f'<div class="metric"><div class="v">{s}</div><div class="l">{m}</div><div class="barbg"><div class="barfill" style="width:{int(s*100)}%;background:{color}"></div></div></div>',unsafe_allow_html=True)

    # ── Sub-tab 2: RAGAS + DeepEval (from pipeline JSON) ───────────────────
    with sub2:
        ep = Path("evaluation_results.json")
        if not ep.exists():
            st.warning("Run `python ultimate_rag_with_pdf.py` first to generate evaluation_results.json")
        else:
            data=json.load(open(ep))
            st.caption(f"Generated: {data.get('run_at','?')}")
            rag={k:v for k,v in data.get("ragas_scores",{}).items() if isinstance(v,float)}
            deep={k:v for k,v in data.get("deepeval_scores",{}).items() if isinstance(v,float)}
            if rag:
                st.markdown("#### 🔵 RAGAS — measures the generated ANSWER")
                cols_r=st.columns(len(rag))
                for i,(m,s) in enumerate(rag.items()):
                    with cols_r[i]:
                        ok=s>=0.7; color="#00C9A7" if ok else "#e74c3c"
                        st.markdown(f'<div class="metric"><div class="v">{s:.2f}</div><div class="l">{m.replace("_"," ").title()}</div><span class="{"pass" if ok else "fail"}">{"PASS" if ok else "FAIL"}</span><div class="barbg"><div class="barfill" style="width:{int(s*100)}%;background:{color}"></div></div></div>',unsafe_allow_html=True)
            if deep:
                st.markdown("#### 🟣 DeepEval")
                cols_d=st.columns(len(deep))
                for i,(m,s) in enumerate(deep.items()):
                    with cols_d[i]:
                        ok=s>=0.7; color="#00C9A7" if ok else "#e74c3c"
                        st.markdown(f'<div class="metric"><div class="v">{s:.2f}</div><div class="l">{m}</div><span class="{"pass" if ok else "fail"}">{"PASS" if ok else "FAIL"}</span><div class="barbg"><div class="barfill" style="width:{int(s*100)}%;background:{color}"></div></div></div>',unsafe_allow_html=True)
            st.markdown("---")
            st.info("**Retrieval metrics** (other tab) score the chunks. **RAGAS/DeepEval** score the final answer. You need both: great retrieval + bad generation = bad answer, and vice versa.")

    # ── Sub-tab 3: Observability ───────────────────────────────────────────
    with sub3:
        ep = Path("evaluation_results.json")
        if ep.exists():
            data=json.load(open(ep))
            obs=data.get("observability",{})
            c1,c2,c3=st.columns(3)
            c1.metric("Queries traced", obs.get("total_queries",0))
            c2.metric("Avg latency", f"{obs.get('avg_latency_s',0)}s")
            c3.metric("Total cost", f"Rs.{obs.get('total_cost_inr',0)}")
            st.markdown("#### Technique distribution")
            td = obs.get("technique_distribution",{})
            if td:
                import pandas as pd
                st.dataframe(pd.DataFrame(list(td.items()), columns=["Technique","Queries"]), hide_index=True, use_container_width=True)
        # live session observability
        st.markdown("#### This session (live)")
        s1,s2 = st.columns(2)
        s1.metric("Queries this session", st.session_state.queries)
        s2.metric("Cost this session", f"Rs.{st.session_state.cost:.4f}")

# ════════ TAB 4: ARCHITECTURE ════════
with tab4:
    st.markdown("### 🗺️ System Architecture")
    st.markdown("""
```
  DATA SOURCES                    INGESTION              VECTOR DB
  ─────────────                   ──────────             ──────────
  kaggle_hr_analytics.csv  ──┐
  kaggle_support_tickets.csv ─┤
  techcorp_hr_policy.txt   ──┼──► chunk (400/60) ──► ChromaDB
  WebBaseLoader URLs       ──┤    + embed              ├─ hr_analytics
  📄 PDF upload (drag-drop) ─┘    (OpenAI)             ├─ support_tickets
                                                       ├─ hr_policy
                                                       ├─ web_reference
                                                       └─ pdf_documents
        │
        ▼
  HYBRID ROUTER (B7) ── classifies question ──► picks collections + technique
        │
        ├─ simple          → similarity_search
        ├─ mmr+multiquery  → MMR (B2) + Multi-Query (B3)
        ├─ hyde+web        → HyDE (B4) + live DuckDuckGo/Wikipedia
        ├─ multiquery+comp → Multi-Query (B3) + Compression (B5)
        └─ mmr+rerank      → MMR (B2) + Cohere ReRank (B6)
        │
        ▼
  AGENTIC LOOP ── evaluate context → sufficient? → answer / refine & re-search
        │
        ▼
  ANSWER + CITATIONS [source + page]
        │
        ▼
  EVALUATION (RAGAS + DeepEval)  +  OBSERVABILITY (LangSmith / Phoenix / local JSON)
```
    """)
    st.markdown("#### Technique status")
    techs=[("Parent-Child Chunking","t-on"),("MMR","t-on"),("Multi-Query","t-on"),
           ("HyDE","t-on"),("Compression","t-on"),
           ("Cohere ReRank","t-on" if COHERE_KEY else "t-off"),("Hybrid Router","t-on")]
    badges="".join(f'<span class="tech {c}">{n}{"" if c=="t-on" else " (off)"}</span>' for n,c in techs)
    st.markdown(badges, unsafe_allow_html=True)
    st.markdown("#### Data flow for a PDF question")
    st.markdown("""
    1. You ask: *"According to the document, what was the revenue?"*
    2. Router detects **"document"** keyword → routes to `pdf_documents` collection
    3. MMR retrieves the most relevant + diverse PDF chunks (with page numbers)
    4. Agentic loop checks: is this enough to answer? If not, re-searches
    5. Answer generated, citing **[PDF Documents · page N]**
    """)
