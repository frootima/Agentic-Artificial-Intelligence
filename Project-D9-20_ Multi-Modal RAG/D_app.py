"""
app.py — Multimodal RAG: Streamlit UI
======================================
Run: streamlit run app.py

4 tabs:
  1. Ingest   — folder/zip/file upload for all 15 file types
  2. Ask      — unified cross-modal Q&A with source attribution
  3. Evaluate — 5-layer evaluation dashboard (live + from report)
  4. Overview — system architecture + file type status
"""
import os, sys, json, time, warnings, tempfile
from pathlib import Path

warnings.filterwarnings("ignore")
try:
    import certifi
    os.environ.setdefault("SSL_CERT_FILE", certifi.where())
    os.environ.setdefault("REQUESTS_CA_BUNDLE", certifi.where())
except Exception: pass

try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (folder/".env").exists(): load_dotenv(folder/".env"); break
except Exception: pass

import streamlit as st

st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Sora:wght@400;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');
html,body,[class*="css"]{font-family:'Sora',sans-serif}
.hero{background:linear-gradient(135deg,#080F1E,#0d1f3c);padding:18px 24px;border-radius:10px;border-left:5px solid #9B59B6;margin-bottom:16px}
.hero h1{color:#fff;font-size:20px;font-weight:800;margin:0}
.hero p{color:#00C9A7;font-size:11px;margin:3px 0 0}
.type-badge{display:inline-block;padding:3px 9px;border-radius:10px;font-size:10px;font-weight:700;margin:2px}
.t-pdf{background:#fdecea;color:#c0392b}
.t-image{background:#e8f5e9;color:#1b5e20}
.t-audio{background:#e3f2fd;color:#0d47a1}
.t-video{background:#fff8e1;color:#e65100}
.t-code{background:#f3e5f5;color:#4a148c}
.t-data{background:#e0f7fa;color:#006064}
.t-web{background:#fce4ec;color:#880e4f}
.chunk-card{background:#fff;border-left:4px solid #9B59B6;padding:10px 14px;border-radius:4px;margin:5px 0;font-size:12px;font-family:'JetBrains Mono',monospace}
.conf-bar-bg{background:#eee;border-radius:3px;height:5px;margin-top:4px}
.conf-bar{height:5px;border-radius:3px;background:#00C9A7}
.metric-block{background:#080F1E;border-radius:8px;padding:12px;text-align:center;margin:4px 0}
.metric-block .val{font-size:24px;font-weight:800;color:#F5A623}
.metric-block .lbl{font-size:10px;color:#8BA4C8;margin-top:2px}
.pass{background:#d5f5e3;color:#1e8449;font-size:10px;font-weight:700;padding:2px 7px;border-radius:10px}
.fail{background:#fadbd8;color:#922b21;font-size:10px;font-weight:700;padding:2px 7px;border-radius:10px}
.na{background:#f0f0f0;color:#888;font-size:10px;font-weight:700;padding:2px 7px;border-radius:10px}
.quality-path-fast{background:#e8f5e9;color:#1b5e20;font-size:10px;font-weight:700;padding:2px 8px;border-radius:10px}
.quality-path-standard{background:#fff8e1;color:#e65100;font-size:10px;font-weight:700;padding:2px 8px;border-radius:10px}
.quality-path-recovery{background:#fdecea;color:#c0392b;font-size:10px;font-weight:700;padding:2px 8px;border-radius:10px}
</style>
""", unsafe_allow_html=True)

API_KEY = os.environ.get("OPENAI_API_KEY","")

if not API_KEY:
    st.error("OPENAI_API_KEY not found. Add it to your .env file.")
    st.stop()

# ── Lazy imports (don't crash if optional libs missing) ───────────────────
try:
    from ingest import (ingest_bytes, ingest_folder, ingest_zip,
                        get_weaviate_client, ensure_weaviate_schema,
                        get_chroma, save_report)
    from retrieval import query as rag_query, RetrievalResult
    from evaluation import (evaluate_full, result_to_dict, print_report,
                             layer4_multimodal, layer5_cross_modal)
    IMPORTS_OK = True
except ImportError as e:
    st.error(f"Missing module: {e}. Run: pip install -r requirements_multimodal.txt")
    IMPORTS_OK = False

# ── Session state ──────────────────────────────────────────────────────────
for k,v in [("history",[]),("queries",0),("cost",0.0),
             ("ingested_files",[]),("total_chunks",0)]:
    if k not in st.session_state: st.session_state[k] = v

# ── HERO ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero">
<h1>🧠 Multimodal Advanced RAG — Universal Knowledge Base</h1>
<p>PDF · Images · Audio · Video · GIF · Email · HTML · JSON · YAML · XML · Logs · Code · PPTX · Excel · DB dumps
 · Adaptive quality recovery · 5-layer evaluation · Cross-modal consistency</p>
</div>
""", unsafe_allow_html=True)

if not IMPORTS_OK:
    st.stop()

tab1, tab2, tab3, tab4 = st.tabs([
    "📂 Ingest", "💬 Ask", "📊 Evaluate", "🗺️ Overview"])


# ════════ TAB 1: INGEST ════════
with tab1:
    st.markdown("### 📂 Ingest Files into the Knowledge Base")
    st.markdown("Upload any file type. The system automatically routes it to the right extractor with adaptive quality recovery.")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Option A: Upload files")
        uploaded = st.file_uploader(
            "Drag and drop any files (all 15 types supported)",
            accept_multiple_files=True,
            type=["pdf","jpg","jpeg","png","gif","mp3","wav","mp4","avi",
                  "eml","html","htm","json","yaml","yml","xml","log","txt",
                  "py","js","ts","java","cpp","pptx","xlsx","csv","xls",
                  "db","sqlite","sql","go","rs","rb"])

        if uploaded:
            wc = get_weaviate_client()
            if wc: ensure_weaviate_schema(wc)

            results = []
            prog = st.progress(0.0)
            for i, f in enumerate(uploaded):
                with st.spinner(f"Ingesting {f.name}..."):
                    r = ingest_bytes(f.getvalue(), f.name, wc)
                    results.append(r)
                    st.session_state.ingested_files.append(r)
                    st.session_state.total_chunks += r.get("chunks",0)
                prog.progress((i+1)/len(uploaded))
            prog.empty()

            for r in results:
                status = "✅" if r["status"]=="success" else "⚠️"
                chunks = r.get("chunks",0)
                conf   = r.get("avg_confidence",0)
                qual   = r.get("avg_quality",0)
                paths  = r.get("quality_paths",["?"])
                path_html = " ".join(
                    f'<span class="quality-path-{p.lower()}">{p}</span>'
                    for p in paths)
                st.markdown(
                    f"{status} **{r.get('original_filename', Path(r['file']).name)}** "
                    f"— {chunks} chunks | conf={conf:.2f} | qual={qual:.2f} | {path_html}",
                    unsafe_allow_html=True)

    with col2:
        st.markdown("#### Option B: Folder or Zip path")
        mode = st.radio("Mode", ["Folder path", "Zip archive path"], horizontal=True)
        path_input = st.text_input(
            "Path" if mode=="Folder path" else "Zip path",
            placeholder="C:\\Users\\sowmy\\Documents\\knowledge_base")
        if st.button("▶ Ingest", type="primary", key="ingest_path"):
            if path_input and Path(path_input).exists():
                wc = get_weaviate_client()
                if wc: ensure_weaviate_schema(wc)
                with st.spinner(f"Ingesting {mode.lower()}..."):
                    if mode == "Folder path":
                        results = ingest_folder(path_input, wc)
                    else:
                        results = ingest_zip(path_input, wc)
                report = save_report(results)
                st.success(f"✅ {report['successful']}/{report['total_files']} files | "
                           f"{report['total_chunks']} chunks")
                st.json(report["by_file_type"])
            else:
                st.error("Path not found.")

    st.markdown("---")
    st.markdown("#### Knowledge Base Status")
    col3, col4, col5 = st.columns(3)
    col3.metric("Files ingested", len(st.session_state.ingested_files))
    col4.metric("Total chunks", st.session_state.total_chunks)
    try:
        wc = get_weaviate_client()
        if wc:
            cnt = wc.query.aggregate("UnifiedKb").with_meta_count().do()
            count = cnt["data"]["Aggregate"]["UnifiedKb"][0]["meta"]["count"]
            col5.metric("Weaviate chunks", count)
        else:
            col = get_chroma()
            col5.metric("ChromaDB chunks", col.count() if col else 0)
    except Exception:
        col5.metric("DB chunks", "—")


# ════════ TAB 2: ASK ════════
with tab2:
    cmain, cside = st.columns([2.2, 0.8])

    with cside:
        st.markdown("#### Session")
        st.markdown(f'<div class="metric-block"><div class="val">{st.session_state.queries}</div><div class="lbl">Queries</div></div>', unsafe_allow_html=True)
        st.markdown(f'<div class="metric-block"><div class="val">Rs.{st.session_state.cost:.4f}</div><div class="lbl">Cost</div></div>', unsafe_allow_html=True)

        st.markdown("#### Try")
        examples = [
            "What are the key findings from all documents?",
            "Show me what the images contain",
            "Summarise the audio/video transcripts",
            "What errors appear in the log files?",
            "What functions are defined in the source code?",
            "What does the Excel data show?",
            "Find anything about attrition or employee data",
        ]
        for ex in examples:
            if st.button(ex[:34], key="ex_"+ex[:8], use_container_width=True):
                st.session_state["ask_q"] = ex

        if st.button("🗑 Clear", use_container_width=True):
            st.session_state.history = []
            st.session_state.queries = 0
            st.session_state.cost    = 0.0
            st.rerun()

    with cmain:
        FILE_TYPE_COLORS = {
            "pdf":"t-pdf","image":"t-image","audio":"t-audio","video":"t-video",
            "gif":"t-image","email":"t-web","html":"t-web","json":"t-data",
            "yaml":"t-data","xml":"t-data","log":"t-code","code":"t-code",
            "pptx":"t-pdf","excel":"t-data","database":"t-data",
        }

        for msg in st.session_state.history:
            st.markdown(
                f'<div style="background:#080F1E;color:#fff;padding:9px 14px;border-radius:10px 10px 2px 10px;margin:6px 0;font-size:13px">👤 {msg["question"]}</div>',
                unsafe_allow_html=True)

            badges = "".join(
                f'<span class="type-badge {FILE_TYPE_COLORS.get(s,"t-data")}">{s}</span>'
                for s in msg.get("sources_types",[]))
            cross = '<span class="type-badge t-image">🎨 cross-modal</span>' if msg.get("cross_modal") else ""
            web   = '<span class="type-badge t-web">🌐 live web</span>' if msg.get("web_used") else ""

            st.markdown(
                f'<div style="background:#fff;border:2px solid #080F1E;border-radius:8px;padding:14px;margin:8px 0">'
                f'🤖 {msg["answer"]}<br><br>{badges}{cross}{web}'
                f'<span style="font-size:10px;color:#aaa;margin-left:8px">'
                f'{msg.get("technique","")} · {msg.get("elapsed",0)}s · Rs.{msg.get("cost_inr",0)}</span>'
                f'</div>',
                unsafe_allow_html=True)

            if msg.get("sources"):
                with st.expander(f"📎 {len(msg['sources'])} source chunks"):
                    for ch in msg["sources"][:5]:
                        cls = FILE_TYPE_COLORS.get(ch.file_type,"t-data")
                        conf = ch.confidence
                        st.markdown(
                            f'<div class="chunk-card"><span class="type-badge {cls}">{ch.file_type}</span> '
                            f'<b>{Path(ch.source_path).name}</b> | score={ch.score:.3f}<br>'
                            f'{ch.text[:200]}...'
                            f'<div class="conf-bar-bg"><div class="conf-bar" style="width:{int(conf*100)}%"></div></div>'
                            f'</div>',
                            unsafe_allow_html=True)

        question = st.chat_input("Ask about any of your ingested files...")
        if "ask_q" in st.session_state:
            question = st.session_state.pop("ask_q")

        if question:
            with st.spinner("Running cross-modal RAG pipeline..."):
                result = rag_query(question, k=5)

            sources_types = list({s.file_type for s in result.sources})
            st.session_state.history.append({
                "question":    question,
                "answer":      result.answer,
                "sources":     result.sources,
                "sources_types": sources_types,
                "technique":   result.technique,
                "cross_modal": result.cross_modal,
                "web_used":    result.web_used,
                "elapsed":     result.latency_s,
                "cost_inr":    result.cost_inr,
            })
            st.session_state.queries += 1
            st.session_state.cost    += result.cost_inr
            st.rerun()

        if not st.session_state.history:
            st.markdown("""
<div style="text-align:center;padding:50px;color:#aaa">
<div style="font-size:42px">🧠</div>
<div style="font-size:14px;margin-top:10px;color:#555">Ingest files first, then ask anything</div>
<div style="font-size:11px;margin-top:4px">Finds answers across PDF, images, audio, video, code, and more</div>
</div>""", unsafe_allow_html=True)


# ════════ TAB 3: EVALUATE ════════
with tab3:
    st.markdown("### 📊 5-Layer Evaluation Dashboard")
    st.markdown("""
    **Layer 1** — Retrieval metrics (precision, recall, MRR, NDCG) · **no API needed**
    **Layer 2** — RAGAS (faithfulness, relevancy, precision) · **LLM judge**
    **Layer 3** — DeepEval (hallucination, recall, G-Eval) · **LLM judge**
    **Layer 4** — Multimodal quality (OCR confidence, ASR WER, image clarity) · **no API**
    **Layer 5** — Cross-modal consistency (same topic in different file types) · **embedding**
    """)

    eval_sub1, eval_sub2 = st.tabs(["⚡ Live Evaluation", "📂 From Report File"])

    with eval_sub1:
        if not st.session_state.history:
            st.info("Ask a question in the Ask tab first, then evaluate it here.")
        else:
            st.markdown("#### Evaluate last query")
            last = st.session_state.history[-1]
            st.markdown(f"**Q:** {last['question']}")
            st.markdown(f"**A:** {last['answer'][:200]}...")

            gt = st.text_input("Ground truth (optional — improves answer_correctness score):",
                               placeholder="The expected correct answer...")
            kw = st.text_input("Relevance keywords (comma-separated — marks a chunk as relevant if it contains any):",
                               placeholder="attrition, employee, Sales...")

            if st.button("▶ Run Full 5-Layer Evaluation", type="primary"):
                with st.spinner("Running all 5 evaluation layers..."):
                    chunks  = last.get("sources", [])
                    kw_list = [w.strip().lower() for w in kw.split(",") if w.strip()]
                    rel_ids = ([f"{c.source_path}_{c.chunk_index}" for c in chunks
                                if any(k in c.text.lower() for k in kw_list)]
                               if kw_list else [])
                    r = evaluate_full(
                        question=last["question"], answer=last["answer"],
                        chunks=chunks, ground_truth=gt, relevant_ids=rel_ids)
                    d = result_to_dict(r)

                # Layer 1
                st.markdown("#### Layer 1 — Retrieval Metrics")
                l1_cols = st.columns(5)
                l1 = d["layer1_retrieval"]
                for i,(m,v) in enumerate(l1.items()):
                    with l1_cols[i]:
                        st.markdown(f'<div class="metric-block"><div class="val">{v if v else "—"}</div><div class="lbl">{m}</div></div>', unsafe_allow_html=True)

                # Layer 2
                st.markdown("#### Layer 2 — RAGAS")
                l2 = d["layer2_ragas"]
                l2_cols = st.columns(4)
                for i,(m,v) in enumerate(l2.items()):
                    with l2_cols[i]:
                        ok = v>=0.7 if v else False
                        st.markdown(f'<div class="metric-block"><div class="val">{v:.2f if isinstance(v,float) else "—"}</div><div class="lbl">{m.replace("_"," ").title()}</div><span class="{"pass" if ok else "fail"}">{"PASS" if ok else "FAIL"}</span></div>', unsafe_allow_html=True)

                # Layer 3
                st.markdown("#### Layer 3 — DeepEval")
                l3 = d["layer3_deepeval"]
                if "_note" in l3:
                    st.info(l3["_note"])
                else:
                    l3_cols = st.columns(3)
                    for i,(m,v) in enumerate(l3.items()):
                        with l3_cols[i]:
                            ok = v>=0.7 if isinstance(v,float) else False
                            st.markdown(f'<div class="metric-block"><div class="val">{v:.2f if isinstance(v,float) else "—"}</div><div class="lbl">{m}</div></div>', unsafe_allow_html=True)

                # Layer 4
                st.markdown("#### Layer 4 — Multimodal Quality")
                l4 = d["layer4_multimodal"]
                l4_present = {k:v for k,v in l4.items() if isinstance(v,float) and v>=0}
                if l4_present:
                    l4_cols = st.columns(min(4,len(l4_present)))
                    for i,(m,v) in enumerate(l4_present.items()):
                        with l4_cols[i%4]:
                            st.markdown(f'<div class="metric-block"><div class="val">{v:.2f}</div><div class="lbl">{m.replace("_"," ")}</div></div>', unsafe_allow_html=True)
                else:
                    st.info("No media files in retrieved chunks — Layer 4 metrics N/A")

                # Layer 5
                st.markdown("#### Layer 5 — Cross-Modal Consistency")
                l5 = d["layer5_cross_modal"]
                if l5.get("consistency_score",-1) >= 0:
                    score = l5["consistency_score"]
                    ok    = score >= 0.6
                    st.markdown(
                        f'<div class="metric-block" style="max-width:200px">'
                        f'<div class="val">{score:.3f}</div>'
                        f'<div class="lbl">Consistency Score</div>'
                        f'<span class="{"pass" if ok else "fail"}">{"CONSISTENT" if ok else "INCONSISTENT"}</span>'
                        f'</div>', unsafe_allow_html=True)
                    if l5.get("contradictions"):
                        st.warning("⚠️ Potential contradictions detected:")
                        for c in l5["contradictions"]:
                            st.markdown(f"- {c}")
                else:
                    st.info(l5.get("_note","Cross-modal check N/A"))

    with eval_sub2:
        ep = Path("ingestion_report.json")
        if ep.exists():
            with open(ep) as f: report = json.load(f)
            st.success(f"Report: {ep} | {report.get('total_files',0)} files | {report.get('total_chunks',0)} chunks")
            import pandas as pd
            rows = []
            for r in report.get("files",[]):
                if r.get("status")=="success":
                    rows.append({
                        "File": Path(r["file"]).name,
                        "Type": r.get("file_type","?"),
                        "Chunks": r.get("chunks",0),
                        "Confidence": r.get("avg_confidence",0),
                        "Quality": r.get("avg_quality",0),
                        "Path": ", ".join(r.get("quality_paths",[])),
                        "Time(s)": r.get("elapsed_s",0),
                    })
            if rows:
                st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No ingestion_report.json found. Ingest files first.")


# ════════ TAB 4: OVERVIEW ════════
with tab4:
    st.markdown("### 🗺️ System Architecture")
    st.markdown("""
```
  INPUT SOURCES            EXTRACTORS (Adaptive)         VECTOR DB
  ─────────────            ──────────────────────         ─────────
  Folder scan   ─────────→ PDF      (pdfplumber+OCR)  ─→
  Zip archive   ─────────→ Image    (OpenCV+Tesseract+GPT-4o) ─→  Weaviate
  Upload (UI)   ─────────→ Audio    (noisereduce+Whisper) ─→    unified_kb
                           Video    (ffmpeg+Whisper+GPT-4o) ─→  media_kb
                           GIF      (PIL frames+GPT-4o) ─→      (ChromaDB
                           Email    (stdlib+attachments) ─→      fallback)
                           HTML     (BeautifulSoup)    ─→
                           JSON/YAML/XML (parse+flatten) ─→
                           Logs     (regex+windows)   ─→
                           Code     (AST+line-window)  ─→
                           PPTX     (python-pptx+GPT-4o) ─→
                           Excel    (pandas+stats)    ─→
                           DB dumps (sqlite3+sqlparse) ─→
                                    ↓
                    QUALITY ROUTING
                    FAST(≥0.8) → direct embed
                    STANDARD(0.5-0.8) → preprocess
                    RECOVERY(<0.5) → denoise+upscale+multi-model
                                    ↓
              QUERY → Hybrid Router → Semantic + CLIP + Type-boost
                     → Agentic loop → Cohere ReRank → GPT-4o answer
                                    ↓
  EVALUATION (5 layers)
  Layer 1: precision@k, recall@k, MRR, NDCG, hit_rate
  Layer 2: RAGAS — faithfulness, answer_relevancy, context_precision
  Layer 3: DeepEval — hallucination, relevancy, contextual_recall, GEval
  Layer 4: OCR confidence, ASR WER, image clarity, GIF coverage
  Layer 5: Cross-modal consistency — cosine sim across file types
```
    """)

    st.markdown("#### File Type Support (15 types)")
    types_info = [
        ("PDF","pdfplumber + pytesseract OCR + GPT-4o figures","t-pdf"),
        ("Images","OpenCV + PIL + Tesseract + GPT-4o vision + CLIP","t-image"),
        ("Audio","noisereduce + Whisper local/API + confidence","t-audio"),
        ("Video","ffmpeg keyframes + Whisper audio + GPT-4o","t-video"),
        ("GIF","PIL frames + dedup + GPT-4o sequence narrative","t-image"),
        ("Email","stdlib email + attachment recursion","t-web"),
        ("HTML","BeautifulSoup + alt-text","t-web"),
        ("JSON","recursive flatten + semantic chunking","t-data"),
        ("YAML","PyYAML + same as JSON","t-data"),
        ("XML","lxml element extraction","t-data"),
        ("Logs","regex pattern + time window chunking","t-code"),
        ("Code","AST (Python) + line window fallback","t-code"),
        ("PPTX","python-pptx + speaker notes + GPT-4o slides","t-pdf"),
        ("Excel","pandas schema + stats + row chunks","t-data"),
        ("DB dumps","sqlite3 direct + sqlparse for SQL files","t-data"),
    ]
    badges = "".join(
        f'<span class="type-badge {cls}">🔧 {name}: {tool}</span><br>'
        for name, tool, cls in types_info)
    st.markdown(badges, unsafe_allow_html=True)

    st.markdown("#### Run Commands")
    st.code("""# Ingest a folder
python ingest.py --folder "C:/Users/sowmy/Documents/knowledge_base"

# Ingest a zip archive
python ingest.py --zip "C:/Users/sowmy/Downloads/all_files.zip"

# Ingest single file
python ingest.py --file "C:/Users/sowmy/Desktop/report.pdf"

# Launch the UI
streamlit run app.py""", language="bash")
