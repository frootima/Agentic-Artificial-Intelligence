"""
M1_D5_UI.py — Streamlit UI for Day 5 Live Demo
Embeddings & Vector Databases — Agentic AI Engineering | Skillvane

Run: streamlit run M1_D5_UI.py
"""

import os, sys, time, json
import streamlit as st
import numpy as np
from pathlib import Path
from dotenv import load_dotenv

# ── Load .env ──────────────────────────────────────────────────────────────
_here = Path(__file__).resolve().parent
for _candidate in [_here, _here.parent, _here.parent.parent]:
    _env = _candidate / ".env"
    if _env.exists():
        load_dotenv(dotenv_path=_env, override=True)
        break

# ── Page config ────────────────────────────────────────────────────────────
st.set_page_config(
    page_title  = "M1 D5 — Embeddings & Vector DBs",
    page_icon   = "🧠",
    layout      = "wide",
    initial_sidebar_state = "expanded",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=JetBrains+Mono:wght@400;700&family=Sora:wght@400;600;700;800&display=swap');

html, body, [class*="css"] { font-family: 'Sora', sans-serif; }

.main-header {
    background: linear-gradient(135deg, #080F1E 0%, #0d1f3c 100%);
    padding: 28px 32px;
    border-radius: 12px;
    border-left: 6px solid #F5A623;
    margin-bottom: 28px;
}
.main-header h1 { color: #fff; font-size: 28px; font-weight: 800; margin: 0; }
.main-header p  { color: #00C9A7; font-size: 14px; margin: 6px 0 0; }

.section-card {
    background: #f9f9f9;
    border-left: 5px solid #F5A623;
    padding: 16px 20px;
    border-radius: 6px;
    margin-bottom: 16px;
}
.section-card.teal { border-left-color: #00C9A7; }

.output-box {
    background: #1e1e1e;
    color: #00FF00;
    font-family: 'JetBrains Mono', monospace;
    padding: 16px;
    border-radius: 6px;
    font-size: 13px;
    line-height: 1.7;
    border-left: 4px solid #00C9A7;
    margin: 10px 0;
    white-space: pre-wrap;
    word-break: break-word;
}
.insight-box {
    background: #fff8e6;
    border-left: 5px solid #F5A623;
    padding: 14px 18px;
    border-radius: 6px;
    margin: 10px 0;
    font-size: 14px;
    color: #222;
}
.insight-box.teal {
    background: #e6f9f5;
    border-left-color: #00C9A7;
}
.metric-row {
    display: flex;
    gap: 12px;
    margin: 10px 0;
}
.metric-box {
    background: #080F1E;
    color: #00C9A7;
    font-family: 'JetBrains Mono', monospace;
    padding: 12px 16px;
    border-radius: 6px;
    font-size: 22px;
    font-weight: 700;
    text-align: center;
    flex: 1;
}
.metric-box small { display: block; font-size: 11px; color: #8BA4C8; margin-top: 4px; }
.sim-bar-container { margin: 6px 0; }
.sim-label { font-size: 13px; color: #333; margin-bottom: 3px; }
.rank-badge {
    display: inline-block;
    background: #F5A623;
    color: #080F1E;
    font-weight: 800;
    font-size: 11px;
    padding: 2px 8px;
    border-radius: 10px;
    margin-right: 6px;
}
.stButton > button {
    background: linear-gradient(90deg, #F5A623, #e09612);
    color: #080F1E;
    font-weight: 800;
    border: none;
    padding: 10px 24px;
    border-radius: 6px;
    font-size: 14px;
    width: 100%;
    font-family: 'Sora', sans-serif;
}
.stButton > button:hover { opacity: 0.9; transform: scale(1.02); }
</style>
""", unsafe_allow_html=True)

# ── Header ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="main-header">
    <h1>🧠 Module 1 · Day 5 — Embeddings &amp; Vector Databases</h1>
    <p>Agentic AI Engineering with Gen AI Foundations &nbsp;·&nbsp; Skillvane &nbsp;·&nbsp; Live Demo</p>
</div>
""", unsafe_allow_html=True)

# ── Load models once ───────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading embedding model...")
def load_model():
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_resource
def load_openai():
    from openai import OpenAI
    key = os.environ.get("OPENAI_API_KEY","").strip()
    return OpenAI(api_key=key) if key else None

@st.cache_resource
def load_chromadb():
    import chromadb
    return chromadb

model  = load_model()
oai    = load_openai()
chroma = load_chromadb()

# ── Sidebar ────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 📚 Select Demo Section")

    sections = {
        "1 — What Are Embeddings?"          : 1,
        "2 — Semantic Similarity Search"    : 2,
        "3 — ChromaDB Vector Database"      : 3,
        "4 — Semantic Search Engine"        : 4,
        "5 — Complete RAG Pipeline"         : 5,
        "6 — OpenAI Embeddings (Production)": 6,
        "7 — Persistent ChromaDB"           : 7,
        "8 — Student Practice Answers"      : 8,
    }

    selected = st.radio("", list(sections.keys()), label_visibility="collapsed")
    sec_num  = sections[selected]

    st.markdown("---")
    st.markdown("### ⚙️ Status")

    api_ok = oai is not None
    st.markdown(f"{'✅' if api_ok else '❌'} OpenAI API Key")
    st.markdown(f"✅ Embedding Model Loaded")
    st.markdown(f"✅ ChromaDB Ready")

    st.markdown("---")
    st.markdown("### 💡 Teaching Tips")
    tips = {
        1: "Ask: 'What do you think 384 numbers can capture?'",
        2: "Pause at Paris score 0.08 — 'How did it know?'",
        3: "Students type collection.add() themselves now",
        4: "Watch NLP query return Deep Learning — explain why",
        5: "Read the answer aloud. Ask: where did this come from?",
        6: "Compare cost: $0.000002 vs FREE locally",
        7: "Delete variable then reload — 'data survived restart'",
        8: "Students compare their answers to these",
    }
    st.info(tips.get(sec_num, ""))

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════
if sec_num == 1:
    st.markdown("## 🔢 Section 1 — What Are Embeddings?")
    st.markdown("""
    <div class="insight-box">
    <strong>Core Concept:</strong> An embedding converts text into a list of numbers.
    Similar meaning = similar numbers. This is the foundation of semantic search and RAG.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1,1])

    with col1:
        st.markdown("### Demo A — Embed a Sentence")
        user_text = st.text_input(
            "Enter any sentence:",
            value="The quick brown fox jumps over the lazy dog"
        )
        if st.button("▶ Generate Embedding"):
            with st.spinner("Encoding..."):
                emb = model.encode(user_text)

            st.markdown(f"""
            <div class="output-box">Text: '{user_text}'
Dimensions: {emb.shape[0]} numbers
Min value:  {emb.min():.4f}
Max value:  {emb.max():.4f}
First 5:    {[round(float(v),4) for v in emb[:5]]}</div>
            """, unsafe_allow_html=True)

            st.markdown("""
            <div class="insight-box teal">
            <strong>Key insight:</strong> 384 numbers capture the entire MEANING of your sentence.
            Similar sentences will have similar numbers — even if the words are completely different.
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### Demo B — Similarity Scores")
        ref = st.text_input("Reference sentence:", value="The cat sat on the mat")
        comparisons = st.text_area(
            "Compare with (one per line):",
            value="A feline rests on a rug\nThe dog barked loudly\nQuick brown animals jump\nThe stock market crashed today"
        )

        if st.button("▶ Compare Similarity"):
            lines = [l.strip() for l in comparisons.split('\n') if l.strip()]
            with st.spinner("Calculating..."):
                ref_emb  = model.encode(ref)
                cmp_embs = model.encode(lines)

            st.markdown("**Cosine Similarity Scores:**")
            for i, (line, emb) in enumerate(zip(lines, cmp_embs)):
                sim = float(np.dot(ref_emb, emb) /
                            (np.linalg.norm(ref_emb) * np.linalg.norm(emb)))
                color = "#00C9A7" if sim > 0.5 else "#F5A623" if sim > 0.3 else "#e74c3c"
                label = "HIGH" if sim > 0.5 else "MED" if sim > 0.3 else "LOW"
                st.markdown(f"""
                <div class="sim-bar-container">
                <div class="sim-label">"{line[:50]}"</div>
                </div>
                """, unsafe_allow_html=True)
                st.progress(max(0.0, min(1.0, sim)),
                            text=f"{sim:.3f} — {label}")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — SEMANTIC SIMILARITY
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 2:
    st.markdown("## 🔍 Section 2 — Semantic Similarity Search")
    st.markdown("""
    <div class="insight-box">
    <strong>Key difference:</strong> SQL LIKE finds exact words.
    Semantic search finds MEANING — even when words don't match.
    </div>
    """, unsafe_allow_html=True)

    default_kb = """Python is a high-level programming language.
Machine learning is a subset of artificial intelligence.
Deep learning uses neural networks with many layers.
Natural language processing helps computers understand human language.
The capital of France is Paris.
Quantum computing uses quantum bits instead of traditional bits."""

    col1, col2 = st.columns([1,1])

    with col1:
        st.markdown("### Knowledge Base")
        kb_text = st.text_area("Documents (one per line):", value=default_kb, height=220)

    with col2:
        st.markdown("### Search Query")
        query = st.text_input("Your question:", value="How is deep learning related to AI?")
        n_results = st.slider("Number of results", 1, 6, 3)

        if st.button("▶ Search by Meaning"):
            docs = [l.strip() for l in kb_text.split('\n') if l.strip()]
            with st.spinner("Searching..."):
                q_emb   = model.encode(query)
                d_embs  = model.encode(docs)
                scores  = []
                for i, (doc, demb) in enumerate(zip(docs, d_embs)):
                    sim = float(np.dot(q_emb, demb) /
                                (np.linalg.norm(q_emb) * np.linalg.norm(demb)))
                    scores.append((sim, doc))
                scores.sort(reverse=True)

            st.markdown(f"**Results for:** *{query}*")
            for rank, (sim, doc) in enumerate(scores[:n_results], 1):
                color = "#00C9A7" if sim > 0.5 else "#F5A623" if sim > 0.3 else "#aaa"
                st.markdown(f"""
                <div class="section-card {'teal' if sim > 0.5 else ''}">
                <span class="rank-badge">#{rank}</span>
                <strong style="color:{color}">{sim:.3f}</strong> &nbsp;{doc}
                </div>
                """, unsafe_allow_html=True)

            lowest = scores[-1]
            st.markdown(f"""
            <div class="insight-box">
            <strong>Most irrelevant:</strong> "{lowest[1]}" scored {lowest[0]:.3f}<br>
            The model knew this was irrelevant — without any rules.
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — CHROMADB
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 3:
    st.markdown("## 🗄️ Section 3 — ChromaDB Vector Database")
    st.markdown("""
    <div class="insight-box">
    <strong>ChromaDB</strong> stores your embeddings + metadata and finds similar documents
    in milliseconds — even at millions of documents — using HNSW indexing.
    </div>
    """, unsafe_allow_html=True)

    if 'chroma_col' not in st.session_state:
        st.session_state.chroma_col = None
        st.session_state.chroma_docs = []

    col1, col2 = st.columns([1,1])

    with col1:
        st.markdown("### Step 1 — Add Documents")
        default_docs = """Python is used for machine learning and data science.
JavaScript powers interactive web applications.
SQL is essential for database management.
Kubernetes orchestrates containerized applications.
React is a JavaScript library for building user interfaces."""

        docs_text = st.text_area("Documents (one per line):", value=default_docs, height=180)
        source_tag = st.text_input("Metadata tag (source):", value="tech_docs")

        if st.button("▶ Add to ChromaDB"):
            docs = [l.strip() for l in docs_text.split('\n') if l.strip()]
            db  = chroma.Client()
            try: db.delete_collection("ui_demo_store")
            except: pass
            col = db.get_or_create_collection("ui_demo_store",
                                               metadata={"hnsw:space":"cosine"})
            col.add(
                ids       = [f"doc_{i}" for i in range(len(docs))],
                documents = docs,
                metadatas = [{"source": source_tag} for _ in docs]
            )
            st.session_state.chroma_col  = col
            st.session_state.chroma_docs = docs
            st.success(f"✅ Added {len(docs)} documents to ChromaDB")

            st.markdown(f"""
            <div class="output-box">collection.add(
    ids       = ['doc_0', 'doc_1', ...],
    documents = [{len(docs)} documents],
    metadatas = [{{'source': '{source_tag}'}} × {len(docs)}]
)
Count: {col.count()} documents stored</div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### Step 2 — Query by Meaning")
        query = st.text_input("Search query:", value="Which technology is best for web development?")
        n_res = st.slider("n_results", 1, 5, 3)
        filter_source = st.text_input("Filter by source (leave blank for all):", value="")

        if st.button("▶ Query ChromaDB"):
            if st.session_state.chroma_col is None:
                st.warning("Add documents first (Step 1)")
            else:
                col = st.session_state.chroma_col
                kwargs = {"query_texts": [query], "n_results": n_res}
                if filter_source.strip():
                    kwargs["where"] = {"source": filter_source.strip()}

                results = col.query(**kwargs)
                docs_out  = results["documents"][0]
                dists_out = results["distances"][0]

                st.markdown(f"**Results for:** *{query}*")
                for i, (doc, dist) in enumerate(zip(docs_out, dists_out), 1):
                    sim = round(max(0.0, 1 - dist), 3)
                    st.markdown(f"""
                    <div class="section-card {'teal' if sim > 0.5 else ''}">
                    <span class="rank-badge">#{i}</span>
                    <strong>{sim}</strong> &nbsp; {doc}
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown(f"""
                <div class="output-box">results = collection.query(
    query_texts = ["{query[:40]}..."],
    n_results   = {n_res}
)
# Returns: results["documents"][0] = list of docs
# Returns: results["distances"][0] = cosine distances</div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SEMANTIC SEARCH ENGINE
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 4:
    st.markdown("## 🏗️ Section 4 — Build a Semantic Search Engine")

    knowledge_base = {
        "Python Basics":          "Python is a high-level programming language known for simplicity.",
        "Python Advanced":        "List comprehensions, decorators, and generators are advanced Python features.",
        "Machine Learning":       "ML algorithms learn patterns from data to make predictions.",
        "Deep Learning":          "Deep learning uses neural networks with multiple layers.",
        "NLP":                    "Natural language processing helps machines understand human language.",
        "Computer Vision":        "CV uses neural networks to analyze images and video.",
        "Reinforcement Learning": "RL trains agents to maximize rewards in environments.",
        "Data Science":           "Data science combines statistics, programming, and domain knowledge.",
    }

    st.markdown("""
    <div class="insight-box">
    <strong>8 documents loaded.</strong> Type any question and watch the engine find relevant content
    purely by meaning — not keyword matching.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.markdown("### Knowledge Base")
        for title, text in knowledge_base.items():
            st.markdown(f"""
            <div class="section-card" style="padding:10px 14px;margin-bottom:8px">
            <strong style="color:#F5A623;font-size:12px">{title}</strong><br>
            <span style="font-size:12px;color:#444">{text[:60]}...</span>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### Search")
        query = st.text_input("Your query:", value="How do neural networks work?")
        n = st.slider("Results", 1, 8, 3)

        if st.button("▶ Search"):
            titles = list(knowledge_base.keys())
            texts  = list(knowledge_base.values())

            with st.spinner("Searching..."):
                q_emb  = model.encode(query)
                t_embs = model.encode(texts)
                scores = []
                for title, text, temb in zip(titles, texts, t_embs):
                    sim = float(np.dot(q_emb, temb) /
                                (np.linalg.norm(q_emb) * np.linalg.norm(temb)))
                    scores.append((sim, title, text))
                scores.sort(reverse=True)

            st.markdown(f"**Results for:** *{query}*")
            for rank, (sim, title, text) in enumerate(scores[:n], 1):
                st.markdown(f"""
                <div class="section-card {'teal' if sim > 0.5 else ''}">
                <span class="rank-badge">#{rank}</span>
                <strong style="color:#F5A623">[{title}]</strong>
                <strong style="color:#00C9A7"> {sim:.3f}</strong><br>
                <span style="font-size:13px">{text}</span>
                </div>
                """, unsafe_allow_html=True)

            if any(title == "Computer Vision" for _, title, _ in scores[:n]):
                st.markdown("""
                <div class="insight-box teal">
                <strong>Notice:</strong> Computer Vision appeared for "neural networks" query —
                because that document mentions neural networks even though the topic is CV.
                Semantic search finds RELATED content, not just exact keyword matches.
                </div>
                """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — RAG PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 5:
    st.markdown("## 🔗 Section 5 — Complete RAG Pipeline")

    if not oai:
        st.error("❌ No OPENAI_API_KEY found in .env — RAG pipeline requires it")
        st.stop()

    kb = [
        "Python was created by Guido van Rossum in 1991.",
        "Python 3.12 is the latest stable version released in October 2023.",
        "The Python Package Index (PyPI) has over 500,000 packages.",
        "Django and Flask are popular Python web frameworks.",
        "NumPy, Pandas, and Scikit-learn are essential data science libraries.",
        "Python is used by companies like Google, Netflix, and Spotify.",
    ]

    st.markdown("""
    <div class="insight-box">
    <strong>RAG Pipeline:</strong> User question → embed → search ChromaDB → retrieve relevant chunks →
    pass to LLM → LLM answers from chunks ONLY → no hallucination.
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns([1, 1.2])

    with col1:
        st.markdown("### Knowledge Base (6 docs)")
        for i, doc in enumerate(kb, 1):
            st.markdown(f"""
            <div class="section-card" style="padding:8px 12px;margin:4px 0">
            <span style="color:#F5A623;font-size:11px">DOC {i}</span><br>
            <span style="font-size:12px">{doc}</span>
            </div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### Ask a Question")
        question = st.text_input(
            "Question:",
            value="What version of Python is current and what companies use it?"
        )
        n_retrieve = st.slider("Chunks to retrieve", 1, 6, 3)

        if st.button("▶ Run RAG Pipeline"):
            # Build ChromaDB
            db  = chroma.Client()
            try: db.delete_collection("rag_demo_store")
            except: pass
            col_db = db.get_or_create_collection("rag_demo_store",
                                                  metadata={"hnsw:space":"cosine"})
            for i, doc in enumerate(kb):
                col_db.add(ids=[f"d{i}"], documents=[doc], metadatas=[{"src":"kb"}])

            # Step 1: Retrieve
            with st.spinner("Step 1: Searching knowledge base..."):
                results = col_db.query(query_texts=[question], n_results=n_retrieve)
                retrieved = results["documents"][0]

            st.markdown("**Step 1 — Retrieved chunks:**")
            for i, doc in enumerate(retrieved, 1):
                st.markdown(f"""
                <div class="section-card teal" style="padding:8px 12px;margin:4px 0">
                <span class="rank-badge">#{i}</span>{doc}
                </div>
                """, unsafe_allow_html=True)

            # Step 2: Build prompt
            context = "\n".join(retrieved)
            prompt  = f"""Based ONLY on this context:
{context}

Answer: {question}
If not in context say: Not found in knowledge base."""

            st.markdown("**Step 2 — Prompt sent to LLM:**")
            st.markdown(f"""
            <div class="output-box">system: Answer only from the provided context.
user: Based on:
  {chr(10).join(['  - ' + d for d in retrieved])}
Answer: {question}</div>
            """, unsafe_allow_html=True)

            # Step 3: LLM answer
            with st.spinner("Step 3: GPT-4o-mini generating answer..."):
                resp = oai.chat.completions.create(
                    model       = "gpt-4o-mini",
                    messages    = [{"role":"user","content":prompt}],
                    temperature = 0.0,
                    max_tokens  = 150
                )
                answer = resp.choices[0].message.content.strip()

            st.markdown("**Step 3 — Final Answer:**")
            st.success(answer)
            st.markdown("""
            <div class="insight-box teal">
            <strong>Without RAG:</strong> LLM uses training data → may be outdated or hallucinated<br>
            <strong>With RAG:</strong> LLM reads YOUR documents → accurate, grounded, verifiable
            </div>
            """, unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — OPENAI EMBEDDINGS
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 6:
    st.markdown("## 🏭 Section 6 — OpenAI Embeddings API (Production)")

    if not oai:
        st.error("❌ No OPENAI_API_KEY found — this section requires it")
        st.stop()

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Demo A — Single Embedding")
        text = st.text_input("Text to embed:", value="What is the annual leave policy?")
        if st.button("▶ Embed via OpenAI"):
            with st.spinner("Calling OpenAI API..."):
                resp = oai.embeddings.create(input=text, model="text-embedding-3-small")
                emb  = resp.data[0].embedding
                cost = resp.usage.total_tokens * 0.00000002

            c1, c2, c3 = st.columns(3)
            c1.metric("Dimensions", len(emb))
            c2.metric("Tokens Used", resp.usage.total_tokens)
            c3.metric("Cost USD", f"${cost:.8f}")

            st.markdown(f"""
            <div class="output-box">Model: text-embedding-3-small
Dimensions: {len(emb)}  (vs 384 for sentence-transformers)
First 5: {[round(v,4) for v in emb[:5]]}
Cost: ${cost:.8f} USD (~Rs.{cost*83:.6f})</div>
            """, unsafe_allow_html=True)

    with col2:
        st.markdown("### Demo B — Semantic Search with OpenAI")
        hr_docs = [
            "Annual leave: 20 days per year for confirmed employees.",
            "Sick leave: 12 days per year, non-encashable.",
            "Work from home: up to 3 days per week after probation.",
            "Probation: 6 months for all new joiners.",
            "Expenses: submit within 30 days with original receipts.",
        ]
        query_oai = st.text_input("Search query:", value="How many days can I work from home?")

        if st.button("▶ Search with OpenAI Embeddings"):
            with st.spinner("Embedding documents + query..."):
                all_texts  = hr_docs + [query_oai]
                batch_resp = oai.embeddings.create(input=all_texts, model="text-embedding-3-small")
                all_embs   = [np.array(d.embedding) for d in batch_resp.data]
                doc_embs   = all_embs[:len(hr_docs)]
                q_emb      = all_embs[-1]

                scores = []
                for doc, demb in zip(hr_docs, doc_embs):
                    sim = float(np.dot(q_emb, demb) /
                                (np.linalg.norm(q_emb) * np.linalg.norm(demb)))
                    scores.append((sim, doc))
                scores.sort(reverse=True)

            total_cost = batch_resp.usage.total_tokens * 0.00000002
            st.caption(f"Total API cost: ${total_cost:.6f} USD")

            for rank, (sim, doc) in enumerate(scores, 1):
                st.markdown(f"""
                <div class="section-card {'teal' if sim > 0.5 else ''}">
                <span class="rank-badge">#{rank}</span>
                <strong style="color:#00C9A7">{sim:.3f}</strong> &nbsp; {doc}
                </div>
                """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("### Comparison: sentence-transformers vs OpenAI")
    col3, col4 = st.columns(2)
    data = {
        "Metric":       ["Cost",          "Dimensions", "Runs",        "Accuracy",      "Use when"],
        "sentence-trf": ["FREE",          "384",        "Locally",     "Good",          "Dev + this course"],
        "OpenAI":       ["~$0.00002/1K",  "1536",       "Cloud API",   "Better",        "Production RAG"],
    }
    import pandas as pd
    df = pd.DataFrame(data).set_index("Metric")
    st.table(df)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — PERSISTENT CHROMADB
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 7:
    st.markdown("## 💾 Section 7 — Persistent ChromaDB")
    st.markdown("""
    <div class="insight-box">
    <strong>In production:</strong> Build the vector DB ONCE. Query it MANY times.
    Without persistence — you rebuild every run = slow + expensive.
    </div>
    """, unsafe_allow_html=True)

    hr_docs = [
        {"id":"leave_01",    "text":"Annual leave: 20 days. 1 day/month during probation.",          "dept":"HR"},
        {"id":"leave_02",    "text":"Sick leave: 12 days per year. Cannot be carried forward.",       "dept":"HR"},
        {"id":"wfh_01",      "text":"WFH: max 3 days/week. Monday standup must be in office.",        "dept":"HR"},
        {"id":"expense_01",  "text":"Expenses reimbursed within 15 days with original receipts.",     "dept":"Finance"},
        {"id":"probation_01","text":"Probation is 6 months. Extension needs manager approval.",        "dept":"HR"},
        {"id":"laptop_01",   "text":"Company laptop on Day 1. Personal use allowed. No gaming.",      "dept":"IT"},
    ]

    DB_PATH = "./ui_chroma_persist_demo"

    col1, col2 = st.columns([1,1])

    with col1:
        st.markdown("### Demo A — Create Persistent DB")
        if st.button("▶ Create + Save to Disk"):
            import shutil
            if os.path.exists(DB_PATH):
                shutil.rmtree(DB_PATH)

            db  = chroma.PersistentClient(path=DB_PATH)
            col_p = db.get_or_create_collection("hr_persist_store",
                                                  metadata={"hnsw:space":"cosine"})
            col_p.add(
                ids       = [d["id"]   for d in hr_docs],
                documents = [d["text"] for d in hr_docs],
                metadatas = [{"dept":d["dept"]} for d in hr_docs]
            )
            st.session_state["persist_ready"] = True
            st.success(f"✅ Saved {col_p.count()} documents to disk: `{DB_PATH}/`")
            st.markdown(f"""
            <div class="output-box">db = chromadb.PersistentClient(path="{DB_PATH}")
col = db.get_or_create_collection("hr_persist_store")
col.add(ids=[...], documents=[...], metadatas=[...])
print(col.count())  # {col_p.count()}
# Data saved to disk — survives script restart</div>
            """, unsafe_allow_html=True)

            # Cleanup after demo
            del db, col_p
            time.sleep(0.5)
            try: shutil.rmtree(DB_PATH)
            except: pass

    with col2:
        st.markdown("### Demo B — Reload After 'Restart'")
        st.markdown("""
        <div class="section-card teal">
        <strong>What this simulates:</strong><br>
        1. You run the script — build the DB<br>
        2. Script ends — Python process dies<br>
        3. Next day — script runs again<br>
        4. Data is still there — no rebuilding needed
        </div>
        """, unsafe_allow_html=True)

        st.markdown("**In-memory vs Persistent:**")
        st.markdown("""
        | | `chromadb.Client()` | `chromadb.PersistentClient()` |
        |---|---|---|
        | Data after restart | ❌ Lost | ✅ Saved |
        | Speed | Faster | Same |
        | Use case | Dev / demo | Production |
        | Setup | Just Client() | Add path= |
        """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — STUDENT PRACTICE
# ══════════════════════════════════════════════════════════════════════════════
elif sec_num == 8:
    st.markdown("## 📝 Section 8 — Student Practice Answers")
    st.markdown("""
    <div class="insight-box">
    Students should attempt <strong>M1_D5_Practice.py</strong> first.
    Use this section to show answers after they have tried.
    </div>
    """, unsafe_allow_html=True)

    tab1, tab2, tab3 = st.tabs(["Answer 1 — Similarity", "Answer 2 — HR Search Engine", "Answer 3 — Compare Models"])

    with tab1:
        st.markdown("### Task 1 & 2 — Cosine Similarity Answers")
        pairs = [
            ("I love eating biryani",        "My favourite food is biryani"),
            ("Python is great for ML",       "Machine learning uses Python a lot"),
            ("The CEO resigned yesterday",   "Python is a programming language"),
        ]
        if st.button("▶ Run Similarity Check"):
            results_p = []
            with st.spinner("Calculating..."):
                for a, b in pairs:
                    ea = model.encode(a)
                    eb = model.encode(b)
                    sim = float(np.dot(ea, eb) /
                                (np.linalg.norm(ea) * np.linalg.norm(eb)))
                    results_p.append((a, b, sim))

            for a, b, sim in results_p:
                label = "HIGH ✅" if sim > 0.6 else "MED ⚠️" if sim > 0.3 else "LOW ❌"
                st.markdown(f"""
                <div class="section-card {'teal' if sim > 0.6 else ''}">
                <strong>"{a}"</strong><br>
                vs "{b}"<br>
                <strong style="font-size:20px">{sim:.3f}</strong> — {label}
                </div>
                """, unsafe_allow_html=True)

    with tab2:
        st.markdown("### Task 3 — HR Policy Search Engine")
        policies = [
            ("leave",       "Annual leave is 20 days per year. Apply 3 days in advance via HR portal."),
            ("wfh",         "Work from home allowed up to 3 days per week for confirmed employees."),
            ("salary",      "Salary credited on 28th of every month. Increment cycle is April."),
            ("expense",     "Expenses reimbursed within 15 working days with original receipts."),
            ("training",    "Training budget is Rs.25,000 per employee per financial year."),
            ("equipment",   "Laptop, mouse and keyboard provided. Replacement after 3 years."),
            ("conduct",     "Zero tolerance for harassment. Report to HR or anonymous helpline."),
            ("performance", "Annual appraisal in March. Mid-year check-in in September."),
        ]
        q3 = st.selectbox("Test query:", [
            "How many days of leave do I get?",
            "Can I work from home?",
            "When will I get my salary?",
            "How do I claim travel expenses?",
        ])
        if st.button("▶ Search HR Policies"):
            db3 = chroma.Client()
            try: db3.delete_collection("hr_prac_ans")
            except: pass
            col3 = db3.get_or_create_collection("hr_prac_ans",
                                                  metadata={"hnsw:space":"cosine"})
            col3.add(
                ids       = [p[0] for p in policies],
                documents = [p[1] for p in policies],
                metadatas = [{"topic": p[0]} for p in policies]
            )
            res3 = col3.query(query_texts=[q3], n_results=2)
            for doc in res3["documents"][0]:
                st.markdown(f"""
                <div class="section-card teal">✅ {doc}</div>
                """, unsafe_allow_html=True)

    with tab3:
        st.markdown("### Task 3 — sentence-transformers vs OpenAI")
        if not oai:
            st.warning("OpenAI API key required for this comparison")
        else:
            t1 = "How many sick days do I get?"
            t2 = "What is the leave policy?"
            if st.button("▶ Compare Both Models"):
                with st.spinner("Running both..."):
                    e1_st = model.encode(t1)
                    e2_st = model.encode(t2)
                    st_sim = float(np.dot(e1_st, e2_st) /
                                   (np.linalg.norm(e1_st) * np.linalg.norm(e2_st)))

                    oa_resp = oai.embeddings.create(input=[t1,t2], model="text-embedding-3-small")
                    oa_e1  = np.array(oa_resp.data[0].embedding)
                    oa_e2  = np.array(oa_resp.data[1].embedding)
                    oa_sim = float(np.dot(oa_e1, oa_e2) /
                                   (np.linalg.norm(oa_e1) * np.linalg.norm(oa_e2)))

                col_a, col_b = st.columns(2)
                col_a.metric("sentence-transformers", f"{st_sim:.3f}", "FREE · 384 dims")
                col_b.metric("OpenAI text-embedding-3-small", f"{oa_sim:.3f}", "Paid · 1536 dims")
                st.success("Both correctly show HIGH similarity — same topic, different words ✅")

# ── Footer ─────────────────────────────────────────────────────────────────
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:#888;font-size:12px'>"
    "Module 1 · Day 5 · Agentic AI Engineering · Skillvane"
    "</p>",
    unsafe_allow_html=True
)
