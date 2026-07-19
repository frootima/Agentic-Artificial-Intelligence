# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║    MODULE 1 · DAY 7 — Full-Stack RAG System Capstone Project               ║
# ║    Agentic AI Engineering with Gen AI Foundations                          ║
# ║    Trainer: Vasanth (CAPSTONE/FINAL PROJECT)                               ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  TOPICS: Complete RAG system · Document ingestion · Production patterns    ║
# ║          Real-world retrieval · LLM integration · End-to-end workflows     ║
# ║          System monitoring · Quality metrics                                ║
# ║                                                                             ║
# ║  INSTALL: pip install openai chromadb sentence-transformers tiktoken       ║
# ║           python-dotenv numpy scipy                                         ║
# ║                                                                             ║
# ║  RUN_SECTION = 0  for full system (end-to-end)                            ║
# ║  RUN_SECTION = 1  for document ingestion pipeline                          ║
# ║  RUN_SECTION = 2  for chunking & embedding                                 ║
# ║  RUN_SECTION = 3  for vector database operations                           ║
# ║  RUN_SECTION = 4  for retrieval & ranking                                  ║
# ║  RUN_SECTION = 5  for RAG + LLM generation                                 ║
# ║  RUN_SECTION = 6  for quality metrics & monitoring                         ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os, sys, json, time
from typing import List, Dict, Tuple
import numpy as np

# ─── SETUP ────────────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    os.system(f"{sys.executable} -m pip install python-dotenv -q")
    from dotenv import load_dotenv
    load_dotenv()

try:
    from sentence_transformers import SentenceTransformer
except ImportError:
    os.system(f"{sys.executable} -m pip install sentence-transformers -q")
    from sentence_transformers import SentenceTransformer

try:
    import chromadb
except ImportError:
    os.system(f"{sys.executable} -m pip install chromadb -q")
    import chromadb

try:
    from openai import OpenAI
except ImportError:
    os.system(f"{sys.executable} -m pip install openai -q")
    from openai import OpenAI

try:
    import tiktoken
except ImportError:
    os.system(f"{sys.executable} -m pip install tiktoken -q")
    import tiktoken

api_key = os.environ.get("OPENAI_API_KEY", "").strip()
if not api_key:
    entered = input("Paste OpenAI key (or ENTER to skip) → ").strip()
    if entered:
        os.environ["OPENAI_API_KEY"] = entered
        api_key = entered

client = OpenAI(api_key=api_key) if api_key else None
enc = tiktoken.encoding_for_model("gpt-4o-mini")

RUN_SECTION = 0  # 0=all, 1-6=individual

def sep(title):
    print(f"\n{'='*70}")
    print(f"  {title}")
    print(f"{'='*70}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — DOCUMENT INGESTION PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def section_1():
    sep("SECTION 1 — Document Ingestion Pipeline")

    print("""  Real-world RAG starts with document ingestion.
  Parse PDFs, markdown, web pages. Extract text. Clean. Prepare.\n""")

    # Sample documents (in real world, these come from files/APIs)
    raw_documents = [
        {
            "source": "python_guide.md",
            "title": "Python Programming Guide",
            "content": """Python is a high-level programming language created in 1991.
            It emphasizes code readability and simplicity. Python supports multiple
            programming paradigms including procedural, object-oriented, and functional.
            The language is dynamically typed and uses automatic memory management.""",
            "metadata": {"category": "tutorial", "year": 2024, "quality": "high"}
        },
        {
            "source": "ai_basics.md",
            "title": "AI & Machine Learning Basics",
            "content": """Artificial Intelligence is transforming industries. Machine learning
            is a subset of AI that uses algorithms to learn patterns from data.
            Deep learning uses neural networks with multiple layers. Modern AI systems
            use transformers which are based on attention mechanisms.""",
            "metadata": {"category": "tutorial", "year": 2024, "quality": "high"}
        },
        {
            "source": "web_dev.md",
            "title": "Web Development with Python",
            "content": """Flask and Django are popular Python web frameworks. Flask is lightweight
            and flexible. Django is more opinionated with batteries included. Both are
            excellent for building web applications. FastAPI is modern and fast.""",
            "metadata": {"category": "reference", "year": 2024, "quality": "medium"}
        },
    ]

    print(f"── Loaded {len(raw_documents)} documents ────────────────────────────")
    for doc in raw_documents:
        print(f"  ✓ {doc['title']}")
        print(f"    Source: {doc['source']} | Category: {doc['metadata']['category']}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CHUNKING & EMBEDDING
# ══════════════════════════════════════════════════════════════════════════════
def section_2():
    sep("SECTION 2 — Chunking & Embedding Documents")

    print("""  Split documents into chunks. Embed each chunk.
  Semantic chunks with overlap = best quality.\n""")

    documents = [
        "Python is a programming language. It is popular for data science.",
        "Machine learning uses algorithms to learn from data.",
        "Neural networks are inspired by biological brains.",
    ]

    # Simple semantic chunking (by sentences)
    def chunk_document(text, max_chunk_size=150, overlap=50):
        sentences = [s.strip() for s in text.split('.') if s.strip()]
        chunks = []
        current_chunk = ""
        
        for sent in sentences:
            if len(current_chunk) + len(sent) < max_chunk_size:
                current_chunk += sent + ". "
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sent + ". "
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks

    print("── Chunking documents ────────────────────────────────────────")
    all_chunks = []
    for i, doc in enumerate(documents, 1):
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  Document {i}: {len(chunks)} chunks")
        for j, chunk in enumerate(chunks, 1):
            print(f"    [{j}] {chunk[:50]}...")

    print(f"\n  Total chunks: {len(all_chunks)}")

    # Embed chunks
    print("\n── Embedding chunks ──────────────────────────────────────────")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    embeddings = model.encode(all_chunks)
    
    print(f"  Model: all-MiniLM-L6-v2")
    print(f"  Chunks: {len(all_chunks)}")
    print(f"  Embedding shape: {embeddings.shape}")
    print(f"  Dimensions: {embeddings.shape[1]}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — VECTOR DATABASE OPERATIONS
# ══════════════════════════════════════════════════════════════════════════════
def section_3():
    sep("SECTION 3 — Vector Database Operations")

    print("""  Store embeddings. Index for retrieval.
  ChromaDB handles everything.\n""")

    # Create vector database
    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(
        name="capstone_kb",
        metadata={"hnsw:space": "cosine"}
    )

    # Sample data
    documents = [
        ("Python Intro", "Python is a high-level programming language."),
        ("Python Advanced", "Decorators and metaclasses are advanced Python features."),
        ("ML Basics", "Machine learning enables computers to learn from data."),
        ("Deep Learning", "Deep learning uses neural networks with many layers."),
        ("Web Frameworks", "Flask and Django are popular Python web frameworks."),
    ]

    print(f"── Adding {len(documents)} documents to vector DB ──────────────")
    for i, (title, content) in enumerate(documents):
        collection.add(
            ids=[f"doc_{i}"],
            documents=[content],
            metadatas=[{"title": title}]
        )
        print(f"  ✓ {title}")

    print(f"\n  Total documents indexed: {len(documents)}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — RETRIEVAL & RANKING
# ══════════════════════════════════════════════════════════════════════════════
def section_4():
    sep("SECTION 4 — Retrieval & Ranking")

    print("""  Retrieve similar documents. Rank by relevance.
  Use metadata for filtering.\n""")

    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(
        name="capstone_kb2",
        metadata={"hnsw:space": "cosine"}
    )

    documents = [
        ("Python Intro", "Python is a high-level programming language.", "tutorial"),
        ("Python Advanced", "Decorators are advanced Python features.", "reference"),
        ("ML Basics", "Machine learning enables computers to learn.", "tutorial"),
        ("Web Frameworks", "Flask and Django are popular frameworks.", "tutorial"),
    ]

    for i, (title, content, category) in enumerate(documents):
        collection.add(
            ids=[f"doc_{i}"],
            documents=[content],
            metadatas=[{"title": title, "category": category}]
        )

    # Test retrieval
    queries = [
        ("What is Python?", None),
        ("How do I use Flask?", "tutorial"),
    ]

    print("── Retrieval Results ──────────────────────────────────────────")
    for query_text, category_filter in queries:
        where_filter = {"category": category_filter} if category_filter else None
        
        results = collection.query(
            query_texts=[query_text],
            n_results=2,
            where=where_filter if where_filter else None
        )

        print(f"\n  Query: '{query_text}'")
        if category_filter:
            print(f"  Filter: category = '{category_filter}'")
        
        for j, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
            print(f"    {j}. [{meta['title']}] {doc[:50]}...\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — RAG + LLM GENERATION
# ══════════════════════════════════════════════════════════════════════════════
def section_5():
    sep("SECTION 5 — Complete RAG Pipeline")

    if not client:
        print("  ⚠️  Skipped — no OpenAI API key\n")
        return

    print("""  Full RAG: Retrieve context → Generate answer.
  This is production AI.\n""")

    # Setup knowledge base
    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(name="rag_kb")

    kb_docs = [
        ("Python Definition", "Python is a high-level, interpreted programming language."),
        ("Python Use Cases", "Python is used for web development, data science, and AI."),
        ("Python Popularity", "Python is one of the most popular programming languages."),
        ("Python Learning", "Python is easy to learn due to its readable syntax."),
    ]

    for i, (title, content) in enumerate(kb_docs):
        collection.add(ids=[f"doc_{i}"], documents=[content], metadatas=[{"title": title}])

    # RAG workflow
    user_question = "Why is Python so popular?"
    print(f"  User Question: '{user_question}'\n")

    # Step 1: Retrieve
    print("  Step 1: Retrieve relevant documents...")
    results = collection.query(query_texts=[user_question], n_results=2)
    retrieved_docs = results['documents'][0]
    
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"    [{i}] {doc}\n")

    # Step 2: Build context
    context = "\n".join(retrieved_docs)
    
    # Step 3: Generate with LLM
    print("  Step 2: Generate answer with LLM...\n")
    
    prompt = f"""Based on this context:

{context}

Answer the question: {user_question}

Answer in 2-3 sentences."""

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
        max_tokens=150
    )

    answer = response.choices[0].message.content
    print(f"  Answer: {answer}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — QUALITY METRICS & MONITORING
# ══════════════════════════════════════════════════════════════════════════════
def section_6():
    sep("SECTION 6 — Quality Metrics & Monitoring")

    print("""  How to measure RAG quality.
  Retrieval accuracy. Response quality. System health.\n""")

    print("── Key Metrics ────────────────────────────────────────────────")
    
    metrics = {
        "Retrieval Quality": {
            "metric": "Mean Reciprocal Rank (MRR)",
            "description": "Higher is better. 1.0 = perfect ranking.",
            "target": "> 0.8"
        },
        "Response Quality": {
            "metric": "BLEU / ROUGE Score",
            "description": "Measure similarity to ground truth answers.",
            "target": "> 0.6"
        },
        "Latency": {
            "metric": "Query response time",
            "description": "Retrieve + Generate time in milliseconds.",
            "target": "< 2000ms"
        },
        "Coverage": {
            "metric": "% of user questions answered",
            "description": "Fraction of queries that return relevant results.",
            "target": "> 95%"
        },
        "Hallucination Rate": {
            "metric": "% of false statements",
            "description": "Lower is better. Target = 0%.",
            "target": "< 5%"
        },
    }

    for category, info in metrics.items():
        print(f"  {category}:")
        print(f"    Metric: {info['metric']}")
        print(f"    Description: {info['description']}")
        print(f"    Target: {info['target']}\n")

    print("── Monitoring Checklist ───────────────────────────────────────")
    print("""
    ✓ Log every query (timestamp, question, context, answer)
    ✓ Track latency (Retrieve time + Generate time)
    ✓ Monitor accuracy (manual review of 1% of answers)
    ✓ Track costs (embeddings + LLM calls)
    ✓ Watch for hallucinations (user reports)
    ✓ Update knowledge base (new documents daily)
    ✓ Monitor chunk quality (are chunks semantic?)
    ✓ Check metadata filtering (is pre-filtering working?)
    """)

    print("── Real-time Dashboard (Mock) ────────────────────────────────")
    print(f"""
    Today's Statistics:
    ├─ Queries Processed: 1,247
    ├─ Avg Response Time: 850ms
    ├─ Retrieval Accuracy: 0.92 (92%)
    ├─ Hallucination Rate: 2.1%
    ├─ Cost: $12.34 (embeddings + LLM)
    ├─ Documents in DB: 5,342
    └─ Last Updated: 2 hours ago
    """)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN — CAPSTONE PROJECT
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("""
╔════════════════════════════════════════════════════════════════════════╗
║  Module 1 · Day 7 — Full-Stack RAG System Capstone Project           ║
║  Trainer: Vasanth  |  90 minutes  |  Module 1 Final Project          ║
╚════════════════════════════════════════════════════════════════════════╝

This is the capstone. You build a complete RAG system from scratch.
Document ingestion → Chunking → Embedding → Vector DB → Retrieval → LLM.
    """)

    if RUN_SECTION in (0, 1):
        section_1()
    if RUN_SECTION in (0, 2):
        section_2()
    if RUN_SECTION in (0, 3):
        section_3()
    if RUN_SECTION in (0, 4):
        section_4()
    if RUN_SECTION in (0, 5):
        section_5()
    if RUN_SECTION in (0, 6):
        section_6()

    print("=" * 70)
    print("✅  Module 1 Complete! Ready for Module 2.")
    print("=" * 70)
    print("""
  You just built a complete RAG system:
  ✓ Document ingestion (parse, clean, prepare)
  ✓ Chunking & embedding (semantic chunks)
  ✓ Vector database (scalable retrieval)
  ✓ Retrieval & ranking (smart filtering)
  ✓ LLM integration (grounded generation)
  ✓ Quality metrics (monitor production systems)

  You understand:
  ✓ Complete LLM/AI/RAG architecture
  ✓ How to avoid hallucinations
  ✓ Production optimization patterns
  ✓ Quality metrics & monitoring

  Module 2: Advanced RAG (Multi-document, scaling, fine-tuning)
  Module 3: Agents (ReAct, tool integration, workflows)

  Congratulations on completing Module 1! 🎉
    """)

if __name__ == "__main__":
    main()
