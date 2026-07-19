# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║    MODULE 1 · DAY 6 — Advanced Embeddings & Vector DB Optimization         ║
# ║    Agentic AI Engineering with Gen AI Foundations                          ║
# ║    Trainer: Vasanth (Extension/Bonus Day)                                  ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  TOPICS: Embedding models · Chunking strategies · Metadata filtering       ║
# ║          Hybrid search · Multi-modal embeddings · Production scaling        ║
# ║          Vector DB optimization · Advanced retrieval techniques            ║
# ║                                                                             ║
# ║  INSTALL: pip install openai chromadb sentence-transformers tiktoken       ║
# ║           python-dotenv numpy scipy                                         ║
# ║                                                                             ║
# ║  RUN_SECTION = 0  for all sections                                         ║
# ║  RUN_SECTION = 1  for embedding model comparison                           ║
# ║  RUN_SECTION = 2  for chunking strategies                                  ║
# ║  RUN_SECTION = 3  for metadata filtering                                   ║
# ║  RUN_SECTION = 4  for hybrid search (keyword + semantic)                   ║
# ║  RUN_SECTION = 5  for production optimization patterns                     ║
# ╚══════════════════════════════════════════════════════════════════════════════╝

import os, sys, json, time, re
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

api_key = os.environ.get("OPENAI_API_KEY", "").strip()
if not api_key:
    entered = input("Paste OpenAI key (or ENTER to skip) → ").strip()
    if entered:
        os.environ["OPENAI_API_KEY"] = entered
        api_key = entered

client = OpenAI(api_key=api_key) if api_key else None

RUN_SECTION = 0  # 0=all, 1-5=individual

def sep(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — EMBEDDING MODEL COMPARISON
# ══════════════════════════════════════════════════════════════════════════════
def section_1():
    sep("SECTION 1 — Choosing the Right Embedding Model")

    print("""  Different embedding models have different strengths.
  Speed vs. Quality tradeoff. Size vs. Accuracy.
  Choose based on your use case.\n""")

    models_to_test = [
        {
            "name": "all-MiniLM-L6-v2",
            "size": "22 MB",
            "dims": 384,
            "speed": "⚡⚡⚡⚡⚡",
            "quality": "⭐⭐⭐⭐",
            "use_case": "Fast embeddings, good quality"
        },
        {
            "name": "all-mpnet-base-v2",
            "size": "438 MB",
            "dims": 768,
            "speed": "⚡⚡⚡",
            "quality": "⭐⭐⭐⭐⭐",
            "use_case": "High quality, production use"
        },
        {
            "name": "multi-qa-mpnet-base-dot-v1",
            "size": "438 MB",
            "dims": 768,
            "speed": "⚡⚡⚡",
            "quality": "⭐⭐⭐⭐⭐",
            "use_case": "Q&A specific, best retrieval"
        },
    ]

    print("── Embedding Model Comparison ────────────────────────────")
    print(f"\n  {'Model':<30} {'Size':<12} {'Dims':<8} {'Speed':<12} {'Quality'}")
    print("  " + "─"*70)
    for m in models_to_test:
        print(f"  {m['name']:<30} {m['size']:<12} {m['dims']:<8} {m['speed']:<12} {m['quality']}")
    print()

    print("── DEMO: Compare embeddings ──────────────────────────────")
    model1 = SentenceTransformer('all-MiniLM-L6-v2')
    model2 = SentenceTransformer('all-mpnet-base-v2')

    test_texts = [
        "What is machine learning?",
        "Machine learning is AI subset",
        "Python is a programming language",
    ]

    emb1 = model1.encode(test_texts[0])
    emb2 = model2.encode(test_texts[0])

    print(f"  MiniLM embedding shape: {emb1.shape}")
    print(f"  MPNET embedding shape: {emb2.shape}")
    print(f"  Same text → different dimensions → different quality/speed tradeoff\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — CHUNKING STRATEGIES
# ══════════════════════════════════════════════════════════════════════════════
def section_2():
    sep("SECTION 2 — Smart Chunking Strategies")

    print("""  How you split documents affects retrieval quality.
  Chunks too small = missing context.
  Chunks too large = diluted semantic meaning.\n""")

    document = """
    Python is a high-level programming language. It emphasizes code readability.
    Python was created by Guido van Rossum in 1991.
    
    Machine learning is a subset of artificial intelligence. It uses algorithms
    to learn patterns from data. Deep learning uses neural networks.
    
    Embeddings convert text to vectors. Vector databases store these embeddings.
    Semantic search finds similar documents using embeddings.
    """

    print("── Strategy A: Fixed-size chunks (500 chars) ─────────────")
    chunk_size = 500
    chunks_a = [document[i:i+chunk_size] for i in range(0, len(document), chunk_size)]
    for i, chunk in enumerate(chunks_a, 1):
        print(f"  Chunk {i}: {chunk.strip()[:60]}...")
    print(f"  Total chunks: {len(chunks_a)}\n")

    print("── Strategy B: Semantic chunks (split by sentences) ────")
    sentences = [s.strip() for s in document.split('.') if s.strip()]
    chunks_b = []
    current_chunk = ""
    for sent in sentences:
        if len(current_chunk) + len(sent) < 200:
            current_chunk += sent + ". "
        else:
            if current_chunk:
                chunks_b.append(current_chunk)
            current_chunk = sent + ". "
    if current_chunk:
        chunks_b.append(current_chunk)

    for i, chunk in enumerate(chunks_b, 1):
        print(f"  Chunk {i}: {chunk.strip()[:60]}...")
    print(f"  Total chunks: {len(chunks_b)}\n")

    print("── Strategy C: Overlapping chunks (50% overlap) ────────")
    chunk_size = 300
    overlap = 150
    chunks_c = []
    for i in range(0, len(document) - overlap, chunk_size - overlap):
        chunks_c.append(document[i:i+chunk_size])
    for i, chunk in enumerate(chunks_c, 1):
        print(f"  Chunk {i}: {chunk.strip()[:60]}...")
    print(f"  Total chunks: {len(chunks_c)}\n")

    print("── KEY INSIGHT ────────────────────────────────────────")
    print("""
  Strategy A (fixed): Simple, but loses semantic boundaries
  Strategy B (semantic): Better quality, respects meaning
  Strategy C (overlap): Prevents edge-case misses, increases storage
  
  Best practice: Semantic chunking with overlap for critical apps.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — METADATA FILTERING
# ══════════════════════════════════════════════════════════════════════════════
def section_3():
    sep("SECTION 3 — Metadata Filtering for Smart Retrieval")

    print("""  Metadata = extra info attached to chunks.
  Author, date, category, source, confidence score.
  Use metadata to filter results before ranking.\n""")

    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(name="docs_with_metadata")

    documents = [
        ("Python tutorial for beginners", 2024, "tutorial", "high"),
        ("Advanced Python design patterns", 2023, "reference", "high"),
        ("Java programming guide", 2024, "tutorial", "medium"),
        ("Python web frameworks comparison", 2024, "blog", "medium"),
        ("C++ performance optimization", 2022, "reference", "high"),
    ]

    for i, (doc, year, category, quality) in enumerate(documents):
        collection.add(
            ids=[f"doc_{i}"],
            documents=[doc],
            metadatas=[{"year": year, "category": category, "quality": quality}]
        )

    print("── Documents added with metadata ──────────────────────")
    print(f"  Total: {len(documents)} documents\n")

    print("── Query A: All documents similar to 'Python' ────────")
    results = collection.query(query_texts=["Python"], n_results=5)
    print(f"  Found {len(results['documents'][0])} results\n")

    print("── Query B: Python + only 2024 + only tutorials ────")
    results = collection.query(
        query_texts=["Python"],
        n_results=5,
        where={"year": 2024, "category": "tutorial"}
    )
    print(f"  Filtered to {len(results['documents'][0])} results")
    for doc in results['documents'][0]:
        print(f"    • {doc}\n")

    print("── KEY INSIGHT ────────────────────────────────────────")
    print("""
  Pre-filter with metadata → fewer documents to rank
  Semantic search → rank those documents
  Result: Fast + accurate retrieval
    """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — HYBRID SEARCH
# ══════════════════════════════════════════════════════════════════════════════
def section_4():
    sep("SECTION 4 — Hybrid Search (Keyword + Semantic)")

    print("""  Pure semantic search: Good for "concepts"
  Pure keyword search: Good for "exact terms"
  Hybrid: Best of both worlds.\n""")

    kb = [
        "Python is a programming language created in 1991",
        "Ruby is also a programming language",
        "The Ruby gemstone is precious",
        "Python snakes live in the jungle",
        "API stands for Application Programming Interface",
    ]

    print("── Query: 'Ruby' ──────────────────────────────────────")
    query = "Ruby"

    print(f"  Semantic search (finds 'Ruby language'):")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    query_emb = model.encode(query)
    kb_embs = model.encode(kb)
    similarities = [np.dot(query_emb, kb_embs[i]) / (
        np.linalg.norm(query_emb) * np.linalg.norm(kb_embs[i])
    ) for i in range(len(kb))]
    top_semantic = sorted(enumerate(similarities), key=lambda x: x[1], reverse=True)[:2]
    for idx, sim in top_semantic:
        print(f"    • {kb[idx]} (sim: {sim:.2f})")

    print(f"\n  Keyword search (finds exact 'Ruby'):")
    keyword_matches = [i for i, doc in enumerate(kb) if query.lower() in doc.lower()]
    for idx in keyword_matches:
        print(f"    • {kb[idx]}")

    print(f"\n  Hybrid (combines both):")
    print(f"    Results: {set([idx for idx, _ in top_semantic] + keyword_matches)}")
    print()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — PRODUCTION OPTIMIZATION PATTERNS
# ══════════════════════════════════════════════════════════════════════════════
def section_5():
    sep("SECTION 5 — Production Scaling Patterns")

    print("""  At scale, optimization matters.
  Caching. Batch processing. Pruning. Reranking.
  Every millisecond counts.\n""")

    print("── Pattern 1: Query result caching ────────────────────")
    print("""
  Cache frequent queries.
  Example: "What is Python?" asked 1000x today
  Instead of 1000 searches, compute once, cache result.
  
  Result: 99% faster retrieval for hot queries.
    """)

    print("── Pattern 2: Batch embeddings ────────────────────────")
    print("""
  Don't embed documents one at a time.
  Embed 100 at once → GPU utilization → 10x faster.
  
  Sequential: 100 docs × 100ms = 10 seconds
  Batched: 100 docs in 1 batch = 1 second
    """)

    print("── Pattern 3: Reranking ──────────────────────────────")
    print("""
  Step 1: Retrieve top-100 with fast similarity (vector DB)
  Step 2: Rerank top-100 with expensive model (LLM cross-encoder)
  Step 3: Return top-10
  
  Result: Quality of slow method. Speed of fast method.
    """)

    print("── Pattern 4: Pruning old embeddings ──────────────────")
    print("""
  Documents expire. Archive old ones.
  Move frequently accessed → hot storage
  Move rarely accessed → cold storage
  
  Result: Smaller active DB. Faster searches. Lower costs.
    """)

    print("── Production checklist ──────────────────────────────")
    print("""
  ✓ Batch embedding ingestion (not one-by-one)
  ✓ Cache common queries (Redis or in-memory)
  ✓ Monitor query latencies (P99 matters)
  ✓ Implement reranking for critical searches
  ✓ Archive old data (separate hot/cold storage)
  ✓ Use smaller embeddings for speed (trade quality)
  ✓ Add metadata for filtering (reduce search space)
  ✓ Monitor vector DB size (storage costs)
    """)

# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("""
╔════════════════════════════════════════════════════════════════════════╗
║  Module 1 · Day 6 — Advanced Embeddings & Vector DB Optimization    ║
║  Trainer: Vasanth  |  60 minutes  |  Extension/Bonus Day             ║
╚════════════════════════════════════════════════════════════════════════╝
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

    print("=" * 65)
    print("✅  Day 6 Complete!")
    print("=" * 65)
    print("""
  What you covered today (advanced topics):
  ✓ Embedding model selection (speed vs quality)
  ✓ Chunking strategies (fixed, semantic, overlapping)
  ✓ Metadata filtering (smarter retrieval)
  ✓ Hybrid search (keyword + semantic)
  ✓ Production optimization patterns

  You can now:
  • Choose the right embedding model for your use case
  • Implement sophisticated chunking strategies
  • Build production-grade retrieval systems
  • Optimize vector DB for scale and cost

  Next (Module 2):
  → Real-world document ingestion pipelines
  → Scaling to millions of embeddings
  → Advanced retrieval patterns
    """)

if __name__ == "__main__":
    main()
