# ╔══════════════════════════════════════════════════════════════════════════════╗
# ║    MODULE 1 · DAY 5 — Embeddings & Vector Databases (RAG Foundation)        ║
# ║    Agentic AI Engineering with Gen AI Foundations                          ║
# ║    Trainer: Vasanth                                                         ║
# ╠══════════════════════════════════════════════════════════════════════════════╣
# ║  TOPICS: Embeddings · Semantic similarity · Vector databases              ║
# ║          ChromaDB · FAISS · Pinecone · Semantic search                     ║
# ║          Full RAG pipeline from scratch                                     ║
# ║                                                                             ║
# ║  INSTALL: pip install openai chromadb sentence-transformers tiktoken       ║
# ║           python-dotenv numpy scipy                                         ║
# ║                                                                             ║
# ║  RUN_SECTION = 0  for all sections                                         ║
# ║  RUN_SECTION = 1  for embeddings fundamentals                              ║
# ║  RUN_SECTION = 2  for similarity search                                    ║
# ║  RUN_SECTION = 3  for ChromaDB (vector database)                           ║
# ║  RUN_SECTION = 4  for full semantic search engine                          ║
# ║  RUN_SECTION = 5  for RAG pipeline (embeddings + LLM)                      ║
# ║  RUN_SECTION = 6  for OpenAI embeddings API (production)                   ║
# ║  RUN_SECTION = 7  for persistent ChromaDB (data survives restart)          ║
# ║  RUN_SECTION = 8  for student self-practice scaffold                       ║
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
    from sentence_transformers import SentenceTransformer, util
except ImportError:
    os.system(f"{sys.executable} -m pip install sentence-transformers -q")
    from sentence_transformers import SentenceTransformer, util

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
    print("\n⚠️  OPENAI_API_KEY not found. Set in .env or continue without it.\n")
    entered = input("Paste key (or ENTER to skip) → ").strip()
    if entered:
        os.environ["OPENAI_API_KEY"] = entered
        api_key = entered

client = OpenAI(api_key=api_key) if api_key else None
enc = tiktoken.encoding_for_model("gpt-4o-mini")

RUN_SECTION = 0  # 0=all, 1-5=individual

def sep(title):
    print(f"\n{'='*65}")
    print(f"  {title}")
    print(f"{'='*65}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 1 — EMBEDDINGS FUNDAMENTALS
# ══════════════════════════════════════════════════════════════════════════════
def section_1():
    sep("SECTION 1 — What Are Embeddings?")

    print("""  Embeddings convert text into vectors (lists of numbers).
  Numbers capture MEANING. Similar meanings = similar vectors.
  This is the foundation of semantic search.\n""")

    # Load embedding model
    print("  Loading embedding model (sentence-transformers)...")
    model = SentenceTransformer('all-MiniLM-L6-v2')
    print("  ✓ Model loaded.\n")

    print("── DEMO A: Embedding a single sentence ────────────────────")
    text = "The quick brown fox jumps over the lazy dog"
    embedding = model.encode(text)
    print(f"  Text: '{text}'")
    print(f"  Embedding shape: {embedding.shape} (384-dimensional vector)")
    print(f"  First 10 dimensions: {embedding[:10]}")
    print(f"  All values between -1 and 1 (normalized)\n")

    print("── DEMO B: Embeddings capture meaning ──────────────────────")
    sentences = [
        "The cat sat on the mat",
        "A feline rests on a rug",  # semantically similar
        "The dog barked loudly",    # different meaning
        "Quick brown animals jump", # related but different
    ]
    embeddings = model.encode(sentences)
    print(f"  Generated {len(embeddings)} embeddings\n")

    ref_embedding = embeddings[0]
    print("  Similarity to first sentence:")
    for i, sent in enumerate(sentences[1:], 1):
        similarity = np.dot(ref_embedding, embeddings[i+1]) / (
            np.linalg.norm(ref_embedding) * np.linalg.norm(embeddings[i+1])
        )
        print(f"    '{sent}' → similarity: {similarity:.3f}")
    print()

    print("── DEMO C: Embedding documents vs sentences ────────────────")
    documents = [
        "Artificial intelligence is transforming industries through machine learning and automation.",
        "Python is a popular programming language for data science and AI development.",
        "The weather today is sunny with mild temperatures.",
        "Neural networks are inspired by biological neurons in the brain.",
    ]
    doc_embeddings = model.encode(documents)
    print(f"  Created {len(documents)} document embeddings\n")
    for i, doc in enumerate(documents):
        print(f"  [{i}] {doc[:60]}...")
    print(f"\n  Each document → 384-dimensional vector")
    print(f"  Similar docs → similar vectors\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 2 — SEMANTIC SIMILARITY
# ══════════════════════════════════════════════════════════════════════════════
def section_2():
    sep("SECTION 2 — Semantic Similarity Search")

    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("""  Cosine similarity measures how close two vectors are.
  1.0 = identical meaning
  0.0 = completely different
  -1.0 = opposite meaning (rare)\n""")

    print("── DEMO A: Search a knowledge base ────────────────────────────")
    knowledge_base = [
        "Python is a high-level programming language.",
        "Machine learning is a subset of artificial intelligence.",
        "Deep learning uses neural networks with many layers.",
        "Natural language processing helps computers understand human language.",
        "The capital of France is Paris.",
        "Quantum computing uses quantum bits instead of traditional bits.",
    ]

    query = "How is deep learning related to AI?"
    query_embedding = model.encode(query)
    kb_embeddings = model.encode(knowledge_base)

    print(f"  Query: '{query}'\n")
    print(f"  Searching {len(knowledge_base)} documents:\n")

    similarities = []
    for i, doc in enumerate(knowledge_base):
        similarity = np.dot(query_embedding, kb_embeddings[i]) / (
            np.linalg.norm(query_embedding) * np.linalg.norm(kb_embeddings[i])
        )
        similarities.append((i, doc, similarity))

    # Sort by similarity (descending)
    similarities.sort(key=lambda x: x[2], reverse=True)

    print(f"  {'Rank':<6} {'Similarity':<12} {'Document':<50}")
    print("  " + "─"*70)
    for rank, (idx, doc, sim) in enumerate(similarities[:3], 1):
        doc_short = (doc[:45] + "...") if len(doc) > 48 else doc
        print(f"  {rank:<6} {sim:<12.3f} {doc_short:<50}")
    print()

    print("── DEMO B: Cosine distance explained ────────────────────────")
    docs = [
        "The cat is on the mat",
        "A feline rests on a rug",
        "The dog barks loudly",
    ]
    embeddings = model.encode(docs)
    e0, e1, e2 = embeddings[0], embeddings[1], embeddings[2]

    sim_01 = np.dot(e0, e1) / (np.linalg.norm(e0) * np.linalg.norm(e1))
    sim_02 = np.dot(e0, e2) / (np.linalg.norm(e0) * np.linalg.norm(e2))

    print(f"  Doc 0: '{docs[0]}'")
    print(f"  Doc 1: '{docs[1]}' (similar) → similarity: {sim_01:.3f}")
    print(f"  Doc 2: '{docs[2]}' (different) → similarity: {sim_02:.3f}\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 3 — VECTOR DATABASE (CHROMADB)
# ══════════════════════════════════════════════════════════════════════════════
def section_3():
    sep("SECTION 3 — Vector Database with ChromaDB")

    print("""  ChromaDB stores embeddings + metadata.
  Query returns most similar documents.
  This is how RAG systems work.\n""")

    # Create client
    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"}
    )

    print("── DEMO A: Add documents to vector database ───────────────")
    documents = [
        "Python is used for machine learning and data science.",
        "JavaScript powers interactive web applications.",
        "SQL is essential for database management.",
        "Kubernetes orchestrates containerized applications.",
        "React is a JavaScript library for building user interfaces.",
    ]
    ids = [f"doc_{i}" for i in range(len(documents))]

    collection.add(
        ids=ids,
        documents=documents,
        metadatas=[{"source": "docs"} for _ in documents]
    )
    print(f"  Added {len(documents)} documents to ChromaDB\n")

    print("── DEMO B: Query the vector database ──────────────────────")
    query = "Which technology is best for web development?"
    results = collection.query(
        query_texts=[query],
        n_results=3
    )

    print(f"  Query: '{query}'\n")
    print(f"  Top 3 results:\n")
    for i, (doc, distance) in enumerate(zip(results['documents'][0], results['distances'][0]), 1):
        similarity = 1 - distance  # convert distance to similarity
        print(f"  {i}. '{doc}' (similarity: {similarity:.3f})\n")

    print("── DEMO C: Metadata filtering ─────────────────────────────")
    filtered = collection.query(
        query_texts=["programming languages"],
        n_results=5,
        where={"source": "docs"}
    )
    print(f"  Found {len(filtered['documents'][0])} results with metadata filtering\n")

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 4 — SEMANTIC SEARCH ENGINE
# ══════════════════════════════════════════════════════════════════════════════
def section_4():
    sep("SECTION 4 — Build a Semantic Search Engine")

    knowledge_base = [
        ("Python Basics", "Python is a high-level programming language known for simplicity."),
        ("Python Advanced", "List comprehensions, decorators, and generators are advanced Python features."),
        ("Machine Learning", "ML algorithms learn patterns from data to make predictions."),
        ("Deep Learning", "Deep learning uses neural networks with multiple layers."),
        ("NLP", "Natural language processing helps machines understand human language."),
        ("Computer Vision", "CV uses neural networks to analyze images and video."),
        ("Reinforcement Learning", "RL trains agents to maximize rewards in environments."),
        ("Data Science", "Data science combines statistics, programming, and domain knowledge."),
    ]

    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("  Building semantic search engine...\n")

    # Create client and collection
    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(name="kb", metadata={"hnsw:space": "cosine"})

    # Add documents
    for i, (title, text) in enumerate(knowledge_base):
        collection.add(
            ids=[f"doc_{i}"],
            documents=[text],
            metadatas=[{"title": title}]
        )

    print(f"  ✓ Added {len(knowledge_base)} documents\n")

    # Run multiple searches
    queries = [
        "How do I learn Python?",
        "What is deep learning?",
        "Tell me about NLP",
        "How do neural networks work?",
    ]

    for query in queries:
        results = collection.query(query_texts=[query], n_results=2)
        print(f"  Query: '{query}'")
        for j, (doc, meta) in enumerate(zip(results['documents'][0], results['metadatas'][0]), 1):
            print(f"    {j}. [{meta['title']}] {doc[:60]}...")
        print()

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 5 — RAG PIPELINE
# ══════════════════════════════════════════════════════════════════════════════
def section_5():
    sep("SECTION 5 — Complete RAG Pipeline")

    if not client:
        print("  ⚠️  Skipped — no OpenAI API key\n")
        return

    print("""  RAG = Retrieval-Augmented Generation
  1. Embed user question
  2. Find similar documents in vector DB
  3. Pass documents + question to LLM
  4. LLM generates answer based on retrieved context\n""")

    # Knowledge base
    kb = [
        "Python is a programming language created in 1991 by Guido van Rossum.",
        "Python 3.12 is the latest stable version released in October 2023.",
        "The Python Package Index (PyPI) has over 500,000 packages.",
        "Django and Flask are popular Python web frameworks.",
        "NumPy, Pandas, and Scikit-learn are essential data science libraries.",
        "Python is used by companies like Google, Netflix, and Spotify.",
    ]

    # Set up vector DB
    model = SentenceTransformer('all-MiniLM-L6-v2')
    client_chroma = chromadb.Client()
    collection = client_chroma.create_collection(name="python_kb", metadata={"hnsw:space": "cosine"})

    for i, doc in enumerate(kb):
        collection.add(ids=[f"doc_{i}"], documents=[doc], metadatas=[{"source": "kb"}])

    print("── DEMO: RAG in action ────────────────────────────────────")

    # User question
    question = "What version of Python is current and what companies use it?"
    print(f"  User Question: '{question}'\n")

    # Retrieve relevant documents
    results = collection.query(query_texts=[question], n_results=3)
    retrieved_docs = results['documents'][0]

    print(f"  Retrieved {len(retrieved_docs)} relevant documents:")
    for i, doc in enumerate(retrieved_docs, 1):
        print(f"    {i}. {doc}")
    print()

    # Build RAG prompt
    context = "\n".join(retrieved_docs)
    rag_prompt = f"""Based on this context:
{context}

Answer the question: {question}

Answer in 2-3 sentences."""

    print("  Calling GPT-4o-mini with context...\n")

    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": rag_prompt}],
        temperature=0,
        max_tokens=150
    )

    answer = response.choices[0].message.content.strip()
    print(f"  Answer: {answer}\n")

    print("── Key insight ────────────────────────────────────────────")
    print("""
  Without RAG: LLM relies on training data (outdated, generic)
  With RAG: LLM reads your documents (current, specific)
  
  This is how production AI systems avoid hallucinations.
    """)

# ══════════════════════════════════════════════════════════════════════════════
# SECTION 6 — OPENAI EMBEDDINGS API (Production quality)
# ══════════════════════════════════════════════════════════════════════════════
def section_6():
    sep("SECTION 6 — OpenAI Embeddings API (Production)")

    if not client:
        print("  ⚠️  Skipped — no OPENAI_API_KEY set in .env\n")
        return

    print("""  sentence-transformers = free, local, 384 dimensions
  OpenAI text-embedding-3-small = paid, 1536 dimensions, better accuracy
  Same ChromaDB code works for both — just swap the embedding function.\n""")

    print("── DEMO A: Single embedding via OpenAI ─────────────────────")
    text = "What is the annual leave policy for new employees?"

    resp = client.embeddings.create(
        input = text,
        model = "text-embedding-3-small"
    )
    embedding = resp.data[0].embedding

    print(f"  Text: '{text}'")
    print(f"  Dimensions: {len(embedding)}")          # 1536
    print(f"  First 5 values: {[round(v,4) for v in embedding[:5]]}")
    print(f"  Cost: ~${resp.usage.total_tokens * 0.00000002:.8f} USD\n")

    print("── DEMO B: Batch embeddings (cost efficient) ───────────────")
    documents = [
        "Annual leave: 20 days per year for confirmed employees.",
        "Sick leave: 12 days per year, non-encashable.",
        "Work from home: up to 3 days per week after probation.",
        "Probation period: 6 months for all new joiners.",
        "Expense reimbursement: submit within 30 days with receipts.",
    ]

    # Batch call — one API request for all documents = cheaper
    batch_resp = client.embeddings.create(
        input = documents,
        model = "text-embedding-3-small"
    )
    embeddings = [item.embedding for item in batch_resp.data]
    print(f"  Embedded {len(embeddings)} documents in ONE API call")
    print(f"  Tokens used: {batch_resp.usage.total_tokens}")
    print(f"  Approx cost: ${batch_resp.usage.total_tokens * 0.00000002:.6f} USD\n")

    print("── DEMO C: Semantic search using OpenAI embeddings ─────────")
    import numpy as np

    query = "How many days can I work from home?"
    query_resp = client.embeddings.create(
        input = query,
        model = "text-embedding-3-small"
    )
    query_emb = np.array(query_resp.data[0].embedding)

    doc_embs  = [np.array(e) for e in embeddings]
    scores    = []
    for i, doc_emb in enumerate(doc_embs):
        sim = np.dot(query_emb, doc_emb) / (
              np.linalg.norm(query_emb) * np.linalg.norm(doc_emb))
        scores.append((sim, documents[i]))

    scores.sort(reverse=True)
    print(f"  Query: '{query}'\n")
    for i, (score, doc) in enumerate(scores[:3], 1):
        print(f"  {i}. [{score:.3f}] {doc}")

    print("\n── Key comparison ──────────────────────────────────────────")
    print("""
  sentence-transformers    OpenAI text-embedding-3-small
  ─────────────────────    ──────────────────────────────
  FREE                     ~$0.00002 per 1K tokens
  384 dimensions           1536 dimensions
  Runs locally             Cloud API call
  Good accuracy            Better accuracy
  Use in: this course      Use in: production RAG
  """)


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 7 — PERSISTENT CHROMADB (data survives restart)
# ══════════════════════════════════════════════════════════════════════════════
def section_7():
    sep("SECTION 7 — Persistent ChromaDB")

    print("""  chromadb.Client()           = in-memory, data LOST when script ends
  chromadb.PersistentClient() = saves to disk, data SURVIVES restarts

  In production RAG:
  - You build the vector DB ONCE (index your documents)
  - You query it MANY TIMES (user questions)
  - Without persistence: rebuild on every run = slow + expensive\n""")

    import shutil

    DB_PATH = "./chroma_persistent_demo"

    # Clean up any previous run for demo reproducibility
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)

    print("── DEMO A: Create persistent collection and add documents ──")
    db = chromadb.PersistentClient(path=DB_PATH)
    collection = db.get_or_create_collection(
        name     = "hr_policies",
        metadata = {"hnsw:space": "cosine"}
    )

    hr_docs = [
        {"id": "leave_01",   "text": "Annual leave: 20 days for confirmed employees. 1 day/month during probation.", "dept": "HR"},
        {"id": "leave_02",   "text": "Sick leave: 12 days per year. Unused sick leave cannot be carried forward.",   "dept": "HR"},
        {"id": "wfh_01",     "text": "Work from home: maximum 3 days per week. Must attend Monday standup in office.", "dept": "HR"},
        {"id": "expense_01", "text": "Expenses reimbursed within 15 days of submission with original receipts.",      "dept": "Finance"},
        {"id": "probation_01","text": "Probation is 6 months. Extension possible with manager approval.",              "dept": "HR"},
        {"id": "laptop_01",  "text": "Company laptop provided on Day 1. Personal use allowed. No gaming software.",   "dept": "IT"},
    ]

    collection.add(
        ids       = [d["id"]   for d in hr_docs],
        documents = [d["text"] for d in hr_docs],
        metadatas = [{"dept": d["dept"]} for d in hr_docs]
    )

    print(f"  ✓ Added {len(hr_docs)} documents")
    print(f"  ✓ Saved to disk at: {DB_PATH}/")
    print(f"  ✓ Collection count: {collection.count()} documents\n")

    print("── DEMO B: Query the persistent collection ─────────────────")
    questions = [
        ("How many days WFH allowed?",    None),
        ("How do I claim expenses?",       None),
        ("HR policies only",               {"dept": "HR"}),
    ]

    for question, where_filter in questions:
        kwargs = {"query_texts": [question], "n_results": 2}
        if where_filter:
            kwargs["where"] = where_filter
        results = collection.query(**kwargs)
        print(f"  Q: '{question}'")
        for doc, dist in zip(results["documents"][0], results["distances"][0]):
            sim = round(1 - dist, 3)
            print(f"     [{sim}] {doc[:70]}")
        print()

    print("── DEMO C: Simulate restart — reload from disk ─────────────")
    # Delete the variable and reload from disk (simulates script restart)
    del db, collection

    db2         = chromadb.PersistentClient(path=DB_PATH)
    collection2 = db2.get_or_create_collection("hr_policies")

    print(f"  After 'restart': collection still has {collection2.count()} documents")
    result = collection2.query(
        query_texts = ["When does my probation end?"],
        n_results   = 1
    )
    print(f"  Query still works: {result['documents'][0][0][:70]}")
    print(f"\n  ✓ Data persisted across restarts — production-ready\n")

    # Cleanup
    shutil.rmtree(DB_PATH)
    print(f"  (Demo cleanup: removed {DB_PATH})")


# ══════════════════════════════════════════════════════════════════════════════
# SECTION 8 — STUDENT SELF-PRACTICE SCAFFOLD
# ══════════════════════════════════════════════════════════════════════════════
def section_8():
    sep("SECTION 8 — Student Practice Scaffold")

    print("""  This section shows the ANSWERS to the practice tasks.
  Students should attempt M1_D5_Practice.py FIRST
  and only look here if completely stuck.\n""")

    from sentence_transformers import SentenceTransformer
    import numpy as np

    model = SentenceTransformer('all-MiniLM-L6-v2')

    print("── ANSWER 1: Basic similarity check ────────────────────────")
    pairs = [
        ("I love eating biryani",       "My favourite food is biryani"),
        ("Python is great for ML",      "Machine learning uses Python a lot"),
        ("The CEO resigned yesterday",  "Python is a programming language"),
    ]
    print(f"  {'Sentence A':<40} {'Sentence B':<40} {'Sim'}")
    print("  " + "─" * 90)
    for a, b in pairs:
        ea, eb = model.encode(a), model.encode(b)
        sim = np.dot(ea, eb) / (np.linalg.norm(ea) * np.linalg.norm(eb))
        print(f"  {a[:38]:<40} {b[:38]:<40} {sim:.3f}")
    print()

    print("── ANSWER 2: HR Policy search engine ──────────────────────")
    db     = chromadb.Client()
    col    = db.get_or_create_collection("hr_practice")

    policies = [
        ("leave",     "Annual leave is 20 days per year. Apply 3 days in advance via HR portal."),
        ("wfh",       "Work from home allowed up to 3 days per week for confirmed employees."),
        ("salary",    "Salary credited on 28th of every month. Increment cycle is April."),
        ("expense",   "Expenses reimbursed within 15 working days with original receipts."),
        ("training",  "Training budget is Rs.25,000 per employee per financial year."),
        ("equipment", "Laptop, mouse and keyboard provided. Replacement after 3 years."),
        ("conduct",   "Zero tolerance for harassment. Report to HR or anonymous helpline."),
        ("performance","Annual appraisal in March. Mid-year check-in in September."),
    ]

    col.add(
        ids       = [p[0] for p in policies],
        documents = [p[1] for p in policies],
        metadatas = [{"topic": p[0]} for p in policies]
    )

    test_queries = [
        "How many days of leave do I get?",
        "Can I work from home?",
        "When will I get my salary?",
        "How do I claim travel expenses?",
    ]

    for q in test_queries:
        res = col.query(query_texts=[q], n_results=1)
        ans = res["documents"][0][0]
        print(f"  Q: {q}")
        print(f"  A: {ans[:80]}")
        print()

    print("── ANSWER 3: Comparing sentence-transformers vs OpenAI ─────")
    if client:
        texts = ["How many sick days do I get?", "What is the leave policy?"]
        # sentence-transformers
        st_embs = [model.encode(t) for t in texts]
        st_sim  = np.dot(st_embs[0], st_embs[1]) / (
                  np.linalg.norm(st_embs[0]) * np.linalg.norm(st_embs[1]))
        # OpenAI
        oa_resp = client.embeddings.create(input=texts, model="text-embedding-3-small")
        oa_embs = [np.array(d.embedding) for d in oa_resp.data]
        oa_sim  = np.dot(oa_embs[0], oa_embs[1]) / (
                  np.linalg.norm(oa_embs[0]) * np.linalg.norm(oa_embs[1]))
        print(f"  sentence-transformers similarity: {st_sim:.3f}")
        print(f"  OpenAI similarity:                {oa_sim:.3f}")
        print(f"  Both correctly show HIGH similarity (same topic)")
    else:
        print("  (Skipped OpenAI comparison — no API key)")


# ══════════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════════
def main():
    print("""
╔════════════════════════════════════════════════════════════════════════╗
║  Module 1 · Day 5 — Embeddings & Vector Databases                   ║
║  Trainer: Vasanth  |  60 minutes  |  Module 1 Capstone               ║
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
    if RUN_SECTION in (6,):
        section_6()
    if RUN_SECTION in (7,):
        section_7()
    if RUN_SECTION in (8,):
        section_8()

    print("=" * 65)
    print("✅  Day 5 Complete!")
    print("=" * 65)
    print("""
  What you covered today:
  ✓ Embeddings — converting text to meaning vectors
  ✓ Semantic similarity — finding related documents
  ✓ Vector databases — storing and querying embeddings
  ✓ Semantic search engines — finding relevant information
  ✓ RAG pipeline — combining retrieval + generation

  You can now:
  • Build semantic search systems from scratch
  • Design vector database schemas
  • Implement production RAG pipelines
  • Avoid LLM hallucinations using retrieved context

  Module 2 (starting next session):
  → Full RAG implementation with real documents
  → Multi-document retrieval strategies
  → Advanced chunking and embedding techniques
    """)

if __name__ == "__main__":
    main()
