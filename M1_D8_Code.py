# MODULE 1 · DAY 8 — Capstone: Semantic Document Search Engine | Trainer: Vasanth
# INSTALL: pip install openai chromadb langchain-openai pypdf python-dotenv
import os,sys,time
try:
    from dotenv import load_dotenv; load_dotenv()
except: pass
for pkg in ["openai","chromadb","langchain-openai","pypdf","tiktoken"]:
    try: __import__(pkg.replace("-","_"))
    except ImportError: os.system(f"{sys.executable} -m pip install {pkg} -q")

import chromadb
from chromadb.utils import embedding_functions
from openai import OpenAI
import tiktoken

api_key=os.environ.get("OPENAI_API_KEY","")
if not api_key:
    k=input("Paste OPENAI_API_KEY → ").strip()
    if k: os.environ["OPENAI_API_KEY"]=k; api_key=k
client=OpenAI(api_key=api_key)
enc=tiktoken.encoding_for_model("gpt-4o-mini")

print("""
╔════════════════════════════════════════════════════════╗
║  Module 1 · Day 8 — CAPSTONE PROJECT                  ║
║  Semantic Document Search Engine                       ║
║  Combining: Embeddings + ChromaDB + ChatBot + API      ║
╚════════════════════════════════════════════════════════╝
""")

# ── SETUP: Create vector store ────────────────────────────
openai_ef=embedding_functions.OpenAIEmbeddingFunction(
    api_key=api_key,model_name="text-embedding-3-small")
db=chromadb.PersistentClient(path="./capstone_db")

# Clear and recreate for clean demo
try: db.delete_collection("capstone")
except: pass
collection=db.create_collection("capstone",embedding_function=openai_ef)

# ── LOAD DOCUMENTS (replace with your own PDFs!) ──────────
# For demo: using inline text. Real system would use PyPDFLoader.
sample_knowledge=[
    "The Python 'with' statement is used for context managers — it automatically handles cleanup like closing files.",
    "List comprehensions in Python: [expression for item in iterable if condition] — e.g. [x*2 for x in range(10)]",
    "Python decorators use @syntax and wrap functions to add behaviour without modifying the original function.",
    "The 'async' and 'await' keywords enable asynchronous programming in Python for concurrent I/O operations.",
    "Virtual environments (venv) isolate Python package dependencies per project: python -m venv venv",
    "pip is Python's package manager. pip install package_name installs packages from PyPI.",
    "Type hints in Python: def greet(name: str) -> str: — improves readability and IDE support.",
    "Generators use 'yield' instead of 'return' — memory-efficient iteration over large sequences.",
    "dataclasses (@dataclass decorator) automatically generate __init__, __repr__, and other methods.",
    "The walrus operator (:=) assigns and returns a value in one expression — useful in while loops.",
]

print("⏳ Loading and embedding documents...")
start=time.time()
collection.add(documents=sample_knowledge,ids=[f"doc{i}" for i in range(len(sample_knowledge))])
print(f"✅ {len(sample_knowledge)} docs embedded in {time.time()-start:.1f}s\n")

# ── SEARCH + ANSWER FUNCTION ──────────────────────────────
conversation_history=[{"role":"system","content":"""You are a Python expert assistant.
Answer ONLY from the provided context below.
If the answer is not in the context, say: 'I don't have information about that in my knowledge base.'
Always cite which concept you're drawing from.
Keep answers under 100 words."""}]

total_cost=0.0

def search_and_answer(question,top_k=3):
    global total_cost
    # Semantic search
    results=collection.query(query_texts=[question],n_results=top_k)
    context="\n".join([f"[{i+1}] {d}" for i,d in enumerate(results["documents"][0])])

    # Build grounded prompt
    conversation_history.append({
        "role":"user",
        "content":f"Context:\n{context}\n\nQuestion: {question}"
    })

    r=client.chat.completions.create(
        model="gpt-4o-mini",messages=conversation_history,temperature=0,max_tokens=150)
    answer=r.choices[0].message.content.strip()
    conversation_history.append({"role":"assistant","content":answer})

    # Cost tracking
    cost=(r.usage.prompt_tokens/1e6*0.15+r.usage.completion_tokens/1e6*0.60)*84
    total_cost+=cost
    return answer,results["documents"][0],cost

# ── DEMO QUERIES ──────────────────────────────────────────
demo_questions=[
    "How do I create a list comprehension?",
    "What is the walrus operator?",
    "How do I handle file cleanup automatically?",
    "Can you explain more about that last answer?",  # multi-turn memory test
    "What is the capital of France?",                # out-of-context test
]

print("="*55)
print("  DEMO: Semantic Search + Grounded Q&A")
print("="*55)
for q in demo_questions:
    print(f"\n  ❓ {q}")
    ans,sources,cost=search_and_answer(q)
    print(f"  💬 {ans}")
    print(f"  📌 Sources: {sources[0][:60]}...")
    print(f"  💰 ₹{cost:.5f}")

# ── INTERACTIVE MODE ──────────────────────────────────────
print(f"\n{'='*55}")
print(f"  Total demo cost: ₹{total_cost:.4f}")
print(f"{'='*55}")
print("\n  🤖 Knowledge Base Ready! Interactive mode (type 'quit' to exit)\n")

while True:
    try: q=input("  You: ").strip()
    except EOFError: break
    if not q: continue
    if q.lower()=="quit": break
    ans,sources,cost=search_and_answer(q)
    print(f"  Bot: {ans}")
    print(f"  [₹{cost:.5f} | context: {len(conversation_history)} messages]\n")

print(f"\n{'='*55}")
print(f"  ✅ MODULE 1 CAPSTONE COMPLETE!")
print(f"  Total conversation cost: ₹{total_cost:.4f}")
print(f"{'='*55}")
print("""
  What you built today:
  ✓ Document ingestion and embedding
  ✓ ChromaDB persistent vector store
  ✓ Semantic search (not keyword search)
  ✓ Grounded LLM answers with citations
  ✓ Multi-turn conversation memory
  ✓ Out-of-context detection
  ✓ Cost tracking per query

  This IS the foundation of Module 2 RAG.
  Module 2 adds: PDF loaders, advanced chunking,
  RAGAS evaluation, LangSmith observability.

  → Module 2 starts next session!
""")
