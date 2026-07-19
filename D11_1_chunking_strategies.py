"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 11 · FILE 1 of 5                                           ║
║  Topic: Chunking Strategies — The Step That Makes or Breaks RAG            ║
║  Time:  0:00 to 0:12 (12 minutes)                                          ║
║  Run:   python D11_1_chunking_strategies.py                                ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why wrong chunking causes retrieval failure (not LLM failure)           ║
║  - Strategy 1: Fixed-size (CharacterTextSplitter) — when it fails          ║
║  - Strategy 2: Recursive (RecursiveCharacterTextSplitter) — production std ║
║  - Strategy 3: Semantic (SemanticChunker) — groups by meaning              ║
║  - Strategy 4: Parent-Child — small chunks for search, big for context     ║
║  - Side-by-side RAG quality comparison across all 4                        ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp's RAG chatbot gives incomplete answers to policy questions.      ║
║  Root cause: CharacterTextSplitter breaks sentences mid-word.              ║
║  A policy clause about "30 days expense deadline" is split across 2 chunks.║
║  The retriever finds only one half. Answer is wrong.                       ║
║                                                                              ║
║  FILES NEEDED: techcorp_hr_policy_2025.txt in same folder                 ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-experimental openai chromadb python-dotenv tiktoken   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from dotenv import load_dotenv
import ssl, certifi, os

# Fix Windows SSL certificate path issue
os.environ['SSL_CERT_FILE']      = certifi.where()
os.environ['REQUESTS_CA_BUNDLE'] = certifi.where()
os.environ['CURL_CA_BUNDLE']     = certifi.where()

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import (
    CharacterTextSplitter,
    RecursiveCharacterTextSplitter,
)

def sep(title):
    print(f"\n{'='*62}\n  {title}\n{'='*62}\n")

HR_FILE = Path(__file__).parent / "techcorp_hr_policy_2025.txt"
if not HR_FILE.exists():
    print(f"ERROR: {HR_FILE.name} not found.")
    exit(1)

loader = TextLoader(str(HR_FILE), encoding="utf-8")
docs   = loader.load()
doc    = docs[0]
print(f"  Loaded: {len(doc.page_content):,} chars from {HR_FILE.name}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: Why chunking is the most critical RAG decision
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Why Chunking Decides RAG Quality")

print("""  Most teams blame the LLM when RAG gives wrong answers.
  90% of the time, the real problem is chunking.

  BAD chunking:
    - Splits sentences mid-word or mid-clause
    - A policy rule spans 2 chunks with no overlap
    - Retriever finds chunk 1. Answer is half a sentence.
    - LLM sees incomplete context. Answers incorrectly.

  GOOD chunking:
    - Preserves complete policy clauses
    - Overlap ensures boundary content appears in both adjacent chunks
    - Retriever finds the chunk with the complete rule
    - LLM reads the full clause. Answers correctly.

  The 4 strategies below go from worst to best quality.
  We test each one on the same question at the end.
""")


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY 1: Fixed-size CharacterTextSplitter (WORST)
# ══════════════════════════════════════════════════════════════════════════
sep("STRATEGY 1 — Fixed-size CharacterTextSplitter (Avoid in Production)")

fixed_splitter = CharacterTextSplitter(
    chunk_size    = 400,
    chunk_overlap = 0,      # ← the real problem
    separator     = ""      # splits anywhere — mid-word is fine with it
)
fixed_chunks = fixed_splitter.split_documents(docs)

print(f"  Chunks: {len(fixed_chunks)} | Avg size: {sum(len(c.page_content) for c in fixed_chunks)//len(fixed_chunks)} chars")

# Show where it breaks badly
print("\n  Where it breaks — policy clause split mid-sentence:\n")
for i, chunk in enumerate(fixed_chunks):
    if "30 days" in chunk.page_content or "30-day" in chunk.page_content.lower():
        print(f"  Chunk {i} ends: ...{chunk.page_content[-120:]!r}")
        if i+1 < len(fixed_chunks):
            print(f"  Chunk {i+1} starts: {fixed_chunks[i+1].page_content[:120]!r}...")
        break

print("""
  WHY THIS IS BAD:
  - "Claims submitted after 30 days" might end in chunk 7
  - "will not be processed without CFO approval" starts chunk 8
  - RAG retrieves chunk 7 for "expense deadline" question
  - Answer: "30 days" (correct number, MISSING the consequence)
  - Employee submits late. Claim rejected. Blames the chatbot.
""")


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY 2: RecursiveCharacterTextSplitter (PRODUCTION STANDARD)
# ══════════════════════════════════════════════════════════════════════════
sep("STRATEGY 2 — RecursiveCharacterTextSplitter (Production Standard)")

recursive_splitter = RecursiveCharacterTextSplitter(
    chunk_size    = 400,
    chunk_overlap = 60,     # 15% — prevents boundary loss
    separators    = ["\n\n", "\n", ". ", " ", ""]
    # tries paragraph → line → sentence → word → character
)
recursive_chunks = recursive_splitter.split_documents(docs)

sizes = [len(c.page_content) for c in recursive_chunks]
print(f"  Chunks: {len(recursive_chunks)} | Avg: {sum(sizes)//len(sizes)} chars | Min: {min(sizes)} | Max: {max(sizes)}")

# Show clean boundary
print("\n  Clean boundary with overlap:\n")
print(f"  Chunk 2 ends:   ...{recursive_chunks[2].page_content[-80:]!r}")
print(f"  Chunk 3 starts:    {recursive_chunks[3].page_content[:80]!r}...")

print("""
  WHY THIS WORKS:
  - Tries \n\n first (paragraph break) — keeps related content together
  - Falls back to \n (line break), then ". " (sentence end)
  - Never splits mid-sentence unless chunk_size forces it
  - 60-char overlap ensures boundary sentences appear in both chunks
  - RULE: always start with this. Tune based on RAGAS scores.
""")


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY 3: Semantic Chunking (BEST QUALITY, SLOWER)
# ══════════════════════════════════════════════════════════════════════════
sep("STRATEGY 3 — SemanticChunker (Groups by Meaning)")

print("""  HOW IT WORKS:
  - Embeds every sentence individually
  - Measures cosine similarity between consecutive sentences
  - Splits where similarity drops (topic shift detected)
  - Result: each chunk covers ONE topic completely

  TechCorp use case:
  - Section 1.1 (Annual Leave) stays in one chunk
  - Section 1.2 (Sick Leave) stays in its own chunk
  - They never mix — even if both would fit in 400 chars together

  TRADE-OFF:
  - Requires an embedding API call for every sentence
  - 200 sentences in HR policy = 200 embedding calls at ingestion
  - Cost: ~Rs.0.05 per ingestion run (vs Rs.0.001 for Recursive)
  - 50x more expensive at ingestion but better retrieval precision

  WHEN TO USE:
  - Documents where topics shift frequently within sections
  - Long documents (50+ pages) where Recursive gives mixed chunks
  - When RAGAS context_precision score is below 0.70 with Recursive
""")

try:
    from langchain_experimental.text_splitter import SemanticChunker
    from langchain_openai import OpenAIEmbeddings

    api_key = os.environ.get("OPENAI_API_KEY","")
    if api_key:
        print("  Running SemanticChunker (makes embedding API calls)...")
        embeddings = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
        semantic_splitter = SemanticChunker(
            embeddings,
            breakpoint_threshold_type="percentile"
        )
        semantic_chunks = semantic_splitter.split_documents(docs)
        sizes_s = [len(c.page_content) for c in semantic_chunks]
        print(f"  Chunks: {len(semantic_chunks)} | Avg: {sum(sizes_s)//len(sizes_s)} chars")
        print(f"\n  First 3 semantic chunks (each = one complete topic):")
        for i, chunk in enumerate(semantic_chunks[:3]):
            print(f"    Chunk {i}: [{len(chunk.page_content)} chars] {chunk.page_content[:80]}...")
    else:
        print("  Skipped: No OPENAI_API_KEY found. Showing concept only.")
except ImportError:
    print("  Install: pip install langchain-experimental")
    print("  SemanticChunker requires langchain-experimental package.")


# ══════════════════════════════════════════════════════════════════════════
# STRATEGY 4: Parent-Child Retriever
# ══════════════════════════════════════════════════════════════════════════
sep("STRATEGY 4 — Parent-Child: Small Chunks for Search, Big for Context")

print("""  THE PROBLEM WITH SMALL CHUNKS:
  Chunk size 100 chars = very precise retrieval
  But the LLM sees only 100 chars — not enough context to answer fully

  THE PROBLEM WITH LARGE CHUNKS:
  Chunk size 1000 chars = lots of context
  But retrieval is imprecise — too much noise in each chunk

  PARENT-CHILD PATTERN SOLVES BOTH:
  - Small "child" chunks (100 chars) stored for precise embedding search
  - Large "parent" chunks (1000 chars) stored in a document store
  - Retrieval: search by child chunk (precise)
  - Response: return the parent chunk (full context)

  TechCorp example:
  Query: "What is the probation WFH policy?"
  Child chunk found: "Probation employees: WFH not permitted." (80 chars)
  Parent chunk returned: Full Section 2.1 WFH policy (800 chars)
  LLM sees: complete section with all rules and exceptions

  HOW TO USE:
""")

from langchain.storage import InMemoryStore
from langchain.retrievers import ParentDocumentRetriever
import chromadb
from langchain_community.vectorstores import Chroma
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# Use chromadb's built-in SentenceTransformer wrapper
# This avoids the deprecated LangChain HuggingFaceEmbeddings class
# and uses the already-downloaded model from M1/M2 sessions
_ef_local = SentenceTransformerEmbeddingFunction(
    model_name = "all-MiniLM-L6-v2"
)

# Wrap for LangChain compatibility
from langchain_community.embeddings import SentenceTransformerEmbeddings
try:
    embeddings_local = SentenceTransformerEmbeddings(model_name="all-MiniLM-L6-v2")
except Exception:
    # Fallback: use OpenAI embeddings if local model fails
    from langchain_openai import OpenAIEmbeddings
    embeddings_local = OpenAIEmbeddings(
        model   = "text-embedding-3-small",
        api_key = os.environ.get("OPENAI_API_KEY","")
    )
    print("  (Using OpenAI embeddings as fallback for ParentDocumentRetriever)")

# Child chunks: small, for search
child_splitter = RecursiveCharacterTextSplitter(
    chunk_size=200, chunk_overlap=20
)
# Parent chunks: large, for context
parent_splitter = RecursiveCharacterTextSplitter(
    chunk_size=800, chunk_overlap=80
)

vectorstore = Chroma(
    collection_name    = "parent_child_demo",
    embedding_function = embeddings_local,
)
docstore = InMemoryStore()

retriever = ParentDocumentRetriever(
    vectorstore    = vectorstore,
    docstore       = docstore,
    child_splitter = child_splitter,
    parent_splitter= parent_splitter,
)
retriever.add_documents(docs)

# Count what got stored
child_count = vectorstore._collection.count()
print(f"  Child chunks (embedded for search): {child_count}")
print(f"  Parent chunks (returned as context): stored in memory\n")

# Retrieve
results = retriever.invoke("What is the WFH policy for probation employees?")
print(f"  Query: 'What is the WFH policy for probation employees?'")
print(f"  Retrieved {len(results)} parent chunk(s)")
if results:
    print(f"  Parent chunk size: {len(results[0].page_content)} chars")
    print(f"  Content: {results[0].page_content[:200]}...")

print("""
  KEY INSIGHT:
  The embedding model searched 200-char child chunks (precise match).
  But we READ the 800-char parent chunk (full context for LLM).
  Best of both worlds.
""")


# ══════════════════════════════════════════════════════════════════════════
# COMPARISON: Same question across all strategies
# ══════════════════════════════════════════════════════════════════════════
sep("COMPARISON — Same Question, 4 Chunking Strategies")

import chromadb as _cdb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

ef = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
question = "What is the deadline for submitting expense claims and what happens if I miss it?"

print(f"  Question: {question}\n")
print(f"  {'Strategy':<25} {'Chunks':<8} {'Top result (first 100 chars)'}")
print("  " + "-"*80)

for strategy_name, chunks in [
    ("Fixed-size (no overlap)", fixed_chunks),
    ("Recursive (overlap=60)",  recursive_chunks),
]:
    db_temp  = _cdb.Client()
    try: db_temp.delete_collection("compare_temp")
    except: pass
    col = db_temp.get_or_create_collection("compare_temp",
        embedding_function=ef,
        metadata={"hnsw:space":"cosine"})
    col.add(
        ids       = [f"c{i}" for i in range(min(len(chunks),50))],
        documents = [c.page_content for c in chunks[:50]],
    )
    result = col.query(query_texts=[question], n_results=1)
    top    = result["documents"][0][0][:100] if result["documents"][0] else "No result"
    print(f"  {strategy_name:<25} {len(chunks):<8} {top}...")

print("\n  Rule of thumb:")
print("  - Start with RecursiveCharacterTextSplitter (chunk_size=400, overlap=60)")
print("  - Switch to SemanticChunker if RAGAS context_precision < 0.70")
print("  - Use ParentDocumentRetriever for long documents (50+ pages)")
print("  - NEVER use CharacterTextSplitter with overlap=0 in production\n")
print("  Next: D11_2_mmr_retrieval.py")
print("  -> Even with good chunking, top-3 retrieval often returns duplicate chunks")
print("  -> MMR (Maximum Marginal Relevance) solves this\n")