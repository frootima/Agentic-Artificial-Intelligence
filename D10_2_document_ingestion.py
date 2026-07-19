"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 10 · FILE 2 of 5                                           ║
║  Topic: Document Ingestion Pipeline — Load, Chunk, Embed, Store            ║
║  Time:  0:10 to 0:25 (15 minutes)                                          ║
║  Run:   python D10_2_document_ingestion.py                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Load HR policy from text file                                           ║
║  - Chunk with RecursiveCharacterTextSplitter (production settings)        ║
║  - Generate embeddings with OpenAI text-embedding-3-small                 ║
║  - Store in PersistentClient ChromaDB (survives restart)                  ║
║  - Batch upsert with progress tracking                                    ║
║  - Verify ingestion with sample queries                                   ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  This is the INDEXING step — run once when the HR policy is updated.      ║
║  Once indexed, all employee questions go through retrieval only.          ║
║  In production: triggered by a webhook when HR uploads new policy.        ║
║                                                                              ║
║  FILES NEEDED:                                                             ║
║  techcorp_hr_policy_2025.txt  (in same folder)                            ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-core openai chromadb python-dotenv tiktoken           ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, time, json
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")

HR_FILE = Path(__file__).parent / "techcorp_hr_policy_2025.txt"
DB_PATH = "./techcorp_hr_vectordb"

if not HR_FILE.exists():
    print(f"ERROR: {HR_FILE.name} not found.")
    exit(1)


# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Load the document
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 1 — Load HR Policy Document")

start = time.time()

loader  = TextLoader(str(HR_FILE), encoding="utf-8")
docs    = loader.load()
doc     = docs[0]

print(f"  File:             {HR_FILE.name}")
print(f"  File size:        {HR_FILE.stat().st_size:,} bytes")
print(f"  Character count:  {len(doc.page_content):,}")
print(f"  Estimated tokens: ~{len(doc.page_content)//4:,}")
print(f"  Sections found:   {doc.page_content.count('SECTION')}")
print(f"  Load time:        {time.time()-start:.2f}s\n")

# Show document structure
print("  Document structure:")
for line in doc.page_content.split('\n'):
    if line.startswith('SECTION') or line.startswith('━'):
        print(f"  {line[:70]}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2: Chunk the document
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 2 — Chunk with RecursiveCharacterTextSplitter")

print("""  PRODUCTION CHUNKING DECISION:
  chunk_size = 400 chars (~300 tokens)
  → Small enough for precise retrieval
  → Large enough to contain complete policy clauses
  chunk_overlap = 60 chars (~45 tokens)
  → ~15% of chunk size (production standard)
  → Ensures policy sentences at chunk boundaries are not lost\n""")

splitter = RecursiveCharacterTextSplitter(
    chunk_size    = 400,
    chunk_overlap = 60,
    separators    = ["\n\n", "\n", ". ", " ", ""],
    length_function = len,
)

chunks = splitter.split_documents(docs)

# Add rich metadata to each chunk
for i, chunk in enumerate(chunks):
    # Detect which section this chunk belongs to
    section = "General"
    for line in chunk.page_content.split('\n'):
        if line.strip().startswith('SECTION') or line.strip().startswith('1.') or line.strip().startswith('2.'):
            section = line.strip()[:50]
            break

    chunk.metadata.update({
        "chunk_id":    f"hr_chunk_{i:03d}",
        "chunk_index": i,
        "section":     section,
        "source":      HR_FILE.name,
        "doc_type":    "hr_policy",
        "company":     "TechCorp India",
        "version":     "2025",
        "char_count":  len(chunk.page_content),
    })

sizes = [len(c.page_content) for c in chunks]
print(f"  Total chunks:    {len(chunks)}")
print(f"  Avg chunk size:  {sum(sizes)//len(sizes)} chars")
print(f"  Min chunk size:  {min(sizes)} chars")
print(f"  Max chunk size:  {max(sizes)} chars")
print(f"  Est. total tokens to embed: ~{sum(sizes)//4:,}\n")

print("  Sample chunks:\n")
for i in [0, 5, 10, 15]:
    if i < len(chunks):
        c = chunks[i]
        print(f"  Chunk {i:3d} [{c.metadata['section'][:30]:<30}] {c.page_content[:80]}...")


# ══════════════════════════════════════════════════════════════════════════
# STEP 3: Set up ChromaDB with OpenAI embeddings
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 3 — Set Up Persistent ChromaDB")

import shutil

# Clean up previous run for demo reproducibility
if Path(DB_PATH).exists():
    shutil.rmtree(DB_PATH)
    print(f"  Cleaned previous DB at {DB_PATH}")

api_key = os.environ.get("OPENAI_API_KEY","")

# Use ChromaDB's built-in OpenAI embedding function
embedding_fn = OpenAIEmbeddingFunction(
    api_key    = api_key,
    model_name = "text-embedding-3-small"
)

db = chromadb.PersistentClient(path=DB_PATH)
collection = db.get_or_create_collection(
    name               = "techcorp_hr_policy",
    embedding_function = embedding_fn,
    metadata           = {
        "hnsw:space":   "cosine",
        "description":  "TechCorp India HR Policy 2025",
    }
)

print(f"  ChromaDB created at: {DB_PATH}/")
print(f"  Collection: techcorp_hr_policy")
print(f"  Embedding model: text-embedding-3-small (1536 dimensions)\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 4: Ingest chunks in batches
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 4 — Batch Ingest All Chunks")

print(f"  Ingesting {len(chunks)} chunks in batches of 10...\n")

BATCH_SIZE = 10
start_embed = time.time()
total_chars = 0

for batch_start in range(0, len(chunks), BATCH_SIZE):
    batch       = chunks[batch_start : batch_start + BATCH_SIZE]
    batch_end   = min(batch_start + BATCH_SIZE, len(chunks))

    collection.upsert(
        ids       = [c.metadata["chunk_id"] for c in batch],
        documents = [c.page_content         for c in batch],
        metadatas = [c.metadata             for c in batch],
    )
    total_chars += sum(len(c.page_content) for c in batch)

    print(f"  Batch {batch_start//BATCH_SIZE + 1}: chunks {batch_start}-{batch_end-1} ✓")

embed_time   = time.time() - start_embed
est_tokens   = total_chars // 4
est_cost_usd = est_tokens * 0.00000002   # text-embedding-3-small pricing
est_cost_inr = est_cost_usd * 83

print(f"\n  ✅ Ingestion complete")
print(f"  Chunks stored:     {collection.count()}")
print(f"  Embed time:        {embed_time:.1f}s")
print(f"  Tokens embedded:   ~{est_tokens:,}")
print(f"  Embedding cost:    ${est_cost_usd:.6f} USD = Rs.{est_cost_inr:.4f}")
print(f"\n  THIS IS A ONE-TIME COST.")
print(f"  HR policy is indexed once. Queried thousands of times.")
print(f"  Re-index only when policy is updated (monthly at TechCorp).\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 5: Verify ingestion with test queries
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 5 — Verify Retrieval Quality")

print("  Running 5 test queries against the indexed HR policy:\n")

test_queries = [
    ("Leave",      "How many sick days do employees get per year?"),
    ("WFH",        "What are the work from home rules for new joiners?"),
    ("Expense",    "How do I claim travel reimbursement for a business trip?"),
    ("Separation", "What is the notice period for resignation?"),
    ("Performance","When is the annual performance appraisal conducted?"),
]

print(f"  {'Topic':<12} {'Query':<50} Top Result Preview")
print("  " + "─"*100)

for topic, query in test_queries:
    results = collection.query(
        query_texts = [query],
        n_results   = 2
    )
    top_doc  = results["documents"][0][0]
    top_dist = results["distances"][0][0]
    sim      = round(max(0.0, 1 - top_dist), 3)

    print(f"  {topic:<12} {query[:48]:<50}")
    print(f"             [{sim}] {top_doc[:80]}...")
    print()


# ══════════════════════════════════════════════════════════════════════════
# STEP 6: Show what is stored in ChromaDB
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 6 — What Is Stored in ChromaDB")

print(f"  Collection: techcorp_hr_policy")
print(f"  Documents:  {collection.count()}")
print(f"  Location:   {DB_PATH}/\n")

# Show a few stored items
sample = collection.get(ids=["hr_chunk_000", "hr_chunk_010", "hr_chunk_020"])
print("  Sample stored documents:")
for i, (doc_id, doc, meta) in enumerate(zip(
    sample["ids"],
    sample["documents"],
    sample["metadatas"]
)):
    print(f"\n  ID:       {doc_id}")
    print(f"  Section:  {meta.get('section','?')[:50]}")
    print(f"  Content:  {doc[:100]}...")
    print(f"  Metadata: chunk_index={meta.get('chunk_index')} chars={meta.get('char_count')}")


# Save ingestion report
report = {
    "ingestion_run":  time.strftime("%Y-%m-%d %H:%M:%S"),
    "source_file":    HR_FILE.name,
    "total_chunks":   len(chunks),
    "stored_in_db":   collection.count(),
    "db_path":        DB_PATH,
    "embedding_model":"text-embedding-3-small",
    "est_tokens":     est_tokens,
    "est_cost_inr":   round(est_cost_inr, 6),
    "embed_time_sec": round(embed_time, 2),
}

with open("ingestion_report.json", "w") as f:
    json.dump(report, f, indent=2)

print(f"\n  ✓ Ingestion report saved: ingestion_report.json")
print(f"  ✓ Vector DB saved: {DB_PATH}/")
print(f"\n  Next: D10_3_retrieval_chain.py")
print(f"  → Build the retrieval chain that queries this ChromaDB")
print(f"  → Answer HR questions from retrieved chunks\n")
