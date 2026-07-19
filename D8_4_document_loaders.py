"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 8 · FILE 4 of 5                                            ║
║  Topic: Document Loaders + Text Splitters                                  ║
║  Time:  0:35 to 0:47 (12 minutes)                                          ║
║  Run:   python D8_4_document_loaders.py                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - TextLoader    — load .txt files (HR policy)                             ║
║  - CSVLoader     — load CSV (one Document per row)                         ║
║  - WebBaseLoader — load any URL                                            ║
║  - RecursiveCharacterTextSplitter — smart chunking                         ║
║  - Why chunk_overlap matters (prevents context loss)                       ║
║  - Why chunking directly affects RAG quality                               ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp HR policy is 8,500 chars — too long to put in one LLM context.   ║
║  We need to split it into searchable chunks for RAG.                       ║
║  Wrong chunking = wrong retrieval = hallucinated HR answers.               ║
║                                                                              ║
║  FILES NEEDED (in same folder):                                            ║
║  techcorp_hr_policy_2025.txt     ← HR policy document                     ║
║  techcorp_support_tickets.csv    ← 15 support tickets                      ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-core openai python-dotenv                              ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")

# ── Check data files exist ─────────────────────────────────────────────────
HR_FILE      = Path(__file__).parent / "techcorp_hr_policy_2025.txt"
TICKETS_FILE = Path(__file__).parent / "techcorp_support_tickets.csv"

for f in [HR_FILE, TICKETS_FILE]:
    if not f.exists():
        print(f"ERROR: {f.name} not found in {f.parent}")
        print("Download both data files from the module2 folder.")
        exit(1)


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: What is a Document?
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — What is a LangChain Document?")

print("""  Every loader returns a list of Document objects.
  Each Document has two things:

  doc.page_content  → the actual text
  doc.metadata      → info about the source

  Example:
    Document(
        page_content = "Annual leave: 20 days for confirmed employees...",
        metadata     = {"source": "techcorp_hr_policy_2025.txt"}
    )

  This standard format means:
  → Same downstream code works for PDFs, CSVs, web pages, Notion, S3
  → Metadata lets you filter by source in vector DB queries
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: TextLoader — HR Policy document
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — TextLoader: Load HR Policy")

from langchain_community.document_loaders import TextLoader

loader   = TextLoader(str(HR_FILE), encoding="utf-8")
hr_docs  = loader.load()

doc = hr_docs[0]
print(f"  File:     {HR_FILE.name}")
print(f"  Size:     {HR_FILE.stat().st_size:,} bytes")
print(f"  Chars:    {len(doc.page_content):,}")
print(f"  Tokens:   ~{len(doc.page_content)//4:,} (estimate)")
print(f"  Metadata: {doc.metadata}\n")

print(f"  First 300 chars of content:")
print(f"  {doc.page_content[:300]}\n")

print(f"  Last 200 chars of content:")
print(f"  {doc.page_content[-200:]}\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: RecursiveCharacterTextSplitter — smart chunking
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — RecursiveCharacterTextSplitter")

from langchain.text_splitter import RecursiveCharacterTextSplitter

print("""  WHY chunk? The HR policy is ~2,100 tokens.
  If a user asks "how many sick days?" — we don't send all 2,100 tokens to the LLM.
  We send only the 2-3 chunks that are about sick leave.
  This is RAG — and chunking is the step that makes it possible.\n""")

# GOOD chunking — production standard
good_splitter = RecursiveCharacterTextSplitter(
    chunk_size    = 500,    # ~375 tokens per chunk (safe for gpt-4o-mini)
    chunk_overlap = 50,     # 50 chars of overlap between consecutive chunks
    separators    = ["\n\n", "\n", ". ", " ", ""]
    # tries \n\n first (paragraph), then \n (line), then ". " (sentence)
    # falls back to space and single char only if needed
)

chunks = good_splitter.split_documents(hr_docs)
sizes  = [len(c.page_content) for c in chunks]

print(f"  Total chunks:  {len(chunks)}")
print(f"  Avg size:      {sum(sizes)//len(sizes)} chars (~{sum(sizes)//len(sizes)//4} tokens)")
print(f"  Min size:      {min(sizes)} chars")
print(f"  Max size:      {max(sizes)} chars\n")

print("  First 3 chunks:\n")
for i, chunk in enumerate(chunks[:3]):
    print(f"  ── Chunk {i} [{len(chunk.page_content)} chars] ──")
    print(f"  {chunk.page_content[:180]}...")
    print()

# ── Explain chunk_overlap visually ────────────────────────────────────────
print("  WHY chunk_overlap = 50?\n")
print(f"  End of chunk 2: ...{chunks[1].page_content[-60:]!r}")
print(f"  Start of chunk 3: {chunks[2].page_content[:60]!r}...\n")
print("  See the overlap? The last ~50 chars of chunk 2")
print("  appear again at the start of chunk 3.")
print("  This prevents an answer being CUT OFF at a chunk boundary.\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Bad chunking vs Good chunking — the difference
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Bad vs Good Chunking")

# Bad: CharacterTextSplitter splits at fixed char count regardless
from langchain.text_splitter import CharacterTextSplitter

bad_splitter = CharacterTextSplitter(
    chunk_size    = 500,
    chunk_overlap = 0,
    separator     = ""  # splits anywhere — mid-sentence, mid-word
)
bad_chunks = bad_splitter.split_documents(hr_docs)

print("  BAD chunking (CharacterTextSplitter, no overlap):")
print(f"  Chunk 3 ends with: ...{bad_chunks[2].page_content[-80:]!r}")
print(f"  Chunk 4 starts:    {bad_chunks[3].page_content[:80]!r}...")
print("  ↑ Sentence broken mid-thought. RAG retrieval will miss this answer.\n")

print("  GOOD chunking (RecursiveCharacterTextSplitter, overlap=50):")
print(f"  Chunk 3 ends with: ...{chunks[2].page_content[-80:]!r}")
print(f"  Chunk 4 starts:    {chunks[3].page_content[:80]!r}...")
print("  ↑ Clean boundary. Overlap ensures continuity.\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 4: CSVLoader — support tickets
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 4 — CSVLoader: One Document Per Row")

from langchain_community.document_loaders.csv_loader import CSVLoader

csv_loader   = CSVLoader(file_path=str(TICKETS_FILE), encoding="utf-8")
ticket_docs  = csv_loader.load()

print(f"  File:     {TICKETS_FILE.name}")
print(f"  Tickets:  {len(ticket_docs)} documents (one per CSV row)\n")

print("  First ticket document:")
print(f"  page_content:\n  {ticket_docs[0].page_content[:300]}\n")
print(f"  metadata: {ticket_docs[0].metadata}\n")

print("  IMPORTANT: Each CSV column becomes a line in page_content.")
print("  Metadata includes source filename and row number.")
print("  In Day 11 — each row will become a searchable document in ChromaDB.\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 5: WebBaseLoader — live URL
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 5 — WebBaseLoader: Load Any URL")

print("  Use case: TechCorp wants to RAG-enable their public documentation site.")
print("  WebBaseLoader fetches the page, strips HTML, returns clean text.\n")

try:
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from langchain_community.document_loaders import WebBaseLoader
        web_loader = WebBaseLoader("https://python.langchain.com/docs/introduction/")
        web_docs   = web_loader.load()
    print(f"  URL loaded successfully")
    print(f"  Content length: {len(web_docs[0].page_content):,} chars")
    print(f"  Metadata: {web_docs[0].metadata}")
    print(f"  First 200 chars: {web_docs[0].page_content[:200]}\n")
except Exception as e:
    print(f"  Web load skipped (network unavailable): {type(e).__name__}")
    print("  In production: runs fine. Requires internet connection.\n")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — Loader and Splitter Decisions")

print("""  LOADERS — which to use:
  TextLoader          → .txt files
  PyPDFLoader         → PDF files (pip install pypdf)
  CSVLoader           → CSV files (one Document per row)
  WebBaseLoader       → Any URL
  NotionDirectoryLoader → Notion workspace export
  DirectoryLoader     → Entire folder of files

  SPLITTER — always use RecursiveCharacterTextSplitter:
  chunk_size    = 500    (adjust based on your model's context window)
  chunk_overlap = 50     (NEVER set to 0 in production)
  separators    = ["\\n\\n", "\\n", ". ", " "]

  RULES:
  ✓ Always set chunk_overlap > 0 (use 10% of chunk_size as minimum)
  ✓ Test retrieval quality after changing chunk_size
  ✓ Smaller chunks = more precise retrieval, less context per chunk
  ✓ Larger chunks = more context, but retrieval less specific

  Next file: D8_5_full_pipeline.py
  → Combines all 4 files: load CSV + classify all 15 tickets + cost report
""")
