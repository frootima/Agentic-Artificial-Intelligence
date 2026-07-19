"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 11 · FILE 2 of 5                                           ║
║  Topic: MMR — Maximum Marginal Relevance Retrieval                         ║
║  Time:  0:12 to 0:25 (13 minutes)                                          ║
║  Run:   python D11_2_mmr_retrieval.py                                      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why top-k similarity retrieval returns redundant chunks                 ║
║  - MMR: balance relevance AND diversity in retrieved results               ║
║  - lambda_mult parameter: 0=max diversity, 1=max relevance                ║
║  - Side-by-side: similarity_search vs MMR on same question                ║
║  - When MMR helps and when it does not                                     ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  Query: "Tell me about TechCorp leave policies"                            ║
║  Top-3 similarity: returns 3 chunks from Section 1.1 Annual Leave         ║
║  All 3 say almost the same thing. Sick leave, casual leave: missing.       ║
║  Employee asks about sick leave. Bot answers "I don't know" — but the      ║
║  information IS in the database, just not retrieved.                       ║
║  MMR fixes this: retrieves Annual Leave + Sick Leave + Casual Leave.      ║
║                                                                              ║
║  PREREQUISITE: Run D10_2_document_ingestion.py first (builds ChromaDB)    ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           chromadb python-dotenv                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings

llm     = ChatOpenAI(model="gpt-4o-mini", temperature=0)
api_key = os.environ.get("OPENAI_API_KEY","")
DB_PATH = "./techcorp_hr_vectordb"

def sep(title):
    print(f"\n{'='*62}\n  {title}\n{'='*62}\n")

if not Path(DB_PATH).exists():
    print("ERROR: Run D10_2_document_ingestion.py first to build the vector DB.")
    exit(1)


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: The Redundancy Problem
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Why Top-K Returns Redundant Chunks")

print("""  Standard similarity search returns the k MOST SIMILAR chunks.

  Problem: similar chunks often say the SAME thing.

  Query: "Tell me about TechCorp leave policies"
  Section 1.1 annual leave text appears in chunks 3, 4, and 5
  (because we have chunk_overlap=60 — each chunk contains some of the same text)

  Top-3 similarity result:
    Chunk 3: "Annual leave: 20 days for confirmed employees..."
    Chunk 4: "Annual leave: carry forward up to 10 days..."   <- different but same section
    Chunk 5: "Annual leave: apply 3 days in advance..."      <- different but same section

  All 3 are about annual leave. Sick leave: nowhere in sight.

  THE LLM SEES:
  - 3 chunks all about annual leave
  - No sick leave information
  - Employee asks: "How many sick days do I get?"
  - LLM: "Not covered in the provided context" -- WRONG

  MMR FIXES THIS:
  After selecting chunk 3 (most relevant):
  - Chunk 4 is penalised because it is similar to chunk 3
  - A different section (sick leave) is promoted instead
  - Result: Annual Leave chunk + Sick Leave chunk + Casual Leave chunk
  - Employee asks about sick days. LLM has the right context.
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Standard similarity vs MMR — side by side
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Standard Similarity vs MMR Side-by-Side")

# Load vector store via LangChain (needed for MMR)
embeddings    = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
vectorstore   = Chroma(
    persist_directory  = DB_PATH,
    collection_name    = "techcorp_hr_policy",
    embedding_function = embeddings,
)

question = "Tell me about TechCorp leave policies"
print(f"  Query: '{question}'\n")

# Standard similarity search
standard_results = vectorstore.similarity_search(question, k=3)
print("  STANDARD similarity_search (k=3):")
for i, doc in enumerate(standard_results, 1):
    print(f"    [{i}] {doc.page_content[:90]}...")
print()

# MMR retrieval
mmr_results = vectorstore.max_marginal_relevance_search(
    question,
    k          = 3,       # return 3 chunks
    fetch_k    = 15,      # fetch 15 first, then diversify down to 3
    lambda_mult= 0.5      # 0=max diversity, 1=max relevance, 0.5=balanced
)
print("  MMR max_marginal_relevance_search (k=3, lambda=0.5):")
for i, doc in enumerate(mmr_results, 1):
    print(f"    [{i}] {doc.page_content[:90]}...")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: lambda_mult explained
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — lambda_mult: Tuning Relevance vs Diversity")

print("""  lambda_mult controls the trade-off:

  lambda_mult = 1.0  -> pure similarity (same as standard search)
  lambda_mult = 0.5  -> balanced (production default)
  lambda_mult = 0.0  -> maximum diversity (may return less relevant chunks)

  FORMULA for each candidate chunk:
  MMR score = lambda * similarity(chunk, query)
             - (1-lambda) * max_similarity(chunk, already_selected)

  When lambda=0.5:
  A chunk that is 80% similar to query but 90% similar to already-selected
  is penalised more than a chunk that is 65% similar to query but only 20%
  similar to already-selected.

  The second chunk gets selected because it adds NEW information.
""")

print("  Testing different lambda values on same query:\n")
for lam in [0.0, 0.3, 0.5, 0.7, 1.0]:
    results = vectorstore.max_marginal_relevance_search(
        question, k=3, fetch_k=15, lambda_mult=lam
    )
    sections = [doc.page_content[:40] for doc in results]
    print(f"  lambda={lam}: {sections}")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Real impact on RAG answer quality
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Real Answer Quality: Standard vs MMR")

RAG_SYSTEM = (
    "You are TechCorp HR assistant.\n"
    "Answer ONLY from the context below.\n"
    "If not in context: 'Not covered. Contact hr@techcorp.in'\n\n"
    "CONTEXT:\n{context}"
)

def rag_with_retrieval(question, retrieval_type="standard"):
    if retrieval_type == "standard":
        docs = vectorstore.similarity_search(question, k=3)
    else:
        docs = vectorstore.max_marginal_relevance_search(
            question, k=3, fetch_k=15, lambda_mult=0.5
        )
    context = "\n\n".join([d.page_content for d in docs])
    chain   = (
        ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM),
            ("human",  "{question}")
        ]) | llm | StrOutputParser()
    )
    return chain.invoke({"context": context, "question": question})

# This question requires MULTIPLE sections to answer fully
test_question = "Summarise all the different types of leave TechCorp employees get."

print(f"  Question: '{test_question}'\n")

print("  STANDARD retrieval answer:")
std_answer = rag_with_retrieval(test_question, "standard")
print(f"  {std_answer}\n")

print("  MMR retrieval answer:")
mmr_answer = rag_with_retrieval(test_question, "mmr")
print(f"  {mmr_answer}\n")

print("  KEY OBSERVATION:")
print("  Standard: likely only covers Annual Leave (3 similar chunks from S1.1)")
print("  MMR: covers Annual + Sick + Casual leave (3 diverse chunks)")
print("  MMR is ALWAYS better for broad questions covering multiple policy areas.\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 4: When MMR does NOT help
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 4 — When MMR Does NOT Help")

print("""  MMR hurts retrieval quality when:

  1. Very specific question (one correct chunk exists)
     Q: "What is the exact number of sick days?"
     Standard: finds the sick leave section perfectly.
     MMR with lambda=0.5: may promote a different section to "add diversity"
     even though the sick leave section IS the right answer.
     -> Use lambda_mult=0.7 or 0.8 for specific factual questions.

  2. Short documents (under 20 chunks)
     Not enough chunks to diversify from.
     MMR may behave identically to standard search.

  RULE OF THUMB:
  - Broad questions ("summarise all leave types") -> MMR lambda=0.5
  - Specific factual questions ("how many sick days?") -> standard OR MMR lambda=0.7
  - Default for production: MMR lambda=0.5 (covers both reasonably well)
""")


# ══════════════════════════════════════════════════════════════════════════
# Summary
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — MMR in Production")

print("""  WHEN TO USE MMR:
  - Documents with repeated content across sections
  - Questions that span multiple topics
  - When standard retrieval gives redundant chunks

  PARAMETERS:
  k          = 3 to 5  (how many chunks to return)
  fetch_k    = k * 5   (fetch more, then diversify — always set this)
  lambda_mult= 0.5     (production default — balanced)

  CODE:
  vectorstore.max_marginal_relevance_search(
      query,
      k           = 4,
      fetch_k     = 20,
      lambda_mult = 0.5,
  )

  Next: D11_3_multi_query_retriever.py
  -> What if the user's question is too vague to match any chunk?
  -> Multi-query generates 3 versions of the question automatically
""")
