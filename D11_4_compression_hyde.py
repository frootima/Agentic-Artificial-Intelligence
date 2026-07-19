"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 11 · FILE 4 of 5                                           ║
║  Topic: Contextual Compression + HyDE                                      ║
║  Time:  0:37 to 0:50 (13 minutes)                                          ║
║  Run:   python D11_4_compression_hyde.py                                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Contextual Compression: extract only the relevant sentence(s)          ║
║  - LLMChainExtractor: uses LLM to compress retrieved chunks               ║
║  - EmbeddingsFilter: removes chunks below a similarity threshold          ║
║  - HyDE: Hypothetical Document Embeddings for zero-overlap queries        ║
║  - When to use each technique                                              ║
║                                                                              ║
║  REAL PROBLEMS SOLVED:                                                     ║
║  Compression: Retrieved chunk is 400 chars. The answer is in 1 sentence.  ║
║  LLM gets 399 chars of noise that dilutes the answer.                     ║
║  Compression extracts just the relevant sentence — cleaner context.       ║
║                                                                              ║
║  HyDE: Employee asks: "What happens to my laptop when I resign?"          ║
║  Policy says: "All company assets must be returned on last working day."  ║
║  "laptop" does not appear in the WFH section. Embedding misses it.        ║
║  HyDE generates a hypothetical answer first, then searches with that.    ║
║                                                                              ║
║  PREREQUISITE: Run D10_2_document_ingestion.py first                      ║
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

from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from langchain.retrievers import ContextualCompressionRetriever
from langchain.retrievers.document_compressors import (
    LLMChainExtractor,
    EmbeddingsFilter,
    DocumentCompressorPipeline,
)
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage

llm     = ChatOpenAI(model="gpt-4o-mini", temperature=0)
api_key = os.environ.get("OPENAI_API_KEY","")
DB_PATH = "./techcorp_hr_vectordb"

def sep(title):
    print(f"\n{'='*62}\n  {title}\n{'='*62}\n")

if not Path(DB_PATH).exists():
    print("ERROR: Run D10_2_document_ingestion.py first.")
    exit(1)

embeddings  = OpenAIEmbeddings(model="text-embedding-3-small", api_key=api_key)
vectorstore = Chroma(
    persist_directory  = DB_PATH,
    collection_name    = "techcorp_hr_policy",
    embedding_function = embeddings,
)


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: Noise in retrieved chunks
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Noise in Retrieved Chunks")

print("""  RETRIEVED CHUNK (400 chars):
  "1.1 Annual Leave
  All confirmed employees are entitled to 20 days of annual leave.
  Leave during probation is limited to 1 day per completed month.
  Unused annual leave can be carried forward up to 10 days.
  Leave applications must be submitted via the HR portal 3 days in advance.
  Annual leave cannot be encashed except upon resignation or retirement."

  QUESTION: "How many annual leave days do I get?"

  THE RELEVANT PART: "20 days of annual leave"  (4 words)
  THE NOISE: everything else (376 chars)

  When the LLM sees 5 sentences and only 1 is relevant:
  - Token cost is 5x higher than necessary
  - Other sentences may distract the LLM
  - At scale (1000 queries/day): significant cost difference

  CONTEXTUAL COMPRESSION extracts just the 1 relevant sentence.
  LLM sees: "employees are entitled to 20 days of annual leave"
  Clean. Precise. 5x cheaper.
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: LLMChainExtractor
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — LLMChainExtractor: LLM Compresses Retrieved Chunks")

compressor   = LLMChainExtractor.from_llm(llm)
base_retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

compression_retriever = ContextualCompressionRetriever(
    base_compressor = compressor,
    base_retriever  = base_retriever,
)

questions = [
    "How many annual leave days do confirmed employees get?",
    "What is the deadline for submitting expense claims?",
    "Can probation employees work from home?",
]

print("  Standard vs Compressed retrieval:\n")
for question in questions:
    # Standard
    standard = base_retriever.invoke(question)
    std_chars = sum(len(d.page_content) for d in standard)

    # Compressed
    compressed = compression_retriever.invoke(question)
    cmp_chars  = sum(len(d.page_content) for d in compressed) if compressed else 0

    print(f"  Q: {question}")
    print(f"  Standard:   {len(standard)} chunks, {std_chars} total chars")
    print(f"  Compressed: {len(compressed)} chunks, {cmp_chars} total chars  ({100-int(cmp_chars/std_chars*100) if std_chars else 0}% reduction)")
    if compressed:
        print(f"  Extracted:  '{compressed[0].page_content[:120]}'")
    print()

print("  KEY: Compression reduces context sent to LLM by 60-80%.")
print("  Fewer tokens = lower cost + more focused answer.\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: EmbeddingsFilter — cheaper compression
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — EmbeddingsFilter: Remove Low-Relevance Chunks")

print("""  LLMChainExtractor is accurate but costs an LLM call per chunk.
  EmbeddingsFilter is cheaper: uses cosine similarity to filter chunks.
  Any chunk with similarity below threshold is DROPPED entirely.
  No LLM call needed — pure vector math.\n""")

emb_filter = EmbeddingsFilter(
    embeddings                 = embeddings,
    similarity_threshold       = 0.76,  # drop chunks below this
)
filter_retriever = ContextualCompressionRetriever(
    base_compressor = emb_filter,
    base_retriever  = vectorstore.as_retriever(search_kwargs={"k": 5}),
)

question = "What is the notice period for resignation?"
standard_docs  = vectorstore.similarity_search(question, k=5)
filtered_docs  = filter_retriever.invoke(question)

print(f"  Q: '{question}'")
print(f"  Standard retrieval (k=5):           {len(standard_docs)} chunks returned")
print(f"  EmbeddingsFilter (threshold=0.76):  {len(filtered_docs)} chunks passed filter\n")
print("  Chunks that passed the filter:")
for doc in filtered_docs:
    print(f"    {doc.page_content[:100]}...")

print("""
  WHEN TO USE EmbeddingsFilter:
  - High-volume production (cost-sensitive)
  - Quick cleanup of irrelevant chunks without extra LLM calls
  - Combine with LLMChainExtractor for best results
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Pipeline — Filter then Extract
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Pipeline: Filter Then Extract (Production Pattern)")

print("  Production pattern: filter first (cheap), then extract (precise)\n")

pipeline_compressor = DocumentCompressorPipeline(
    transformers = [
        EmbeddingsFilter(embeddings=embeddings, similarity_threshold=0.72),
        LLMChainExtractor.from_llm(llm),
    ]
)
pipeline_retriever = ContextualCompressionRetriever(
    base_compressor = pipeline_compressor,
    base_retriever  = vectorstore.as_retriever(search_kwargs={"k": 5}),
)

question = "How much is the annual training budget per employee?"
result   = pipeline_retriever.invoke(question)

print(f"  Q: '{question}'")
print(f"  Pipeline result ({len(result)} chunks):")
for doc in result:
    print(f"    '{doc.page_content}'")

print("""
  PIPELINE FLOW:
  vectorstore.search(k=5) -> 5 chunks
  EmbeddingsFilter(0.72)  -> drops irrelevant chunks (e.g. 5 -> 2)
  LLMChainExtractor       -> extracts key sentence from each
  Final context: 1-2 sentences — exactly what the LLM needs
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 4: HyDE — Hypothetical Document Embeddings
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 4 — HyDE: Hypothetical Document Embeddings")

print("""  PROBLEM:
  Query: "What happens to my laptop when I resign?"
  Policy: "All company assets must be returned on the last working day."
  "laptop" != "company assets" in embedding space.
  Single query retrieval: misses this chunk.

  HyDE SOLUTION:
  Step 1: Ask LLM to write a HYPOTHETICAL policy answer to the question
          (even if it hallucinates — we use it only for embedding, not as the answer)
  Step 2: Embed the hypothetical answer (not the original question)
  Step 3: Search ChromaDB with the hypothetical answer embedding
          The hypothetical answer uses similar vocabulary to the actual policy
          -> better embedding match -> finds the right chunk
  Step 4: Retrieve the actual chunks. Answer from those (not from hypothetical).
""")

def hyde_rag(question: str) -> dict:
    """HyDE: generate hypothetical answer, search with it, answer from real docs."""

    # Step 1: Generate hypothetical answer
    hyp_response = llm.invoke([
        SystemMessage(content=(
            "You are a TechCorp HR policy document. "
            "Write a 2-sentence policy answer to the question. "
            "Use formal HR language. "
            "This is for retrieval purposes only — accuracy is not critical."
        )),
        HumanMessage(content=question)
    ])
    hypothetical_answer = hyp_response.content.strip()

    # Step 2: Search using hypothetical answer as query
    docs = vectorstore.similarity_search(hypothetical_answer, k=3)

    # Step 3: Build context from REAL retrieved docs
    context = "\n\n".join([d.page_content for d in docs])

    # Step 4: Answer from real context (not hypothetical)
    answer_chain = (
        ChatPromptTemplate.from_messages([
            ("system",
             "You are TechCorp HR assistant.\n"
             "Answer ONLY from the context below.\n"
             "If not in context: 'Not covered. Contact hr@techcorp.in'\n\n"
             "CONTEXT:\n{context}"),
            ("human", "{question}")
        ]) | llm | StrOutputParser()
    )
    answer = answer_chain.invoke({"context": context, "question": question})

    return {
        "hypothetical_answer": hypothetical_answer,
        "retrieved_chunks":    len(docs),
        "final_answer":        answer,
    }

# Test on questions with vocabulary mismatch
hyde_questions = [
    "What happens to my laptop when I resign?",
    "Can I get paid instead of taking my unused days off?",
    "What is the process when I get fired?",
]

print("  Testing HyDE on vocabulary-mismatch questions:\n")
for question in hyde_questions:
    result = hyde_rag(question)
    print(f"  Q: {question}")
    print(f"  Hypothetical: {result['hypothetical_answer'][:80]}...")
    print(f"  Final answer: {result['final_answer'][:150]}")
    print()


sep("SUMMARY — Compression + HyDE Decision Guide")
print("""  CONTEXTUAL COMPRESSION:
  Use when: retrieved chunks contain irrelevant sentences
  Cost: 1 extra LLM call per chunk (LLMChainExtractor)
  Cheaper option: EmbeddingsFilter (no LLM call)
  Best: DocumentCompressorPipeline (filter then extract)

  HyDE:
  Use when: user vocabulary does not match document vocabulary
  Cost: 1 extra LLM call per query (to generate hypothetical)
  Best for: questions about topics using different terminology

  COMBINE ALL FOUR:
  MMR + Multi-Query + Compression + HyDE = Advanced RAG stack
  RAGAS scores tell you which combination your system needs (Day 14)

  Next: D11_5_reranking.py
  -> Retrieved 10 chunks but only top-3 sent to LLM
  -> Cohere cross-encoder reorders them so the BEST 3 are chosen
""")
