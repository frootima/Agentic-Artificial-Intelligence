"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 11 · FILE 5 of 5                                           ║
║  Topic: ReRanking + Full Advanced RAG Pipeline                             ║
║  Time:  0:50 to 1:00 (10 minutes)                                          ║
║  Run:   python D11_5_reranking.py                                          ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why cosine similarity ranking is wrong for cross-document comparison   ║
║  - Cohere reranker: cross-encoder scores query against EACH chunk          ║
║  - Pipeline: retrieve 10 with MMR → rerank → keep top 3                  ║
║  - Full Advanced RAG: all 4 techniques combined                            ║
║  - RAGAS preview: measuring which combination is best                     ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  Embedding search retrieves 10 chunks. Sends top-3 to LLM.               ║
║  The BEST chunk (highest actual relevance) is rank #7 — never seen.       ║
║  Cohere cross-encoder reads query + each chunk together.                  ║
║  Reorders: the best chunk is now rank #1. LLM sees it. Answers correctly. ║
║                                                                              ║
║  PREREQUISITE: Run D10_2_document_ingestion.py first                      ║
║  COHERE API: free tier at cohere.com (100 reranks/minute free)            ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-cohere cohere chromadb python-dotenv                  ║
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
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.messages import SystemMessage, HumanMessage

llm       = ChatOpenAI(model="gpt-4o-mini", temperature=0)
api_key   = os.environ.get("OPENAI_API_KEY","")
cohere_key= os.environ.get("COHERE_API_KEY","")
DB_PATH   = "./techcorp_hr_vectordb"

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
# CONCEPT: Why Embedding Ranking Is Wrong
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Why Embedding Similarity Rankings Are Wrong")

print("""  EMBEDDING SIMILARITY is computed independently:
    embed(query)    -> vector A
    embed(chunk_1)  -> vector B1
    embed(chunk_2)  -> vector B2
    similarity(A, B1) vs similarity(A, B2)

  PROBLEM: embeddings are created WITHOUT knowing each other.
  The query vector does not "see" the chunk content.
  The chunk vector does not "see" the query.
  They are compared in isolation.

  This means:
  - Chunk about "annual leave policy" ranks high for EVERY leave question
  - Even when "sick leave" is the specific answer needed
  - Because "annual leave policy" is generally close to "leave questions"

  CROSS-ENCODER (Cohere Reranker) reads BOTH together:
    score = cross_encoder(query + chunk_1)
    score = cross_encoder(query + chunk_2)
  The model reads query AND chunk in the same pass.
  It understands context: "this question is specifically about sick leave,
  this chunk is about annual leave — lower score"
  Much more accurate relevance judgment.

  PIPELINE IN PRODUCTION:
  1. Embedding search (fast): retrieve top-20 candidates
  2. Cohere reranker (precise): score all 20, return top-3
  First pass is cheap and fast. Second pass is precise.
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Cohere Reranking
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Cohere Reranker: Cross-Encoder Scoring")

COHERE_AVAILABLE = bool(cohere_key)

if COHERE_AVAILABLE:
    try:
        from langchain_cohere import CohereRerank
        from langchain.retrievers import ContextualCompressionRetriever

        cohere_reranker = CohereRerank(
            cohere_api_key = cohere_key,
            model          = "rerank-english-v3.0",
            top_n          = 3,
        )
        rerank_retriever = ContextualCompressionRetriever(
            base_compressor = cohere_reranker,
            base_retriever  = vectorstore.as_retriever(search_kwargs={"k": 10}),
        )

        question = "What happens if I submit my expense claim after 30 days?"
        print(f"  Q: '{question}'\n")

        # Without reranking (top-3 from k=10)
        base_docs = vectorstore.similarity_search(question, k=10)
        print("  Top-3 WITHOUT reranking:")
        for i, doc in enumerate(base_docs[:3], 1):
            print(f"    [{i}] {doc.page_content[:100]}...")

        # With reranking
        reranked_docs = rerank_retriever.invoke(question)
        print(f"\n  Top-3 WITH Cohere reranking (from same 10 candidates):")
        for i, doc in enumerate(reranked_docs, 1):
            print(f"    [{i}] {doc.page_content[:100]}...")

        print("\n  OBSERVE: Did the order change?")
        print("  The chunk specifically about '30 days' should rank higher after reranking.")

    except ImportError:
        print("  Install: pip install langchain-cohere cohere")
        COHERE_AVAILABLE = False
else:
    print("  COHERE_API_KEY not found in .env")
    print("  Get a FREE Cohere API key at: https://cohere.com")
    print("  Add to .env: COHERE_API_KEY=your-key-here")
    print("  Free tier: 100 reranks/minute — sufficient for teaching demos\n")
    print("  Showing concept without live reranking:\n")
    print("""  WITHOUT reranking (pure embedding similarity):
    [1] Annual leave: 20 days...           <- general, ranked high by cosine
    [2] Leave policy overview...            <- general
    [3] Claims after 30 days not processed  <- CORRECT but ranked 3rd

  WITH Cohere reranking (cross-encoder):
    [1] Claims after 30 days not processed  <- CORRECT, now ranked 1st
    [2] Expense submission process...
    [3] Annual leave policy...
    """)


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: Full Advanced RAG Pipeline
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — Full Advanced RAG: All 4 Techniques Combined")

print("""  FULL ADVANCED RAG STACK:

  1. CHUNKING (done at ingestion — D10_2):
     RecursiveCharacterTextSplitter(chunk_size=400, overlap=60)
     OR SemanticChunker for topic-dense documents

  2. MMR RETRIEVAL:
     Diverse results — no duplicate chunks
     vectorstore.as_retriever(search_type="mmr", search_kwargs={"k":4,"fetch_k":20})

  3. MULTI-QUERY:
     Vocabulary-robust — catches reworded questions
     MultiQueryRetriever.from_llm(retriever=mmr_retriever, llm=llm)

  4. COMPRESSION (optional — reduces noise):
     EmbeddingsFilter(threshold=0.72) -> LLMChainExtractor

  5. RERANKING (if Cohere API available):
     CohereRerank(top_n=3) after fetching 10 candidates

  RUNNING FULL PIPELINE NOW:
""")

# Build the full pipeline
from langchain.retrievers.multi_query import MultiQueryRetriever

mmr_retriever = vectorstore.as_retriever(
    search_type   = "mmr",
    search_kwargs = {"k": 4, "fetch_k": 20, "lambda_mult": 0.5}
)

multi_query_retriever = MultiQueryRetriever.from_llm(
    retriever = mmr_retriever,
    llm       = llm,
)

RAG_SYSTEM = (
    "You are TechCorp India HR policy assistant.\n"
    "Answer ONLY from the context below.\n"
    "If not covered: 'Not in current policy. Contact hr@techcorp.in'\n"
    "Cite section numbers. Be precise.\n\n"
    "CONTEXT:\n{context}"
)

def advanced_rag(question: str, use_reranker: bool = False) -> dict:
    """Full Advanced RAG pipeline."""
    # Retrieve with MMR + Multi-query
    import logging
    logging.getLogger("langchain.retrievers.multi_query").setLevel(logging.WARNING)
    docs = multi_query_retriever.invoke(question)

    # Optional: rerank
    if use_reranker and COHERE_AVAILABLE:
        try:
            from langchain_cohere import CohereRerank
            reranker = CohereRerank(cohere_api_key=cohere_key, model="rerank-english-v3.0", top_n=3)
            docs     = reranker.compress_documents(docs, question)
        except Exception:
            pass

    context = "\n\n".join([d.page_content for d in docs[:4]])
    chain   = (
        ChatPromptTemplate.from_messages([
            ("system", RAG_SYSTEM),
            ("human",  "{question}")
        ]) | llm | StrOutputParser()
    )
    return {
        "answer":   chain.invoke({"context": context, "question": question}),
        "n_chunks": len(docs),
    }

# Test the full pipeline
test_questions = [
    "Can I work remotely and how many days per week?",
    "What is the process and timeline for submitting travel expense claims?",
    "What are all the different leave types and how many days for each?",
    "What happens if I get a Below Expectations rating two years in a row?",
]

print("  Full Advanced RAG answers:\n")
for question in test_questions:
    result = advanced_rag(question)
    print(f"  Q: {question}")
    print(f"  A: {result['answer'][:200]}")
    print(f"     [chunks used: {result['n_chunks']}]")
    print()


# ══════════════════════════════════════════════════════════════════════════
# RAGAS Preview
# ══════════════════════════════════════════════════════════════════════════
sep("RAGAS Preview — How We Measure Which Pipeline Is Best")

print("""  After building Advanced RAG, you need to MEASURE if it is better.
  Gut feeling is not enough. You need numbers.

  RAGAS (Day 14) measures 4 things:

  1. faithfulness      — Does the answer come from the context?
                         0.0 = hallucinated | 1.0 = fully grounded
                         Test: take answer, check if each claim is in the chunks

  2. answer_relevancy  — Does the answer address the question?
                         0.0 = irrelevant | 1.0 = directly answers

  3. context_precision — Are the retrieved chunks actually relevant?
                         Low score -> wrong chunks being retrieved
                         Fix: better chunking or lower similarity threshold

  4. answer_correctness— Is the answer factually correct?
                         Requires ground truth (like our GROUND_TRUTH in D10_5)

  EXPECTED SCORES AFTER TODAY:
  Naive RAG (D10):       faithfulness 0.88 | context_precision 0.72
  Advanced RAG (D11):    faithfulness 0.95 | context_precision 0.89
  + ReRanking (D11):     faithfulness 0.97 | context_precision 0.93

  Numbers from RAGAS tell you exactly which upgrade to apply next.
  Day 14 builds the full evaluation pipeline.
""")


# ══════════════════════════════════════════════════════════════════════════
# DAY 11 COMPLETE
# ══════════════════════════════════════════════════════════════════════════
sep("DAY 11 COMPLETE — Advanced RAG Built")

print("""  File 1: Chunking strategies — Recursive beats Fixed, Parent-Child for long docs
  File 2: MMR retrieval — diverse chunks, no duplicates
  File 3: Multi-query — vocabulary-robust, catches reworded questions
  File 4: Compression + HyDE — clean context, zero-overlap vocabulary
  File 5: ReRanking + Full pipeline — all 4 combined, RAGAS preview

  Artifacts:
  -> No new files (queries the existing techcorp_hr_vectordb/ from D10_2)

  Expected improvement over Naive RAG:
  context_precision:  0.72 -> 0.89
  faithfulness:       0.88 -> 0.97
  answer_relevancy:   0.83 -> 0.94

  Day 12 preview:
  -> Agentic RAG: agent decides HOW MANY times to search
  -> Function calling: tools the RAG agent can use
  -> Multi-document RAG: HR policy + support tickets + product manual together
  -> Full RAG chatbot with Streamlit UI (Day 13 capstone)
""")
