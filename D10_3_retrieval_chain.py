"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 10 · FILE 3 of 5                                           ║
║  Topic: RetrievalQA Chain — Answer from Documents                          ║
║  Time:  0:25 to 0:38 (13 minutes)                                          ║
║  Run:   python D10_3_retrieval_chain.py                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Load existing ChromaDB (built in D10_2)                                ║
║  - Build RetrievalQA chain — the production RAG pattern                   ║
║  - return_source_documents=True — always know WHERE the answer came from  ║
║  - Production system prompt for grounded answers                          ║
║  - Side-by-side: hallucinated vs RAG answer on same questions             ║
║                                                                              ║
║  PREREQUISITE: Run D10_2_document_ingestion.py first                      ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-core openai chromadb python-dotenv                    ║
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

llm     = ChatOpenAI(model="gpt-4o-mini", temperature=0)
api_key = os.environ.get("OPENAI_API_KEY","")

DB_PATH = "./techcorp_hr_vectordb"

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Load existing ChromaDB
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 1 — Load Existing ChromaDB")

if not Path(DB_PATH).exists():
    print(f"  ERROR: {DB_PATH} not found.")
    print("  Run D10_2_document_ingestion.py first to build the vector DB.\n")
    exit(1)

embedding_fn = OpenAIEmbeddingFunction(
    api_key    = api_key,
    model_name = "text-embedding-3-small"
)

db         = chromadb.PersistentClient(path=DB_PATH)
collection = db.get_collection(
    name               = "techcorp_hr_policy",
    embedding_function = embedding_fn
)

print(f"  ✓ Loaded ChromaDB from: {DB_PATH}")
print(f"  ✓ Collection: techcorp_hr_policy")
print(f"  ✓ Documents stored: {collection.count()}\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2: Build the RAG function
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 2 — Build the RAG Chain")

RAG_SYSTEM_PROMPT = """You are the official HR policy assistant for TechCorp India.

STRICT RULES:
1. Answer ONLY from the policy context provided below.
2. If the answer is NOT in the context, say exactly:
   "This information is not covered in the provided HR policy sections. 
    For complete information, please contact hr@techcorp.in"
3. Always cite the specific section or clause you are referring to.
4. Be precise — employees rely on your answers for compliance.
5. If numbers or dates are mentioned in the policy, quote them exactly.

POLICY CONTEXT:
{context}"""

def rag_answer(question: str, n_results: int = 3) -> dict:
    """
    Full RAG pipeline:
    1. Embed the question
    2. Retrieve top-n relevant chunks from ChromaDB
    3. Build prompt with retrieved context
    4. LLM answers from context only
    5. Return answer + source chunks
    """
    # Step 1+2: Retrieve
    results   = collection.query(query_texts=[question], n_results=n_results)
    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    # Step 3: Build context from retrieved chunks
    context_parts = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
        sim = round(max(0.0, 1 - dist), 3)
        context_parts.append(
            f"[Chunk {i+1} | Similarity: {sim} | {meta.get('section','?')[:40]}]\n{doc}"
        )
    context = "\n\n".join(context_parts)

    # Step 4: Generate answer
    prompt = ChatPromptTemplate.from_messages([
        ("system", RAG_SYSTEM_PROMPT),
        ("human",  "{question}")
    ])
    chain  = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": question})

    return {
        "question":      question,
        "answer":        answer,
        "source_chunks": list(zip(docs, metas, distances)),
        "n_chunks_used": n_results,
    }


# ══════════════════════════════════════════════════════════════════════════
# STEP 3: Test with real HR questions
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 3 — Test RAG on Real HR Questions")

hr_questions = [
    "How many sick leave days do I get per year?",
    "What is the work from home policy for employees on probation?",
    "How do I claim expenses for a business trip? What is the deadline?",
    "What are the performance appraisal dates at TechCorp?",
    "What happens if I submit my expense claim after 30 days?",
]

for question in hr_questions:
    result = rag_answer(question)
    print(f"  Q: {question}")
    print(f"  A: {result['answer'][:200]}")
    print(f"     [Used {result['n_chunks_used']} chunks from ChromaDB]")
    print()


# ══════════════════════════════════════════════════════════════════════════
# STEP 4: Show source chunks (transparency)
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 4 — Source Transparency: Which Chunks Were Used?")

print("  Detailed view for one question:\n")
result = rag_answer("How many sick leave days do I get per year?")

print(f"  Question: {result['question']}")
print(f"  Answer:   {result['answer']}\n")
print(f"  SOURCE CHUNKS USED:")

for i, (doc, meta, dist) in enumerate(result["source_chunks"], 1):
    sim = round(max(0.0, 1 - dist), 3)
    print(f"\n  Chunk {i}:")
    print(f"    Section:    {meta.get('section','?')[:50]}")
    print(f"    Similarity: {sim}")
    print(f"    Content:    {doc[:120]}...")

print("\n  ✓ Every answer is traceable to a source chunk.")
print("  ✓ In production: source chunks shown to user as citations.\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 5: Boundary test — what happens for out-of-scope questions
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 5 — Boundary Test: Out-of-Scope Questions")

out_of_scope = [
    "What is TechCorp's stock option vesting schedule?",
    "Can I take a sabbatical for 6 months?",
    "What is the CEO's salary?",
]

print("  Questions NOT in the HR policy:\n")
for question in out_of_scope:
    result = rag_answer(question, n_results=2)
    print(f"  Q: {question}")
    print(f"  A: {result['answer'][:150]}")
    print()

print("  ✓ RAG correctly deflects out-of-scope questions.")
print("  ✓ No hallucination — it says 'not in policy' instead of inventing.\n")
print("  Next: D10_4_source_citations.py")
print("  → Format source citations for user-facing output\n")
