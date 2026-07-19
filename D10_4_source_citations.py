"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 10 · FILE 4 of 5                                           ║
║  Topic: Source Citations — Explainable, Trustworthy RAG Answers            ║
║  Time:  0:38 to 0:50 (12 minutes)                                          ║
║  Run:   python D10_4_source_citations.py                                   ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why source citations are mandatory in production RAG                   ║
║  - Format citations in user-facing output                                 ║
║  - Confidence scoring based on similarity                                 ║
║  - Save cited response to JSON for audit trail                            ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp's Legal team says: "We cannot deploy an HR chatbot that makes   ║
║  statements without citing the source."                                   ║
║  Every answer must show: which section, which policy version, similarity. ║
║                                                                              ║
║  PREREQUISITE: Run D10_2_document_ingestion.py first                      ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-core openai chromadb python-dotenv                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, json, time
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

llm     = ChatOpenAI(model="gpt-4o-mini", temperature=0)
api_key = os.environ.get("OPENAI_API_KEY","")
DB_PATH = "./techcorp_hr_vectordb"

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ── Load ChromaDB ──────────────────────────────────────────────────────────
if not Path(DB_PATH).exists():
    print("Run D10_2_document_ingestion.py first.")
    exit(1)

embedding_fn = OpenAIEmbeddingFunction(api_key=api_key, model_name="text-embedding-3-small")
db           = chromadb.PersistentClient(path=DB_PATH)
collection   = db.get_collection("techcorp_hr_policy", embedding_function=embedding_fn)


# ══════════════════════════════════════════════════════════════════════════
# Pydantic model for cited response
# ══════════════════════════════════════════════════════════════════════════
class Citation(BaseModel):
    chunk_id:   str   = Field(description="The chunk identifier")
    section:    str   = Field(description="The policy section this came from")
    excerpt:    str   = Field(description="The most relevant sentence from this chunk")
    similarity: float = Field(description="Similarity score 0-1")

class CitedResponse(BaseModel):
    question:    str          = Field(description="The original question")
    answer:      str          = Field(description="The answer based on the policy")
    citations:   List[Citation] = Field(description="Sources used to generate this answer")
    confidence:  str          = Field(description="HIGH/MEDIUM/LOW based on average similarity")
    caveat:      str          = Field(description="Any important caveats or limitations")


def rag_with_citations(question: str, n_results: int = 3) -> CitedResponse:
    """Full RAG pipeline returning structured, cited response."""

    # Retrieve
    results   = collection.query(query_texts=[question], n_results=n_results)
    docs      = results["documents"][0]
    metas     = results["metadatas"][0]
    distances = results["distances"][0]

    # Build context with citation markers
    context_parts = []
    citations_raw = []
    for i, (doc, meta, dist) in enumerate(zip(docs, metas, distances)):
        sim = round(max(0.0, 1 - dist), 3)
        context_parts.append(f"[SOURCE {i+1}] {meta.get('section','?')[:40]}\n{doc}")
        citations_raw.append({
            "chunk_id":   meta.get("chunk_id","?"),
            "section":    meta.get("section","?")[:50],
            "content":    doc,
            "similarity": sim,
        })

    context = "\n\n".join(context_parts)
    avg_sim = sum(c["similarity"] for c in citations_raw) / len(citations_raw)
    confidence = "HIGH" if avg_sim > 0.7 else "MEDIUM" if avg_sim > 0.5 else "LOW"

    parser = JsonOutputParser(pydantic_object=CitedResponse)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are TechCorp India's HR policy assistant.\n"
         "Answer the question using ONLY the provided sources.\n"
         "For each citation, extract the most relevant single sentence.\n\n"
         "POLICY SOURCES:\n{context}\n\n"
         "{format_instructions}"),
        ("human", "{question}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain  = prompt | llm | parser
    result = chain.invoke({"context": context, "question": question})

    return CitedResponse(**result)


def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Cited responses
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Cited Responses")

questions = [
    "How many sick leave days do TechCorp employees get per year?",
    "What are the rules for claiming travel expenses for a client visit?",
    "When is the annual performance appraisal conducted and what happens if I get a low rating?",
]

all_responses = []

for question in questions:
    print(f"  Q: {question}\n")
    response = rag_with_citations(question)
    all_responses.append(response.model_dump())

    print(f"  Answer:     {response.answer}")
    print(f"  Confidence: {response.confidence}")
    if response.caveat:
        print(f"  Caveat:     {response.caveat}")
    print(f"\n  Citations:")
    for i, citation in enumerate(response.citations, 1):
        print(f"    [{i}] {citation.section[:45]}")
        print(f"        \"{citation.excerpt[:100]}\"")
        print(f"        Similarity: {citation.similarity}")
    print()


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: Confidence scoring
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — Confidence Scoring")

print("""  Confidence is based on average similarity of retrieved chunks:
  HIGH   (>0.70): Direct match — policy explicitly covers this topic
  MEDIUM (>0.50): Partial match — related content found
  LOW    (<0.50): Weak match — answer may be incomplete\n""")

test_cases = [
    ("Direct",   "How many sick days do employees get?"),      # in policy
    ("Indirect", "Can I bring my family to company events?"),   # vague
    ("Missing",  "What is the sabbatical policy?"),             # not in policy
]

for label, q in test_cases:
    results = collection.query(query_texts=[q], n_results=3)
    sims    = [round(max(0.0, 1 - d), 3) for d in results["distances"][0]]
    avg_sim = sum(sims) / len(sims)
    conf    = "HIGH" if avg_sim > 0.7 else "MEDIUM" if avg_sim > 0.5 else "LOW"
    print(f"  [{label:<8}] Q: {q[:50]}")
    print(f"             Similarities: {sims} | Avg: {avg_sim:.3f} | Confidence: {conf}\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Save audit trail to JSON
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Save Cited Responses (Audit Trail)")

audit_file = Path("techcorp_hr_qa_audit.json")
audit = {
    "generated_at":   time.strftime("%Y-%m-%d %H:%M:%S"),
    "policy_version": "TechCorp HR Policy 2025",
    "model":          "gpt-4o-mini",
    "embedding_model":"text-embedding-3-small",
    "responses":       all_responses,
}

with open(audit_file, "w") as f:
    json.dump(audit, f, indent=2)

print(f"  ✓ Audit trail saved: {audit_file}")
print(f"  Contains: {len(all_responses)} Q&A pairs with full citations\n")
print("  In production: this file is:")
print("  → Stored in S3 with timestamp")
print("  → Indexed for compliance review")
print("  → Used to audit chatbot accuracy monthly\n")
print("  Next: D10_5_hallucination_test.py")
print("  → Formally prove that RAG eliminates hallucination\n")
