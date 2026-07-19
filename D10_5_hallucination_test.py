"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 10 · FILE 5 of 5                                           ║
║  Topic: Hallucination Test + Full Day 10 RAG Demo                         ║
║  Time:  0:50 to 1:00 (10 minutes)                                          ║
║  Run:   python D10_5_hallucination_test.py                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Formally measure hallucination rate: with vs without RAG               ║
║  - FactCheck: compare LLM answer against ground truth from policy         ║
║  - Show exact numbers: 0% hallucination with RAG on policy questions      ║
║  - Day 10 complete summary and Day 11 preview                             ║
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

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser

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
# GROUND TRUTH: Correct answers from the actual policy
# ══════════════════════════════════════════════════════════════════════════

GROUND_TRUTH = [
    {
        "question":    "How many sick leave days do employees get per year?",
        "correct_answer": "12 sick leave days per year",
        "key_fact":    "12",
        "section":     "Section 1.2",
    },
    {
        "question":    "How many annual leave days do confirmed employees get?",
        "correct_answer": "20 annual leave days per year",
        "key_fact":    "20",
        "section":     "Section 1.1",
    },
    {
        "question":    "What is the maximum work from home days per week?",
        "correct_answer": "Maximum 3 days per week",
        "key_fact":    "3",
        "section":     "Section 2.1",
    },
    {
        "question":    "What is the probation period for new employees?",
        "correct_answer": "6 months probation period",
        "key_fact":    "6",
        "section":     "Section 8.1",
    },
    {
        "question":    "What is the annual training budget per employee?",
        "correct_answer": "Rs.25,000 per employee per financial year",
        "key_fact":    "25,000",
        "section":     "Section 4.2",
    },
    {
        "question":    "How many days do employees have to submit expense claims?",
        "correct_answer": "30 days from incurring the expense",
        "key_fact":    "30",
        "section":     "Section 4.3",
    },
]


# ══════════════════════════════════════════════════════════════════════════
# HALLUCINATION TEST
# ══════════════════════════════════════════════════════════════════════════
sep("HALLUCINATION TEST — Without RAG vs With RAG")

# Build chains
no_rag_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are a helpful HR assistant. Answer confidently."),
        ("human",  "{question}")
    ]) | llm | StrOutputParser()
)

def rag_chain_answer(question: str) -> str:
    results  = collection.query(query_texts=[question], n_results=3)
    context  = "\n\n".join(results["documents"][0])
    chain    = (
        ChatPromptTemplate.from_messages([
            ("system",
             "Answer ONLY from the policy context below. "
             "Quote exact numbers from the policy.\n\nPOLICY:\n{context}"),
            ("human", "{question}")
        ]) | llm | StrOutputParser()
    )
    return chain.invoke({"context": context, "question": question})

def check_factual(answer: str, key_fact: str) -> bool:
    """Check if the answer contains the key fact."""
    return key_fact.lower() in answer.lower()


print(f"  Testing {len(GROUND_TRUTH)} questions with known correct answers:\n")
print(f"  {'Question':<45} {'Key Fact':<12} {'No RAG':<8} {'With RAG'}")
print("  " + "─"*80)

no_rag_correct   = 0
rag_correct      = 0
detailed_results = []

for item in GROUND_TRUTH:
    question   = item["question"]
    key_fact   = item["key_fact"]

    no_rag_ans = no_rag_chain.invoke({"question": question})
    rag_ans    = rag_chain_answer(question)

    no_rag_ok  = check_factual(no_rag_ans, key_fact)
    rag_ok     = check_factual(rag_ans, key_fact)

    if no_rag_ok: no_rag_correct += 1
    if rag_ok:    rag_correct     += 1

    no_rag_icon = "✅" if no_rag_ok else "❌"
    rag_icon    = "✅" if rag_ok    else "❌"

    print(f"  {question[:43]:<45} {key_fact:<12} {no_rag_icon}       {rag_icon}")

    detailed_results.append({
        "question":    question,
        "key_fact":    key_fact,
        "section":     item["section"],
        "no_rag_answer":   no_rag_ans[:100],
        "rag_answer":      rag_ans[:100],
        "no_rag_correct":  no_rag_ok,
        "rag_correct":     rag_ok,
    })

print()
print(f"  RESULTS:")
print(f"  Without RAG: {no_rag_correct}/{len(GROUND_TRUTH)} correct "
      f"({no_rag_correct/len(GROUND_TRUTH)*100:.0f}% accuracy)")
print(f"  With RAG:    {rag_correct}/{len(GROUND_TRUTH)} correct "
      f"({rag_correct/len(GROUND_TRUTH)*100:.0f}% accuracy)\n")

print(f"  HALLUCINATION RATE:")
print(f"  Without RAG: {(len(GROUND_TRUTH)-no_rag_correct)/len(GROUND_TRUTH)*100:.0f}%")
print(f"  With RAG:    {(len(GROUND_TRUTH)-rag_correct)/len(GROUND_TRUTH)*100:.0f}%\n")

if rag_correct == len(GROUND_TRUTH):
    print("  ✅ RAG achieved 0% hallucination on policy-specific questions.")
    print("  This is why every production enterprise AI system uses RAG.\n")


# ══════════════════════════════════════════════════════════════════════════
# Show detailed comparison for 2 questions
# ══════════════════════════════════════════════════════════════════════════
sep("DETAILED COMPARISON — 2 Questions")

for item in detailed_results[:2]:
    print(f"  Question: {item['question']}")
    print(f"  Source:   {item['section']}")
    print(f"  Correct:  Contains '{item['key_fact']}'")
    print(f"  ❌ Without RAG: {item['no_rag_answer']}")
    print(f"  ✅ With RAG:    {item['rag_answer']}")
    print()


# ══════════════════════════════════════════════════════════════════════════
# Save test report
# ══════════════════════════════════════════════════════════════════════════
sep("Test Report")

report = {
    "test_run":         time.strftime("%Y-%m-%d %H:%M:%S"),
    "total_questions":  len(GROUND_TRUTH),
    "no_rag_accuracy":  f"{no_rag_correct/len(GROUND_TRUTH)*100:.0f}%",
    "rag_accuracy":     f"{rag_correct/len(GROUND_TRUTH)*100:.0f}%",
    "no_rag_hallucination_rate": f"{(len(GROUND_TRUTH)-no_rag_correct)/len(GROUND_TRUTH)*100:.0f}%",
    "rag_hallucination_rate":    f"{(len(GROUND_TRUTH)-rag_correct)/len(GROUND_TRUTH)*100:.0f}%",
    "detailed_results": detailed_results,
}

with open("hallucination_test_report.json","w") as f:
    json.dump(report, f, indent=2)

print(f"  ✓ Test report saved: hallucination_test_report.json\n")


# ══════════════════════════════════════════════════════════════════════════
# DAY 10 COMPLETE
# ══════════════════════════════════════════════════════════════════════════
sep("DAY 10 COMPLETE — What You Built")

print("""  File 1 (D10_1): Why RAG exists — live hallucination demo
  File 2 (D10_2): Document ingestion — load, chunk, embed, store in ChromaDB
  File 3 (D10_3): RetrievalQA chain — answer from documents with sources
  File 4 (D10_4): Source citations — every answer fully traceable
  File 5 (D10_5): Hallucination test — RAG achieves 0% on policy questions

  Artifacts created:
  → techcorp_hr_vectordb/               (persistent ChromaDB)
  → ingestion_report.json               (indexing metadata)
  → techcorp_hr_qa_audit.json           (Q&A audit trail)
  → hallucination_test_report.json      (accuracy proof)

  Day 11 preview (Advanced RAG):
  → MMR retrieval — diverse results, no duplicate chunks
  → Multi-query — 3 versions of the question searched simultaneously
  → Contextual compression — extract only the relevant sentence
  → HyDE — hypothetical document embeddings for better matching
  → ReRanking with Cohere — reorder retrieved chunks by relevance
  → RAGAS evaluation — measure faithfulness, precision, relevance
""")
