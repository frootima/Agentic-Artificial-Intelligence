"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 10 · FILE 1 of 5                                           ║
║  Topic: What Is RAG and Why It Exists — The Hallucination Problem          ║
║  Time:  0:00 to 0:10 (10 minutes)                                          ║
║  Run:   python D10_1_what_is_rag.py                                        ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Live hallucination demo — LLM making things up confidently              ║
║  - Why LLMs hallucinate (training data cutoff, no company context)        ║
║  - What RAG is: retrieve first, then generate                             ║
║  - The 3 generations: Naive RAG → Advanced RAG → Agentic RAG             ║
║  - When RAG is the right solution vs fine-tuning                          ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp employees ask the HR chatbot questions.                          ║
║  Without RAG: chatbot confidently answers with wrong information.         ║
║  Employee acts on wrong advice → compliance issue → HR problem.           ║
║  With RAG: chatbot reads the actual policy before answering.              ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv                                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.7)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: Live Hallucination — The Problem
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — Live Hallucination (The Problem)")

print("  Asking GPT-4o-mini TechCorp-specific HR questions WITHOUT RAG.\n")
print("  Watch it answer confidently with completely made-up information.\n")

plain_chain = (
    ChatPromptTemplate.from_messages([
        ("system", "You are a helpful HR assistant."),
        ("human",  "{question}")
    ])
    | llm
    | StrOutputParser()
)

hr_questions = [
    ("Specific",  "How many sick leave days do TechCorp India employees get per year?"),
    ("Specific",  "What is TechCorp's work from home policy for probation employees?"),
    ("Specific",  "How much is TechCorp's annual training budget per employee?"),
    ("Specific",  "What is the notice period for an employee with 3 years at TechCorp?"),
]

print(f"  {'Question':<55} Hallucinated Answer")
print("  " + "─"*90)

hallucinated_answers = []
for tag, question in hr_questions:
    answer = plain_chain.invoke({"question": question})
    hallucinated_answers.append((question, answer))
    print(f"\n  Q: {question}")
    print(f"  A (hallucinated): {answer[:150]}")

print(f"\n  ⚠️  PROBLEM:")
print(f"  Every answer above is INVENTED.")
print(f"  GPT was never given TechCorp's actual HR policy.")
print(f"  It generated plausible-sounding but wrong information.")
print(f"  An employee who acts on this advice could face disciplinary action.\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: Why LLMs hallucinate
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Why LLMs Hallucinate")

print("""  THREE REASONS:

  1. TRAINING DATA CUTOFF
     GPT-4o-mini was trained on data up to a certain date.
     TechCorp's HR policy was updated last month → LLM doesn't know it.
     Answer is based on generic HR practices, not your company's rules.

  2. NO COMPANY CONTEXT
     The LLM was never trained on TechCorp's internal documents.
     It doesn't know YOUR company's specific policies, values, or rules.
     It generates answers based on what "typical" HR policies look like.

  3. NEXT TOKEN PREDICTION
     LLMs generate the most statistically likely next token.
     "TechCorp employees get ___ sick days" → model fills in a plausible number.
     It's not lying — it's predicting. But the prediction is wrong.

  THE FIX: RAG
  Give the LLM the actual document BEFORE asking the question.
  "Based on this policy document [TechCorp HR Policy Section 1.2]: 
   employees get 12 sick days. Now answer: how many sick days?"
  LLM reads the document → answers from it → no hallucination.
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: The RAG principle (manual, before LangChain)
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — RAG Principle (Manual Demo)")

print("  Manually providing context before asking the question.\n")
print("  This is exactly what RAG does — automatically.\n")

# Read the actual TechCorp policy
policy_file = Path(__file__).parent / "techcorp_hr_policy_2025.txt"
if policy_file.exists():
    with open(policy_file) as f:
        policy_text = f.read()

    # Extract just the relevant section (simulation of retrieval)
    # In real RAG: ChromaDB does this automatically
    leave_section = "\n".join([
        line for line in policy_text.split("\n")
        if any(kw in line.lower() for kw in ["sick", "leave", "wfh", "probation", "notice", "training"])
    ])

    rag_chain = (
        ChatPromptTemplate.from_messages([
            ("system",
             "You are a TechCorp HR assistant.\n"
             "Answer ONLY from the policy text provided.\n"
             "If not in the policy, say: 'Not covered in policy. Contact hr@techcorp.in'\n"
             "Always cite the exact words from the policy.\n\n"
             "POLICY DOCUMENT:\n{policy_context}"),
            ("human", "{question}")
        ])
        | llm
        | StrOutputParser()
    )

    print("  Comparing: Hallucinated vs RAG answers\n")
    print(f"  {'Question':<50} {'WITHOUT RAG':<35} {'WITH RAG'}")
    print("  " + "─"*120)

    for question, hallucinated in hallucinated_answers[:3]:
        rag_answer = rag_chain.invoke({
            "policy_context": leave_section,
            "question":       question
        })
        print(f"\n  Q: {question}")
        print(f"  ❌ Without RAG: {hallucinated[:80]}...")
        print(f"  ✅ With RAG:    {rag_answer[:80]}...")

else:
    print("  techcorp_hr_policy_2025.txt not found — showing concept only\n")
    print("""  CONCEPT:
  WITHOUT RAG:  "How many sick days?" → "Most companies give 10-14 days" (WRONG)
  WITH RAG:     "How many sick days?" → "According to Section 1.2, you get 12 days" (CORRECT)

  The difference: RAG provides the source document as context.
  LLM reads it and answers from it. No guessing.\n""")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: RAG Architecture — 3 Generations
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — 3 Generations of RAG")

print("""
  NAIVE RAG (Day 10 — today):
  ┌─────────────────────────────────────────────────────────────┐
  │ Document → Chunk → Embed → ChromaDB                        │
  │ Question → Embed → Search → Top 3 chunks → LLM → Answer   │
  └─────────────────────────────────────────────────────────────┘
  Works for: simple Q&A on focused documents
  Fails for: complex multi-part questions, noisy retrievals

  ADVANCED RAG (Day 11-12):
  ┌─────────────────────────────────────────────────────────────┐
  │ + MMR retrieval (diverse results)                           │
  │ + Multi-query (generate 3 versions of question)            │
  │ + Contextual compression (extract only relevant parts)     │
  │ + ReRanking with Cohere (reorder retrieved chunks)         │
  └─────────────────────────────────────────────────────────────┘
  Works for: production systems, high accuracy requirements

  AGENTIC RAG (Day 13):
  ┌─────────────────────────────────────────────────────────────┐
  │ + Agent decides HOW MANY times to search                   │
  │ + Agent searches multiple knowledge bases                  │
  │ + Agent validates answer before returning                  │
  │ + Agent asks clarifying questions if needed                │
  └─────────────────────────────────────────────────────────────┘
  Works for: complex enterprise questions, multi-hop reasoning

  TODAY: We build Naive RAG end-to-end on TechCorp's HR policy.
  Files 2-5 build each component step by step.
""")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: RAG vs Fine-tuning
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — RAG vs Fine-Tuning (Which to Choose?)")

print("""
  FINE-TUNING:
  Train the model on your data. Bake knowledge into weights.
  → Pros: Fast inference. No retrieval step.
  → Cons: Expensive ($100s-$1000s). Hard to update. Static knowledge.
  → Use when: Fixed domain knowledge that never changes.
               e.g., medical diagnosis patterns, legal clause detection

  RAG:
  Keep knowledge in a database. Retrieve at query time.
  → Pros: Cheap. Easy to update (add new docs). Always current.
  → Cons: Adds latency. Retrieval quality affects answer quality.
  → Use when: Knowledge changes frequently.
               e.g., HR policies, product manuals, support tickets

  TECHCORP DECISION: RAG
  HR policy updated monthly → fine-tuning too expensive to maintain
  New support tickets added daily → RAG handles dynamic knowledge
  Engineers can add new docs without retraining → easy to maintain

  RULE OF THUMB:
  Knowledge changes > once a month → RAG
  Knowledge is static and speed-critical → Fine-tune
  Large scale (millions of documents) → RAG + vector DB

  Next: D10_2_document_ingestion.py
  → Load HR policy → chunk → embed → store in ChromaDB (persistent)
""")
