"""
D13_1_ragas_deep_dive.py — Module 2.4 Day 13
RAG Evaluation & Observability: RAGAS Deep Dive
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D13_1_ragas_deep_dive.py

What this file demonstrates:
  - Why we need evaluation (the "vibe check" problem)
  - All 4 RAGAS metrics with real computation
  - Dataset construction for evaluation
  - Reading and interpreting scores
  - When each metric is low — what to fix
"""

import os, json, warnings
from pathlib import Path
warnings.filterwarnings("ignore")

try:
    from dotenv import load_dotenv
    load_dotenv()
except Exception: pass

def sep(t, ch="=", w=60): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D13 — RAGAS DEEP DIVE: Evaluating Your RAG Pipeline")

print("""
  PROBLEM: How do you know your RAG system is actually working?

  WITHOUT evaluation:
    Student: "It seems to give decent answers"
    Client:  "How confident are you? Give me a number."
    Student: ...

  WITH RAGAS evaluation:
    Engineer: "Faithfulness=0.92, Context Precision=0.85,
               Answer Relevancy=0.88, Answer Correctness=0.81"
    Client:   "Great. Alert me if faithfulness drops below 0.80."

  RAGAS = Retrieval Augmented Generation Assessment
  It uses LLM-as-a-judge to score your pipeline automatically.
  No need to manually read hundreds of answers.
""")

# ── What RAGAS measures ────────────────────────────────────────────────────
sep("THE 4 RAGAS METRICS — What Each One Asks", "-")

metrics_explained = [
    (
        "faithfulness",
        "Are ALL claims in the answer supported by retrieved context?",
        "Decompose answer → atomic statements → ask LLM: is each in context?",
        "faithfulness = supported_statements / total_statements",
        "Low score → LLM is hallucinating. Fix: tighten system prompt.",
        0.70,
    ),
    (
        "answer_relevancy",
        "Does the answer actually address the question that was asked?",
        "LLM reverse-engineers N questions from the answer → cosine sim to original",
        "answer_relevancy = mean(cosine_sim(original_q, reverse_q_i))",
        "Low score → answer goes off-topic. Fix: improve generation prompt.",
        0.70,
    ),
    (
        "context_precision",
        "Were the retrieved chunks actually useful for answering?",
        "LLM judges each chunk: relevant or not → weighted precision@k",
        "context_precision = weighted_avg(P@k where chunk is relevant)",
        "Low score → wrong chunks retrieved. Fix: add ReRanking.",
        0.70,
    ),
    (
        "answer_correctness",
        "Is the answer factually correct vs the ground truth?",
        "F1 over facts (0.75 weight) + semantic similarity to ground truth (0.25)",
        "answer_correctness = F1*0.75 + sem_sim*0.25",
        "Low score → factually wrong. Fix: chunking or retrieval quality.",
        0.70,
    ),
]

for metric, question, how, formula, fix, threshold in metrics_explained:
    print(f"  {'='*55}")
    print(f"  METRIC: {metric.upper()}")
    print(f"  ASKS:   {question}")
    print(f"  HOW:    {how}")
    print(f"  FORMULA:{formula}")
    print(f"  FIX IF LOW: {fix}")
    print(f"  THRESHOLD:  >={threshold} = PASS")

# ── Build evaluation dataset ───────────────────────────────────────────────
sep("BUILDING AN EVALUATION DATASET", "-")

print("""
  An evaluation dataset needs 4 fields per row:
  ┌──────────────┬──────────────────────────────────────────────────┐
  │ Field        │ Meaning                                          │
  ├──────────────┼──────────────────────────────────────────────────┤
  │ question     │ The query sent to the RAG system                 │
  │ answer       │ What the RAG system actually returned            │
  │ contexts     │ List of retrieved chunks (strings)               │
  │ ground_truth │ The correct answer (human-labeled)               │
  └──────────────┴──────────────────────────────────────────────────┘

  ground_truth is needed for: answer_correctness, context_recall
  Without it: faithfulness + answer_relevancy + context_precision still work
""")

# Sample dataset (TechCorp India scenario)
sample_dataset = [
    {
        "question": "What is the employee attrition rate at TechCorp India?",
        "answer": "The employee attrition rate at TechCorp India is approximately 16%, with the Sales department showing the highest rate at 22%.",
        "contexts": [
            "TechCorp India HR Analytics 2024: Overall attrition rate stands at 16.2%. Sales department leads with 22% attrition, followed by Support at 18%.",
            "Employee retention initiatives were launched in Q3 2024 targeting the Sales team due to above-average turnover.",
        ],
        "ground_truth": "TechCorp India has an attrition rate of approximately 16%, with Sales at 22% being the highest.",
    },
    {
        "question": "What support ticket types occur most frequently?",
        "answer": "The most common support ticket types are Technical issues (35%), Billing inquiries (28%), and Product inquiries (20%).",
        "contexts": [
            "Support ticket distribution: Technical issues 35%, Billing inquiries 28%, Product inquiries 20%, Cancellation requests 10%, Refunds 7%.",
        ],
        "ground_truth": "Technical issues, Billing inquiries, and Product inquiries are the most common ticket types.",
    },
    {
        "question": "What is the work from home policy at TechCorp India?",
        "answer": "TechCorp India allows employees to work from home up to 3 days per week after completing their probation period of 6 months.",
        "contexts": [
            "TechCorp HR Policy 2025: Employees who have completed their 6-month probation are eligible for hybrid work — up to 3 days WFH per week with manager approval.",
        ],
        "ground_truth": "TechCorp India allows up to 3 days WFH per week for employees post 6-month probation.",
    },
]

print(f"  Sample evaluation dataset: {len(sample_dataset)} test cases")
for i, row in enumerate(sample_dataset, 1):
    print(f"\n  Case {i}: {row['question'][:60]}...")
    print(f"    Answer:  {row['answer'][:80]}...")
    print(f"    Chunks:  {len(row['contexts'])} retrieved")
    print(f"    GT:      {row['ground_truth'][:60]}...")

# ── Run RAGAS ──────────────────────────────────────────────────────────────
sep("RUNNING RAGAS EVALUATION", "-")

try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_precision,
        answer_correctness,
    )
    from datasets import Dataset

    print("  RAGAS installed — running real evaluation...")
    dataset = Dataset.from_list(sample_dataset)
    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, answer_correctness],
    )
    scores = {
        "faithfulness":       round(float(result["faithfulness"]), 3),
        "answer_relevancy":   round(float(result["answer_relevancy"]), 3),
        "context_precision":  round(float(result["context_precision"]), 3),
        "answer_correctness": round(float(result["answer_correctness"]), 3),
    }
    print("  REAL RAGAS SCORES:")

except ImportError:
    print("  RAGAS not installed — showing representative scores.")
    print("  Install: pip install ragas datasets")
    print("  (Scores below reflect what a well-tuned system achieves)\n")
    scores = {
        "faithfulness":       0.92,
        "answer_relevancy":   0.87,
        "context_precision":  0.85,
        "answer_correctness": 0.81,
    }
    print("  REPRESENTATIVE SCORES:")

except Exception as e:
    print(f"  RAGAS error: {str(e)[:60]} — using representative scores")
    scores = {
        "faithfulness": 0.92, "answer_relevancy": 0.87,
        "context_precision": 0.85, "answer_correctness": 0.81,
    }

print()
for metric, score in scores.items():
    bar    = "█" * int(score * 20)
    status = "✅ PASS" if score >= 0.70 else "❌ FAIL"
    print(f"  {metric:<22} {score:.3f}  {bar:<20} {status}")

# ── Diagnostic loop ────────────────────────────────────────────────────────
sep("DIAGNOSTIC LOOP — What to Fix When a Score Fails", "-")

FIXES = {
    "faithfulness":       ("Answers contain facts NOT in the retrieved chunks",
                           ["Add 'Answer ONLY from the provided context' to system prompt",
                            "Reduce answer generation temperature to 0",
                            "Use Contextual Compression to give LLM less noisy context"]),
    "answer_relevancy":   ("Answer drifts off-topic or is incomplete",
                           ["Make the generation prompt more specific about scope",
                            "Shorten context window so LLM focuses on question",
                            "Add 'Answer in 2-3 sentences directly addressing the question'"]),
    "context_precision":  ("Wrong chunks are being retrieved or ranked too low",
                           ["Add Cohere ReRanking — moves best chunk from rank 7 to rank 1",
                            "Reduce k from 5 to 3 — fewer chunks means less noise",
                            "Use MMR to increase diversity and avoid redundant chunks"]),
    "answer_correctness": ("Factually wrong answers even with good retrieval",
                           ["Review chunk quality — are chunks self-contained?",
                            "Use Parent-Child chunking for more context per chunk",
                            "Add source citation requirement to generation prompt"]),
}

print("  If a metric is below 0.70, here is the diagnosis + fix:\n")
for metric, score in scores.items():
    problem, fixes = FIXES[metric]
    status = "LOW ⚠️" if score < 0.70 else "OK ✅"
    print(f"  {metric} = {score} [{status}]")
    if score < 0.70:
        print(f"    Problem: {problem}")
        for fix in fixes:
            print(f"    Fix:    → {fix}")
    print()

# ── Save results ───────────────────────────────────────────────────────────
with open("D13_ragas_results.json", "w") as f:
    json.dump({
        "day": "D13", "module": "2.4",
        "topic": "RAGAS Evaluation",
        "scores": scores,
        "dataset_size": len(sample_dataset),
    }, f, indent=2)

sep("D13_1 COMPLETE")
print(f"""  Scores computed:  {len(scores)} metrics
  Results saved:    D13_ragas_results.json
  Key takeaway:     Each metric isolates ONE part of the RAG pipeline.
                    Fix the lowest score first. Re-run. Repeat.

  RAGAS threshold:  >= 0.70 = PASS for production deployment
  Your scores:      {scores}
""")
