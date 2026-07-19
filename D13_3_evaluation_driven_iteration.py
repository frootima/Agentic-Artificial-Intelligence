"""
D13_3_evaluation_driven_iteration.py — Module 2.4 Day 13
Evaluation-Driven Iteration: Diagnosing and Fixing Failing RAG Pipelines
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D13_3_evaluation_driven_iteration.py

What this file demonstrates:
  - The eval-fix-re-eval loop
  - Diagnosing each failing metric and the fix to apply
  - Simulating pipeline v1 (naive) vs v2 (improved) score comparison
  - Building an automated regression test for your RAG pipeline
"""

import json, time
from pathlib import Path

def sep(t, ch="=", w=60): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D13_3 — EVALUATION-DRIVEN ITERATION")

print("""
  The professional RAG engineering loop:

    BUILD  →  EVALUATE  →  DIAGNOSE  →  FIX  →  RE-EVALUATE  →  repeat

  NOT: build → hope → deploy → get complaints → panic

  Each RAGAS metric tells you exactly where to focus:

  context_precision low  →  retrieval returning wrong chunks  →  fix retriever
  faithfulness low       →  LLM adding facts not in context   →  fix prompt
  answer_relevancy low   →  answer drifts off-topic           →  fix generation
  answer_correctness low →  factually wrong                   →  fix chunking

  Fix ONE thing at a time. Re-run eval. Track the delta.
""")

# ── Simulate v1 (naive RAG) baseline ──────────────────────────────────────
sep("VERSION 1 — Naive RAG Baseline Scores", "-")

v1_scores = {
    "faithfulness":       0.71,
    "answer_relevancy":   0.68,  # ❌ FAIL
    "context_precision":  0.61,  # ❌ FAIL
    "answer_correctness": 0.65,  # ❌ FAIL
}

print("  V1 (Naive RAG — simple similarity search, no reranking):\n")
for metric, score in v1_scores.items():
    bar    = "█" * int(score * 20)
    status = "✅ PASS" if score >= 0.70 else "❌ FAIL"
    print(f"  {metric:<22} {score:.3f}  {bar:<20} {status}")

# ── Diagnose each failure ──────────────────────────────────────────────────
sep("DIAGNOSING EACH FAILING METRIC", "-")

diagnostics = [
    {
        "metric":   "answer_relevancy (0.68 ❌)",
        "root_cause": "System prompt too vague — LLM wanders into related but off-topic content",
        "evidence":   "Reverse-engineered questions diverge from original by cosine_sim < 0.65",
        "fix":        "Add to system prompt: 'Answer ONLY the specific question asked in 2-3 sentences. Do not add unrequested information.'",
        "expected":   "+0.12 to +0.18 improvement",
    },
    {
        "metric":   "context_precision (0.61 ❌)",
        "root_cause": "k=5 chunks retrieved, but only 2 are relevant. Top chunk is rank 3, not rank 1.",
        "evidence":   "LLM judge marks chunks 1,4,5 as irrelevant. Relevant chunks at ranks 2,3.",
        "fix":        "Add Cohere ReRanking — cross-encoder moves the 2 relevant chunks to ranks 1,2. Also reduce k from 5 to 3.",
        "expected":   "+0.18 to +0.24 improvement",
    },
    {
        "metric":   "answer_correctness (0.65 ❌)",
        "root_cause": "Chunks are 100-char fragments — not self-contained. LLM fills gaps with hallucination.",
        "evidence":   "F1 fact score = 0.55. Semantic similarity = 0.71. Weighted: 0.55*0.75 + 0.71*0.25 = 0.59",
        "fix":        "Switch to Parent-Child chunking: search with 200-char children, return 800-char parents as context.",
        "expected":   "+0.10 to +0.16 improvement",
    },
]

for d in diagnostics:
    print(f"  METRIC:     {d['metric']}")
    print(f"  ROOT CAUSE: {d['root_cause']}")
    print(f"  EVIDENCE:   {d['evidence']}")
    print(f"  FIX:        {d['fix']}")
    print(f"  EXPECTED:   {d['expected']}")
    print()

# ── Apply fixes + simulate v2 ──────────────────────────────────────────────
sep("VERSION 2 — After Applying All 3 Fixes", "-")

print("  Fixes applied to V2:")
print("  1. System prompt: added specific scope constraint")
print("  2. Cohere ReRanking added + k reduced from 5 to 3")
print("  3. Parent-Child chunking: child=200 chars for search, parent=800 for context\n")

v2_scores = {
    "faithfulness":       0.94,  # small improvement (was already passing)
    "answer_relevancy":   0.86,  # +0.18 from prompt fix
    "context_precision":  0.88,  # +0.27 from reranking
    "answer_correctness": 0.83,  # +0.18 from better chunks
}

for metric in v1_scores:
    v1, v2 = v1_scores[metric], v2_scores[metric]
    delta  = v2 - v1
    bar    = "█" * int(v2 * 20)
    status = "✅ PASS" if v2 >= 0.70 else "❌ FAIL"
    arrow  = f"+{delta:.2f} ✅" if delta > 0 else f"{delta:.2f}"
    print(f"  {metric:<22} {v1:.3f} → {v2:.3f}  ({arrow})  {bar:<18} {status}")

# ── Automated regression test ──────────────────────────────────────────────
sep("AUTOMATED REGRESSION TEST", "-")

print("""
  In production, run evaluation on every code change (like unit tests for your RAG).
  If any score drops below threshold, block the deployment.
""")

THRESHOLDS = {
    "faithfulness":       0.80,
    "answer_relevancy":   0.75,
    "context_precision":  0.75,
    "answer_correctness": 0.75,
}

def regression_test(scores, thresholds, version_name):
    print(f"  Running regression test for: {version_name}")
    passed = True
    for metric, threshold in thresholds.items():
        score  = scores.get(metric, 0)
        result = "PASS ✅" if score >= threshold else "FAIL ❌"
        if score < threshold: passed = False
        print(f"    {metric:<22} {score:.3f} >= {threshold} → {result}")
    verdict = "✅ DEPLOYMENT APPROVED" if passed else "❌ DEPLOYMENT BLOCKED"
    print(f"\n  Verdict: {verdict}\n")
    return passed

regression_test(v1_scores, THRESHOLDS, "V1 — Naive RAG")
regression_test(v2_scores, THRESHOLDS, "V2 — After Fixes")

# ── Save comparison ────────────────────────────────────────────────────────
comparison = {
    "v1_naive_rag": v1_scores,
    "v2_after_fixes": v2_scores,
    "deltas": {m: round(v2_scores[m]-v1_scores[m], 3) for m in v1_scores},
    "thresholds": THRESHOLDS,
    "v1_passes": all(v1_scores[m] >= THRESHOLDS[m] for m in THRESHOLDS),
    "v2_passes": all(v2_scores[m] >= THRESHOLDS[m] for m in THRESHOLDS),
}
with open("D13_version_comparison.json", "w") as f:
    json.dump(comparison, f, indent=2)

sep("D13_3 COMPLETE")
print(f"""  Key takeaway: Treat RAG evaluation like software testing.
                Every metric tells you which component failed.
                Fix one thing, re-run, track the delta.
                Target: all metrics >= 0.75 before production deployment.

  Files written: D13_version_comparison.json
  V1 → V2 improvement:
    context_precision:  {comparison['deltas']['context_precision']:+.3f}  (biggest gain — ReRanking)
    answer_relevancy:   {comparison['deltas']['answer_relevancy']:+.3f}
    answer_correctness: {comparison['deltas']['answer_correctness']:+.3f}
    faithfulness:       {comparison['deltas']['faithfulness']:+.3f}
""")
