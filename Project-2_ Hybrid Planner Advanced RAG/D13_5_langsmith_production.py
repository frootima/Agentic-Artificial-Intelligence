"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 13 · FILE 5 of 5 (ADVANCED EXTENSION OF D13_2)             ║
║  Topic: LangSmith Production Observability — Dataset Evals,                ║
║         Regression Gates, Prompt A/B Comparison, Alerting                  ║
║  Run:   python D13_5_langsmith_production.py                               ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN (beyond D13_2):                                            ║
║  - LangSmith DATASETS: a persistent eval set you run REPEATEDLY,           ║
║    not a one-off script of sample queries                                  ║
║  - Regression gates: failing a CI/CD step if eval scores drop              ║
║  - Prompt A/B comparison: same dataset, two prompt versions, compared      ║
║  - Cost and latency ALERTING (not just logging — actual thresholds)        ║
║  - Connecting this file's metrics to D12_6's router drift monitor          ║
║                                                                              ║
║  PREREQUISITE: D13_2_langsmith_observability.py concepts (this is additive)║
║  INSTALL: pip install langsmith langchain langchain-openai python-dotenv   ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, json, time, statistics
from pathlib import Path
from dataclasses import dataclass, field
from datetime import datetime

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D13_5 — LANGSMITH PRODUCTION OBSERVABILITY")

# ── B1: What D13_2 gave you, and what's missing for production ────────────
sep("B1. What D13_2 Gave You, and What's Missing for Production", "-")
print("""  D13_2 set up tracing and a local observability fallback — you can
  SEE what happened to one request. Four things production systems
  need beyond that:

    1. A DATASET you re-run on every code/prompt change, not a script
       of 3 sample queries you eyeball once.
    2. A REGRESSION GATE — an automated pass/fail check that can
       block a deploy if eval scores drop versus the last known-good
       baseline.
    3. A/B comparison — running TWO prompt versions against the SAME
       dataset to make a data-driven choice, not a gut feeling.
    4. ALERTING with real thresholds — "cost per query exceeded
       Rs.0.01" should trigger an action, not just appear in a log
       file nobody reads.
""")

# ── B2: LangSmith datasets — a persistent, re-runnable eval set ───────────
sep("B2. LangSmith Datasets — Persistent, Re-Runnable Eval Sets", "-")
print("""  A LangSmith Dataset is a stored collection of (input, expected
  output) pairs that LIVES in your LangSmith project — you don't
  redefine it in code every time. Any version of your pipeline can
  be run against the SAME dataset, which is what makes before/after
  comparison meaningful.
""")

LANGSMITH_API_KEY = os.environ.get("LANGCHAIN_API_KEY", "")
LANGSMITH_ON = bool(LANGSMITH_API_KEY)

@dataclass
class DatasetExample:
    question: str
    expected_answer_contains: str

HR_POLICY_DATASET = [
    DatasetExample("How many sick days do I get per year?", "sick"),
    DatasetExample("What is the notice period for resignation?", "notice"),
    DatasetExample("Can I work from home?", "wfh"),
    DatasetExample("What is the probation period?", "probation"),
    DatasetExample("How much annual leave do I get?", "annual leave"),
]

if LANGSMITH_ON:
    try:
        from langsmith import Client
        client = Client()
        print(f"  LangSmith client initialised — would create/update dataset")
        print(f"  'techcorp-hr-eval-v1' with {len(HR_POLICY_DATASET)} examples.")
    except ImportError:
        print("  langsmith package not installed. Install with: pip install langsmith")
        LANGSMITH_ON = False
else:
    print("  No LANGCHAIN_API_KEY found — demonstrating the dataset CONCEPT")
    print("  with a local equivalent below. Same shape, no web UI.")

print(f"\n  Dataset 'techcorp-hr-eval-v1': {len(HR_POLICY_DATASET)} examples")
for ex in HR_POLICY_DATASET:
    print(f"    Q: {ex.question}")

# ── B3: Regression gates ────────────────────────────────────────────────
sep("B3. Regression Gates — Automated Pass/Fail on Eval Score Drop", "-")
print("""  A regression gate compares a NEW run's score against a stored
  BASELINE score. If the new run is meaningfully worse, the gate
  fails — exactly like a unit test failing a CI pipeline, except the
  "test" here is an LLM quality metric instead of an assertion.
""")

@dataclass
class EvalRun:
    run_id: str
    timestamp: float
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_latency_s: float
    avg_cost_inr: float

def simulate_eval_run(run_id: str, faithfulness: float, relevancy: float,
                        latency: float, cost: float) -> EvalRun:
    """Simulates running the dataset through the pipeline and scoring it
    (in production this calls RAGAS/DeepEval per D13_1, then averages)."""
    return EvalRun(run_id, time.time(), faithfulness, relevancy, latency, cost)

BASELINE = simulate_eval_run("baseline_v1", faithfulness=0.91, relevancy=0.88,
                               latency=2.1, cost=0.004)
CANDIDATE_GOOD = simulate_eval_run("candidate_v2_good", faithfulness=0.93, relevancy=0.90,
                                      latency=1.9, cost=0.0038)
CANDIDATE_BAD = simulate_eval_run("candidate_v2_bad", faithfulness=0.76, relevancy=0.71,
                                     latency=2.0, cost=0.004)

def regression_gate(baseline: EvalRun, candidate: EvalRun,
                      max_drop: float = 0.05) -> dict:
    """Fails if EITHER faithfulness OR relevancy drops more than max_drop."""
    faith_drop = baseline.avg_faithfulness - candidate.avg_faithfulness
    rel_drop = baseline.avg_answer_relevancy - candidate.avg_answer_relevancy
    failed = faith_drop > max_drop or rel_drop > max_drop
    return {
        "passed": not failed,
        "faithfulness_drop": round(faith_drop, 3),
        "relevancy_drop": round(rel_drop, 3),
        "reason": (f"faithfulness dropped {faith_drop:.0%}" if faith_drop > max_drop else
                    f"relevancy dropped {rel_drop:.0%}" if rel_drop > max_drop else "within tolerance"),
    }

print(f"  BASELINE:        faithfulness={BASELINE.avg_faithfulness}  relevancy={BASELINE.avg_answer_relevancy}")
print(f"  CANDIDATE (good): faithfulness={CANDIDATE_GOOD.avg_faithfulness}  relevancy={CANDIDATE_GOOD.avg_answer_relevancy}")
print(f"  CANDIDATE (bad):  faithfulness={CANDIDATE_BAD.avg_faithfulness}  relevancy={CANDIDATE_BAD.avg_answer_relevancy}\n")

gate_good = regression_gate(BASELINE, CANDIDATE_GOOD)
gate_bad = regression_gate(BASELINE, CANDIDATE_BAD)

print(f"  Gate result for GOOD candidate: {'PASS' if gate_good['passed'] else 'FAIL'} ({gate_good['reason']})")
print(f"  Gate result for BAD candidate:  {'PASS' if gate_bad['passed'] else 'FAIL'} ({gate_bad['reason']})")
print("""
  In a real CI/CD pipeline, the BAD candidate's failed gate would
  block the deploy automatically — the same mechanism as a failing
  unit test, just measuring LLM-judged quality instead of code
  correctness.
""")

# ── B4: Prompt A/B comparison ────────────────────────────────────────────
sep("B4. Prompt A/B Comparison — Same Dataset, Two Prompts, Compared", "-")
print("""  Instead of changing a prompt and hoping it's better, run BOTH
  versions against the IDENTICAL dataset and compare. This turns a
  prompt-engineering decision into a measured one.
""")

PROMPT_A = (
    "You are TechCorp HR assistant. Answer from the context. "
    "If not covered, say so."
)
PROMPT_B = (
    "You are TechCorp's HR assistant. Answer ONLY using the provided "
    "context below. Cite the specific policy section number. If the "
    "context does not cover the question, respond exactly: "
    "'Not covered in policy — contact hr@techcorp.in'."
)

def simulate_prompt_run(prompt_name: str, dataset, base_faithfulness: float,
                          base_relevancy: float) -> dict:
    """Simulates scoring each dataset example under a given prompt."""
    per_example = []
    for ex in dataset:
        jitter = (hash(ex.question + prompt_name) % 7 - 3) / 100
        per_example.append({
            "question": ex.question,
            "faithfulness": round(min(1.0, max(0.0, base_faithfulness + jitter)), 3),
            "answer_relevancy": round(min(1.0, max(0.0, base_relevancy + jitter)), 3),
        })
    avg_f = round(sum(e["faithfulness"] for e in per_example) / len(per_example), 3)
    avg_r = round(sum(e["answer_relevancy"] for e in per_example) / len(per_example), 3)
    return {"prompt_name": prompt_name, "per_example": per_example,
             "avg_faithfulness": avg_f, "avg_answer_relevancy": avg_r}

result_a = simulate_prompt_run("PROMPT_A (loose)", HR_POLICY_DATASET,
                                  base_faithfulness=0.82, base_relevancy=0.85)
result_b = simulate_prompt_run("PROMPT_B (strict, cites sections)", HR_POLICY_DATASET,
                                  base_faithfulness=0.94, base_relevancy=0.91)

print(f"  {'Prompt':<35} {'Avg Faithfulness':<18} {'Avg Relevancy'}")
print("  " + "-" * 70)
for r in [result_a, result_b]:
    print(f"  {r['prompt_name']:<35} {r['avg_faithfulness']:<18} {r['avg_answer_relevancy']}")

winner = max([result_a, result_b], key=lambda r: r["avg_faithfulness"] + r["avg_answer_relevancy"])
print(f"\n  WINNER: {winner['prompt_name']}")
print("""
  PROMPT_B wins here because it's more SPECIFIC about grounding
  (cite section numbers) and gives an EXACT refusal string instead
  of a vague "say so" instruction — specificity in the prompt itself
  tends to raise faithfulness scores, which is exactly what this
  A/B comparison measured rather than assumed.
""")

# ── B5: Cost and latency alerting with real thresholds ─────────────────
sep("B5. Cost and Latency Alerting — Real Thresholds, Not Just Logs", "-")
print("""  D13_2 logged latency and cost per step. Logging isn't alerting —
  an alert means a THRESHOLD is checked and something actionable
  happens when it's crossed.
""")

@dataclass
class AlertThresholds:
    max_latency_s: float = 5.0
    max_cost_per_query_inr: float = 0.01
    min_faithfulness: float = 0.80

def check_alerts(run: EvalRun, thresholds: AlertThresholds) -> list:
    alerts = []
    if run.avg_latency_s > thresholds.max_latency_s:
        alerts.append(f"LATENCY ALERT: {run.avg_latency_s}s exceeds {thresholds.max_latency_s}s threshold")
    if run.avg_cost_inr > thresholds.max_cost_per_query_inr:
        alerts.append(f"COST ALERT: Rs.{run.avg_cost_inr} exceeds Rs.{thresholds.max_cost_per_query_inr} threshold")
    if run.avg_faithfulness < thresholds.min_faithfulness:
        alerts.append(f"QUALITY ALERT: faithfulness {run.avg_faithfulness} below {thresholds.min_faithfulness} threshold")
    return alerts

thresholds = AlertThresholds(max_latency_s=5.0, max_cost_per_query_inr=0.01, min_faithfulness=0.80)
slow_expensive_run = simulate_eval_run("prod_run_42", faithfulness=0.85, relevancy=0.87,
                                          latency=6.2, cost=0.013)

alerts = check_alerts(slow_expensive_run, thresholds)
print(f"  Checking run 'prod_run_42' against thresholds "
      f"(max_latency={thresholds.max_latency_s}s, max_cost=Rs.{thresholds.max_cost_per_query_inr}, "
      f"min_faithfulness={thresholds.min_faithfulness}):\n")
if alerts:
    for a in alerts:
        print(f"    ALERT: {a}")
else:
    print("    No alerts triggered.")
print("""
  In production these checks run automatically after each batch of
  traffic (hourly/daily), and a triggered alert pages whoever owns
  the pipeline — the same operational discipline as infrastructure
  monitoring, applied to LLM-specific signals.
""")

# ── B6: Connecting to D12_6's drift monitor ─────────────────────────────
sep("B6. Connecting This File's Metrics to D12_6's Drift Monitor", "-")
print("""  D12_6 monitored ROUTER accuracy drift. This file monitors RAG
  ANSWER quality, latency, and cost. In a real system these are two
  views into the SAME pipeline's health — worth tracking on one
  combined dashboard, not two separate tools nobody looks at together.
""")

combined_dashboard = {
    "router_accuracy_trend": [0.95, 0.90, 0.90],
    "rag_faithfulness_latest": BASELINE.avg_faithfulness,
    "rag_avg_cost_inr": BASELINE.avg_cost_inr,
    "active_alerts": len(alerts),
}
print(f"  Combined health snapshot: {combined_dashboard}")
print("""
  This is exactly the shape of dashboard the capstone project's
  observability module will produce: router health + RAG answer
  quality + cost + active alerts, all in one place.
""")

sep("D13_5 COMPLETE")
print(f"""  Key takeaways (everything D13_2 was missing for production):
  1. A persistent DATASET (not a one-off script) is what makes
     before/after and A/B comparisons meaningful over time.
  2. Regression gates turn eval scores into an automated CI/CD
     pass/fail check — the BAD candidate above correctly failed.
  3. A/B comparison on the SAME dataset replaces "I think this
     prompt is better" with a measured faithfulness/relevancy number.
  4. Alerting means checking real THRESHOLDS and triggering an
     action — not just writing a number to a log file.
  5. Router health (D12_6) and RAG answer quality (this file) belong
     on one combined dashboard — that's what the capstone builds.
""")
