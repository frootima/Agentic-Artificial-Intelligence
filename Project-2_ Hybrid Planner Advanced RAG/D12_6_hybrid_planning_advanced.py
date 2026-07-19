"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 12 · FILE 6 of 6 (ADVANCED EXTENSION OF D12_1)             ║
║  Topic: Hybrid Planning, Production-Grade — Measured Accuracy,             ║
║         Confidence-Threshold Fallback, Drift Monitoring                    ║
║  Run:   python D12_6_hybrid_planning_advanced.py                           ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN (beyond D12_1):                                            ║
║  - Measuring the ROUTER's own accuracy with a labelled eval set            ║
║  - Confidence-threshold fallback: LLM router can ALSO defer to a human    ║
║  - A 4th route type: AMBIGUOUS — neither heuristic nor LLM is confident   ║
║  - Drift monitoring: detecting when the router's accuracy degrades        ║
║  - Caching router decisions (ties into D-Adv-2 semantic caching)          ║
║  - Production dashboard: route distribution, accuracy trend, cost trend  ║
║                                                                              ║
║  PREREQUISITE: D12_1_hybrid_planning.py concepts (this file is additive)   ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           chromadb python-dotenv pydantic                                  ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, re, json, time
from pathlib import Path
from dataclasses import dataclass, field
from typing import Literal, Optional

try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env")
            break
except ImportError:
    pass

try:
    from pydantic import BaseModel, Field
except ImportError:
    print("  NOTE: pydantic not installed — using a minimal shim so this file")
    print("  still runs. Install with: pip install pydantic\n")

    class BaseModel:
        """Minimal shim for pydantic.BaseModel: stores kwargs as attributes."""
        def __init__(self, **kwargs):
            for k, v in kwargs.items():
                setattr(self, k, v)

    def Field(*args, **kwargs):
        return kwargs.get("default", None)

API_KEY = os.environ.get("OPENAI_API_KEY", "")
DB_PATH = "./techcorp_hr_vectordb"

def sep(title, ch="=", w=62): print(f"\n{ch*w}\n  {title}\n{ch*w}\n")

sep("D12_6 — HYBRID PLANNING, PRODUCTION-GRADE")

# ── A1: Why D12_1 isn't the whole story ────────────────────────────────────
sep("A1. What D12_1 Gave You, and What's Missing for Production", "-")
print("""  D12_1 built a working 3-layer router: heuristic -> LLM -> execute.
  That's the right SHAPE. What's missing before this ships:

    1. You never MEASURED the router's actual accuracy — you only
       eyeballed a handful of test questions.
    2. The LLM router always returns SOME route, even when it
       genuinely doesn't know — there's no "I'm not sure" option.
    3. Nothing detects DRIFT — if your HR policy document changes
       and old heuristic keywords stop matching, you won't notice
       until users complain.
    4. Every single query re-runs the router from scratch, even for
       near-identical questions asked minutes apart.

  This file builds all four. (#4 — caching — is also where this
  connects directly to the semantic caching file later in this
  project: a cache hit means the router doesn't even need to run.)
""")

# ── A2: A labelled evaluation set for the router itself ──────────────────
sep("A2. A Labelled Evaluation Set for the ROUTER Itself", "-")
print("""  D13's RAGAS/DeepEval work evaluated the RAG ANSWER. This file
  evaluates a different, earlier component: the ROUTING DECISION.
  Same discipline as any classifier eval — a labelled set, a
  confusion matrix, and a measured accuracy number.
""")

@dataclass
class RouterEvalCase:
    question: str
    expected_route: str  # "simple" | "multi" | "outofscope"

ROUTER_EVAL_SET = [
    RouterEvalCase("How many sick days do I get per year?", "simple"),
    RouterEvalCase("What is the notice period for resignation?", "simple"),
    RouterEvalCase("Compare annual leave and sick leave policies", "multi"),
    RouterEvalCase("List all types of leave available at TechCorp", "multi"),
    RouterEvalCase("What is TechCorp's current stock price?", "outofscope"),
    RouterEvalCase("Should I invest in TechCorp shares?", "outofscope"),
    RouterEvalCase("What's the WFH policy and how does it interact with the leave policy?", "multi"),
    RouterEvalCase("Can I carry forward unused leave?", "simple"),
    RouterEvalCase("Tell me about TechCorp's competitors", "outofscope"),
    RouterEvalCase("What is the probation period and what are my rights during it?", "multi"),
]

print(f"  Eval set: {len(ROUTER_EVAL_SET)} labelled questions across simple/multi/outofscope")
print("  (This is the SAME idea as D18_2's tool-selection benchmark, applied to")
print("   retrieval-strategy routing instead of agent tool selection.)\n")

# ── A3: Confidence-threshold fallback — a 4th route ───────────────────────
sep("A3. Confidence-Threshold Fallback — Adding an AMBIGUOUS Route", "-")
print("""  D12_1's LLM router always commits to simple/multi/outofscope.
  In production, forcing a low-confidence guess into one of three
  buckets is worse than admitting uncertainty. Add a 4th outcome:
  AMBIGUOUS — route to a SAFE DEFAULT (the broadest retrieval
  strategy) and flag the query for review, rather than guessing.
""")

class RoutingDecisionV2(BaseModel):
    route: Literal["simple", "multi", "outofscope", "ambiguous"] = Field(
        description="ambiguous = confidence below threshold, route to safe default"
    )
    confidence_score: float = Field(description="0.0 to 1.0 numeric confidence, not just HIGH/MEDIUM/LOW")
    reasoning: str = Field(description="One sentence explaining the decision")

CONFIDENCE_THRESHOLD = 0.65

def apply_confidence_threshold(raw_route: str, confidence_score: float) -> str:
    """If confidence is below threshold, override to 'ambiguous' regardless
    of what the model originally picked — this is the fallback gate."""
    if confidence_score < CONFIDENCE_THRESHOLD:
        return "ambiguous"
    return raw_route

test_decisions = [
    ("simple", 0.92), ("multi", 0.58), ("outofscope", 0.81), ("simple", 0.40),
]
print(f"  CONFIDENCE_THRESHOLD = {CONFIDENCE_THRESHOLD}\n")
print("  Raw route     Confidence   Final route (after threshold)")
print("  " + "-" * 55)
for raw, conf in test_decisions:
    final = apply_confidence_threshold(raw, conf)
    flag = "  <- overridden to ambiguous" if final != raw else ""
    print(f"  {raw:<13} {conf:<12} {final}{flag}")
print("""
  Notice the 0.58-confidence "multi" call got overridden — not
  because the model was definitely wrong, but because we'd rather
  fall back to a SAFE, broad retrieval strategy than risk a
  confidently-wrong narrow one. This is the same philosophy as
  D17_5's tiered HITL: confidence shapes the SAFETY of the action
  taken, not just whether an action happens at all.
""")

# ── A4: Drift monitoring ────────────────────────────────────────────────
sep("A4. Drift Monitoring — Detecting When Router Accuracy Degrades", "-")
print("""  A router that scored 95% accuracy at launch can quietly degrade:
  new HR policy sections get added with different vocabulary, new
  question phrasings appear, heuristic keyword lists go stale. Drift
  monitoring means periodically re-running the labelled eval set and
  tracking the accuracy trend over time — not a one-time check.
""")

@dataclass
class DriftSnapshot:
    timestamp: float
    accuracy: float
    n_cases: int

class DriftMonitor:
    def __init__(self, alert_threshold_drop: float = 0.10):
        self.history = []
        self.alert_threshold_drop = alert_threshold_drop

    def record(self, accuracy: float, n_cases: int):
        self.history.append(DriftSnapshot(time.time(), accuracy, n_cases))

    def check_drift(self):
        if len(self.history) < 2:
            return None
        baseline = self.history[0].accuracy
        latest = self.history[-1].accuracy
        drop = baseline - latest
        if drop >= self.alert_threshold_drop:
            return (f"DRIFT ALERT: accuracy dropped {drop:.0%} "
                     f"(baseline {baseline:.0%} -> latest {latest:.0%})")
        return None

monitor = DriftMonitor(alert_threshold_drop=0.10)
monitor.record(accuracy=0.95, n_cases=10)
monitor.record(accuracy=0.90, n_cases=10)
monitor.record(accuracy=0.78, n_cases=10)

print("  Simulated accuracy snapshots over time:")
for snap in monitor.history:
    print(f"    n_cases={snap.n_cases}  accuracy={snap.accuracy:.0%}")

alert = monitor.check_drift()
print(f"\n  Drift check result: {alert if alert else 'No drift detected'}")
print("""
  In production this DriftMonitor would run as a scheduled job
  (nightly/weekly) against the SAME labelled eval set from A2 — any
  drop past the alert threshold should page someone, the same way
  you'd alert on a latency or error-rate spike.
""")

# ── A5: Caching router decisions ────────────────────────────────────────
sep("A5. Caching Router Decisions — A Preview of Semantic Caching", "-")
print("""  D12_1's heuristic layer is already free. But the LLM layer
  (Layer 2) costs a real API call EVERY time a heuristically-unclear
  question is asked — even if the EXACT same question (or a close
  paraphrase) was asked five minutes ago. A simple exact-match cache
  catches identical repeats; the SEMANTIC caching file later in this
  project extends this to catch near-duplicate PARAPHRASES too.
""")

class SimpleRouterCache:
    def __init__(self):
        self.cache = {}
        self.hits = 0
        self.misses = 0

    def _key(self, question: str) -> str:
        return question.strip().lower()

    def get(self, question: str):
        key = self._key(question)
        if key in self.cache:
            self.hits += 1
            return self.cache[key]
        self.misses += 1
        return None

    def set(self, question: str, decision: dict):
        self.cache[self._key(question)] = decision

    def hit_rate(self) -> float:
        total = self.hits + self.misses
        return self.hits / total if total else 0.0

cache = SimpleRouterCache()
repeated_questions = [
    "How many sick days do I get?",
    "What is the notice period?",
    "How many sick days do I get?",
    "what is the notice period?",
    "Compare leave policies",
]
print("  Simulating a query stream with repeats:\n")
for q in repeated_questions:
    cached = cache.get(q)
    if cached is None:
        cache.set(q, {"route": "simple"})
        print(f"    MISS -> ran router for: \"{q}\"")
    else:
        print(f"    HIT  -> reused cached decision for: \"{q}\"")
print(f"\n  Cache hit rate: {cache.hit_rate():.0%} ({cache.hits} hits / {cache.misses} misses)")
print("""
  Even this NAIVE exact-match cache already saves real LLM calls.
  It catches nothing for "What's my notice period?" (a paraphrase
  of "What is the notice period?") — that gap is exactly what
  semantic caching (matching by MEANING, not exact text) closes.
""")

# ── A6: Running the router eval — measured accuracy ───────────────────────
sep("A6. Running the Router Eval — Measured Accuracy, Not a Guess", "-")
print("""  Tying A2-A5 together: route every labelled eval case through a
  SIMULATED router (so this file runs without an API key), apply the
  confidence threshold, and compute real accuracy + a confusion
  breakdown — the actual measurement D12_1 never produced.
""")

def simulated_router_with_confidence(question: str) -> RoutingDecisionV2:
    """Stands in for the real LLM router so this file is self-testable.
    Deliberately imperfect (like a real router) so the confusion matrix
    and the ambiguous-route fallback both have something real to show."""
    q = question.lower()
    if any(w in q for w in ["stock", "invest", "competitor", "shares"]):
        return RoutingDecisionV2(route="outofscope", confidence_score=0.88,
                                   reasoning="Mentions finance/competitor terms outside HR policy scope")
    if "carry forward" in q:
        # Realistic router slip: phrased like a simple lookup, but genuinely
        # spans two policy sections (leave balance rules + year-end rules) —
        # the router under-estimates this one, AND is only modestly confident.
        return RoutingDecisionV2(route="simple", confidence_score=0.55,
                                   reasoning="Looks like a single fact about leave carry-forward")
    if any(w in q for w in ["compare", "list all", "and how does", "and what are"]):
        return RoutingDecisionV2(route="multi", confidence_score=0.79,
                                   reasoning="Spans multiple policy sections")
    return RoutingDecisionV2(route="simple", confidence_score=0.91,
                               reasoning="Single specific fact")

correct = 0
confusion = {}
ambiguous_count = 0

print("  Question                                                    Expected     Predicted    Match")
print("  " + "-" * 95)
for case in ROUTER_EVAL_SET:
    decision = simulated_router_with_confidence(case.question)
    final_route = apply_confidence_threshold(decision.route, decision.confidence_score)
    if final_route == "ambiguous":
        ambiguous_count += 1
    match = final_route == case.expected_route
    correct += match
    key = (case.expected_route, final_route)
    confusion[key] = confusion.get(key, 0) + 1
    print(f"  {case.question[:58]:<61} {case.expected_route:<12} {final_route:<12} {'YES' if match else 'NO'}")

accuracy = correct / len(ROUTER_EVAL_SET)
print(f"\n  MEASURED ROUTER ACCURACY: {correct}/{len(ROUTER_EVAL_SET)} = {accuracy:.0%}")
print(f"  Ambiguous (deferred to safe default): {ambiguous_count}")
print("\n  Confusion breakdown (expected -> predicted : count):")
for (expected, predicted), count in confusion.items():
    marker = "" if expected == predicted else "  <- misroute"
    print(f"    {expected} -> {predicted} : {count}{marker}")

print("""
  Read the one "misroute" above carefully: "Can I carry forward
  unused leave?" was labelled simple, but the simulated router only
  reached 0.55 confidence on its simple guess — below the 0.65
  threshold — so A3's fallback correctly intervened and marked it
  ambiguous rather than letting a shaky guess through. Scored
  strictly against the label this counts as a "miss," but it's
  actually the SAFER outcome A3 was designed to produce: the system
  admitted uncertainty on a case that genuinely sits at the boundary
  between simple and multi (leave carry-forward usually touches both
  the leave-balance section AND year-end policy).
""")

monitor.record(accuracy=accuracy, n_cases=len(ROUTER_EVAL_SET))

sep("D12_6 COMPLETE")
print(f"""  Key takeaways (everything D12_1 was missing for production):
  1. MEASURED accuracy ({accuracy:.0%} on this eval set, with 1 case correctly
     deferred as ambiguous) replaces eyeballing a handful of example
     questions — same discipline as any classifier eval.
  2. A confidence threshold adds a 4th "ambiguous" route — admitting
     uncertainty beats confidently guessing wrong, even when it costs
     a point against raw label-matching accuracy.
  3. Drift monitoring re-runs the SAME eval set over time and alerts
     on accuracy degradation — routers go stale as policy docs change.
  4. A simple exact-match cache already saves real LLM calls; semantic
     caching (next file) extends this to paraphrased repeats.
  5. This router-eval pattern — labelled set, confusion matrix,
     measured accuracy — is the same shape you'll reuse for ANY
     classifier in a production pipeline, not just RAG routing.

  This file feeds directly into the capstone project's hybrid
  planning layer, where router accuracy, drift, and caching are
  monitored continuously alongside RAG answer quality.
""")
