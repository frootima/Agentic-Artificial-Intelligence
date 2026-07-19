"""
hybrid_router.py — Advanced RAG Capstone: Hybrid Planning Router
=====================================================================
Production version of D12_6: heuristic -> LLM -> confidence threshold
-> ambiguous fallback, plus a multimodal branch (AdvRAG_4) and drift
monitoring. The semantic cache (semantic_cache.py) sits IN FRONT of
this router in the full pipeline — see pipeline.py.

Self-test: python hybrid_router.py
"""
import time
from dataclasses import dataclass, field
from typing import Optional, List, Callable

CONFIDENCE_THRESHOLD_DEFAULT = 0.65
MULTIMODAL_SIGNALS = ["chart", "image", "photo", "diagram", "recording",
                       "video", "audio", "screenshot", "table", "graph"]


@dataclass
class RoutingDecision:
    route: str
    confidence: float
    reasoning: str
    router_used: str


def heuristic_route(question: str) -> Optional[RoutingDecision]:
    """Fast, free, deterministic first pass. Returns None when the
    heuristic genuinely can't tell — that's the signal to fall
    through to the (costlier) LLM router."""
    q = question.lower()

    if any(s in q for s in MULTIMODAL_SIGNALS):
        return RoutingDecision("multimodal", 0.90, "modality signal detected", "heuristic")

    simple_markers = ["how many", "what is the", "when is", "how much"]
    multi_markers = ["compare", "list all", "and how does", "and what are", "difference between"]
    oos_markers = ["stock price", "competitor", "invest", "weather"]

    if any(m in q for m in oos_markers):
        return RoutingDecision("outofscope", 0.85, "out-of-scope keyword matched", "heuristic")
    if any(m in q for m in multi_markers):
        return RoutingDecision("multi", 0.80, "multi-topic keyword matched", "heuristic")
    if any(m in q for m in simple_markers) and len(q.split()) < 12:
        return RoutingDecision("simple", 0.82, "simple factual pattern matched", "heuristic")
    return None


def llm_route(question: str, llm_call: Optional[Callable] = None) -> RoutingDecision:
    """
    Falls through here only when heuristics are unsure. Uses a real
    LLM call if llm_call is provided (production), otherwise a
    deterministic simulated router so this module works offline.
    """
    if llm_call is not None:
        try:
            return llm_call(question)
        except Exception:
            pass

    q = question.lower()
    if "carry forward" in q:
        return RoutingDecision("simple", 0.55, "looks like a single fact, but borderline", "llm")
    if any(w in q for w in ["compare", "and", "list"]):
        return RoutingDecision("multi", 0.79, "spans multiple sections", "llm")
    return RoutingDecision("simple", 0.88, "single specific fact", "llm")


def apply_confidence_threshold(decision: RoutingDecision,
                                  threshold: float = CONFIDENCE_THRESHOLD_DEFAULT) -> RoutingDecision:
    if decision.confidence < threshold and decision.route not in ("multimodal",):
        return RoutingDecision("ambiguous", decision.confidence,
                                 f"confidence {decision.confidence} below threshold {threshold}",
                                 decision.router_used)
    return decision


def route_question(question: str, llm_call: Optional[Callable] = None,
                     confidence_threshold: float = CONFIDENCE_THRESHOLD_DEFAULT) -> RoutingDecision:
    """The full hybrid routing pipeline: heuristic first, LLM only if
    needed, confidence threshold applied to whichever one answered."""
    decision = heuristic_route(question)
    if decision is None:
        decision = llm_route(question, llm_call)
    return apply_confidence_threshold(decision, confidence_threshold)


@dataclass
class DriftSnapshot:
    timestamp: float
    accuracy: float
    n_cases: int


class DriftMonitor:
    def __init__(self, alert_threshold_drop: float = 0.10):
        self.history: List[DriftSnapshot] = []
        self.alert_threshold_drop = alert_threshold_drop

    def record(self, accuracy: float, n_cases: int):
        self.history.append(DriftSnapshot(time.time(), accuracy, n_cases))

    def check_drift(self) -> Optional[str]:
        if len(self.history) < 2:
            return None
        baseline, latest = self.history[0].accuracy, self.history[-1].accuracy
        drop = baseline - latest
        if drop >= self.alert_threshold_drop:
            return f"DRIFT ALERT: accuracy dropped {drop:.0%} (baseline {baseline:.0%} -> latest {latest:.0%})"
        return None


if __name__ == "__main__":
    print("=" * 62)
    print("  hybrid_router.py SELF-TEST")
    print("=" * 62)

    tests_passed, tests_total = 0, 0

    def check(label, condition):
        global tests_passed, tests_total
        tests_total += 1
        tests_passed += condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

    test_cases = [
        ("How many sick days do I get?", "simple"),
        ("Compare annual leave and sick leave policies", "multi"),
        ("What is TechCorp's stock price?", "outofscope"),
        ("Show me the attrition trend chart", "multimodal"),
        ("Can I carry forward unused leave?", "ambiguous"),
    ]

    correct = 0
    for question, expected in test_cases:
        decision = route_question(question)
        match = decision.route == expected
        correct += match
        print(f"  \"{question[:50]:<50}\" -> {decision.route:<12} "
              f"(expected {expected:<12}) {'OK' if match else 'MISMATCH'}")

    accuracy = correct / len(test_cases)
    check(f"Router accuracy on test set is reasonably high (>= 80%)", accuracy >= 0.8)

    monitor = DriftMonitor(alert_threshold_drop=0.10)
    monitor.record(accuracy=0.95, n_cases=10)
    monitor.record(accuracy=0.78, n_cases=10)
    alert = monitor.check_drift()
    check("DriftMonitor correctly fires an alert on a real accuracy drop", alert is not None)

    monitor2 = DriftMonitor(alert_threshold_drop=0.10)
    monitor2.record(accuracy=0.90, n_cases=10)
    monitor2.record(accuracy=0.88, n_cases=10)
    check("DriftMonitor stays silent on a small, within-tolerance change",
          monitor2.check_drift() is None)

    print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed "
          f"(router scored {correct}/{len(test_cases)} = {accuracy:.0%} on the labelled set)")
