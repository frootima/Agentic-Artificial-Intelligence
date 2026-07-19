"""
observability.py — Advanced RAG Capstone: Observability Module
=====================================================================
Production version of D13_5: per-request tracing, regression gates
against a stored baseline, and threshold-based alerting. Designed to
wrap every call through pipeline.py's answer_question().

Self-test: python observability.py
"""
import json
import time
import uuid
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, List, Dict

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)-7s | %(name)-18s | %(message)s",
)
log = logging.getLogger("AdvRAGCapstone")


@dataclass
class TraceStep:
    name: str
    latency_s: float
    meta: dict = field(default_factory=dict)


@dataclass
class Trace:
    trace_id: str
    question: str
    started_at: float
    steps: List[TraceStep] = field(default_factory=list)
    total_latency_s: Optional[float] = None
    total_cost_inr: float = 0.0
    answer_preview: Optional[str] = None


class Tracer:
    """Local observability — always works, no external dependency.
    If LANGCHAIN_API_KEY is set elsewhere in the app, LangSmith
    tracing runs in PARALLEL automatically (see D13_2/D13_5); this
    class is the guaranteed-available fallback and local record."""

    def __init__(self):
        self.traces: List[Trace] = []

    def start(self, question: str) -> Trace:
        trace = Trace(trace_id=str(uuid.uuid4())[:8], question=question, started_at=time.time())
        self.traces.append(trace)
        log.info(f"TRACE {trace.trace_id} START | {question[:60]}")
        return trace

    def step(self, trace: Trace, name: str, latency_s: float, **meta):
        trace.steps.append(TraceStep(name, round(latency_s, 4), meta))
        log.info(f"TRACE {trace.trace_id} STEP  | {name:<28} {latency_s:.3f}s  {meta}")

    def end(self, trace: Trace, answer: str, cost_inr: float = 0.0):
        trace.total_latency_s = round(time.time() - trace.started_at, 3)
        trace.total_cost_inr = round(cost_inr, 5)
        trace.answer_preview = answer[:120]
        log.info(f"TRACE {trace.trace_id} END   | {trace.total_latency_s}s  Rs.{trace.total_cost_inr}")
        return trace

    def save(self, path: str = "capstone_traces.json"):
        Path(path).write_text(json.dumps(
            [vars(t) | {"steps": [vars(s) for s in t.steps]} for t in self.traces],
            indent=2, default=str))


@dataclass
class EvalRun:
    run_id: str
    avg_faithfulness: float
    avg_answer_relevancy: float
    avg_latency_s: float
    avg_cost_inr: float


def regression_gate(baseline: EvalRun, candidate: EvalRun, max_drop: float = 0.05) -> dict:
    faith_drop = baseline.avg_faithfulness - candidate.avg_faithfulness
    rel_drop = baseline.avg_answer_relevancy - candidate.avg_answer_relevancy
    failed = faith_drop > max_drop or rel_drop > max_drop
    reason = ("faithfulness dropped %.0f%%" % (faith_drop * 100) if faith_drop > max_drop else
              "relevancy dropped %.0f%%" % (rel_drop * 100) if rel_drop > max_drop else "within tolerance")
    return {"passed": not failed, "faithfulness_drop": round(faith_drop, 3),
             "relevancy_drop": round(rel_drop, 3), "reason": reason}


@dataclass
class AlertThresholds:
    max_latency_s: float = 5.0
    max_cost_per_query_inr: float = 0.01
    min_faithfulness: float = 0.80


def check_alerts(run: EvalRun, thresholds: AlertThresholds) -> List[str]:
    alerts = []
    if run.avg_latency_s > thresholds.max_latency_s:
        alerts.append(f"LATENCY ALERT: {run.avg_latency_s}s exceeds {thresholds.max_latency_s}s")
    if run.avg_cost_inr > thresholds.max_cost_per_query_inr:
        alerts.append(f"COST ALERT: Rs.{run.avg_cost_inr} exceeds Rs.{thresholds.max_cost_per_query_inr}")
    if run.avg_faithfulness < thresholds.min_faithfulness:
        alerts.append(f"QUALITY ALERT: faithfulness {run.avg_faithfulness} below {thresholds.min_faithfulness}")
    return alerts


if __name__ == "__main__":
    print("=" * 62)
    print("  observability.py SELF-TEST")
    print("=" * 62)

    tests_passed, tests_total = 0, 0

    def check(label, condition):
        global tests_passed, tests_total
        tests_total += 1
        tests_passed += condition
        print(f"  [{'PASS' if condition else 'FAIL'}] {label}")

    tracer = Tracer()
    trace = tracer.start("How many sick days do I get?")
    tracer.step(trace, "cache_lookup", 0.01, hit=False)
    tracer.step(trace, "hybrid_route", 0.05, route="simple")
    tracer.step(trace, "retrieve", 0.12, k=2)
    tracer.step(trace, "generate", 1.40, tokens=180)
    tracer.end(trace, "You get 12 sick days per year.", cost_inr=0.003)

    check("Trace recorded all 4 steps", len(trace.steps) == 4)
    check("Trace total_latency_s was computed (non-negative, not None)",
      trace.total_latency_s is not None and trace.total_latency_s >= 0)

    baseline = EvalRun("baseline", 0.91, 0.88, 2.1, 0.004)
    good_candidate = EvalRun("good", 0.93, 0.90, 1.9, 0.0038)
    bad_candidate = EvalRun("bad", 0.76, 0.71, 2.0, 0.004)

    gate_good = regression_gate(baseline, good_candidate)
    gate_bad = regression_gate(baseline, bad_candidate)
    check("Regression gate passes a genuinely better candidate", gate_good["passed"] is True)
    check("Regression gate fails a candidate with a real quality drop", gate_bad["passed"] is False)

    thresholds = AlertThresholds(max_latency_s=5.0, max_cost_per_query_inr=0.01, min_faithfulness=0.80)
    slow_run = EvalRun("slow", 0.85, 0.87, 6.2, 0.013)
    alerts = check_alerts(slow_run, thresholds)
    check("Alerting correctly fires both latency and cost alerts on a bad run",
          len(alerts) == 2)

    healthy_run = EvalRun("healthy", 0.90, 0.88, 2.0, 0.004)
    check("Alerting stays silent on a healthy run",
          len(check_alerts(healthy_run, thresholds)) == 0)

    print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")
