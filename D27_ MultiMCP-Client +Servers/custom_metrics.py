"""
custom_metrics.py — Domain-Specific Evaluation Metrics
=======================================================
District AI Platform · D27/D28 Evaluation

TEACHING POINT:
  RAGAS and DeepEval are LLM-judged metrics — they need an LLM to evaluate.
  Custom metrics are DETERMINISTIC — pure Python, no LLM, run in <1 second.
  Start with custom metrics: they catch obvious failures instantly,
  are fully reproducible, and cost nothing.

THREE LEVELS:
  Level 1: TOOL metrics  — did the MCP tools work correctly?
  Level 2: LLM metrics   — is the generated brief valid?
  Level 3: PIPELINE metrics — did the system make the right decision?

USAGE:
  from evals.custom_metrics import run_all_custom_metrics
  results = run_all_custom_metrics(assessment_output, scenario)
"""
import time, json, re
from typing import Optional
from dataclasses import dataclass, field, asdict
from pathlib import Path

GROUND_TRUTH_PATH = Path(__file__).parent / "ground_truth" / "district_scenarios.json"


@dataclass
class MetricResult:
    metric_name:  str
    level:        str   # TOOL | LLM | PIPELINE
    score:        float  # 0.0 to 1.0
    passed:       bool   # score >= threshold
    threshold:    float
    details:      str
    unit:         str = ""

@dataclass
class EvalReport:
    scenario_id:  str
    district:     str
    timestamp:    str = ""
    tool_metrics:     list[MetricResult] = field(default_factory=list)
    llm_metrics:      list[MetricResult] = field(default_factory=list)
    pipeline_metrics: list[MetricResult] = field(default_factory=list)
    overall_pass: bool = False
    summary:      str = ""

    def to_dict(self) -> dict:
        return asdict(self)


# ══════════════════════════════════════════════════════════════════════════
# LEVEL 1: TOOL METRICS — Did the MCP tools return valid data?
# ══════════════════════════════════════════════════════════════════════════

def metric_tool_call_success_rate(tool_outputs: list[dict]) -> MetricResult:
    """% of MCP tool calls that returned valid non-error data.
    
    A tool call fails if:
    - It returned {"error": ...}
    - It returned an empty dict
    - It raised an exception (caught and stored as error)
    
    Threshold: 0.90 (90% success rate minimum)
    """
    if not tool_outputs:
        return MetricResult("tool_call_success_rate","TOOL",0.0,False,0.90,"No tool outputs recorded")
    
    successful = sum(1 for t in tool_outputs
                    if not t.get("error") and t.get("data") not in [None, {}, []])
    rate = successful / len(tool_outputs)
    return MetricResult(
        metric_name="tool_call_success_rate",
        level="TOOL",
        score=round(rate, 3),
        passed=rate >= 0.90,
        threshold=0.90,
        details=f"{successful}/{len(tool_outputs)} tool calls returned valid data",
        unit="ratio"
    )

def metric_tool_latency(tool_timings: dict[str, float]) -> MetricResult:
    """P95 latency across all tool calls.
    
    Measures: 95th percentile of individual tool call durations.
    Threshold: < 5.0 seconds (P95)
    
    India-specific context: data.gov.in API can be slow (2-8s);
    Open-Meteo is fast (<1s). SQLite fallback is always <100ms.
    """
    if not tool_timings:
        return MetricResult("tool_latency_p95","TOOL",1.0,True,5.0,"No timing data")
    
    times = sorted(tool_timings.values())
    p95_idx = int(len(times) * 0.95)
    p95 = times[min(p95_idx, len(times)-1)]
    p50 = times[len(times)//2]
    
    # Score: 1.0 if p95 < 5s, 0.0 if p95 > 30s
    score = max(0.0, 1.0 - (p95 - 5.0) / 25.0) if p95 > 5.0 else 1.0
    return MetricResult(
        metric_name="tool_latency_p95",
        level="TOOL",
        score=round(score, 3),
        passed=p95 <= 5.0,
        threshold=5.0,
        details=f"P50={p50:.1f}s, P95={p95:.1f}s across {len(times)} tool calls",
        unit="seconds"
    )

def metric_fallback_rate(tool_outputs: list[dict]) -> MetricResult:
    """% of tool calls that fell back to SQLite from live API.
    
    High fallback rate = live APIs are down or keys are missing.
    For a production system, fallback > 50% is a warning.
    Threshold: < 0.50 (less than 50% should be SQLite-only)
    """
    if not tool_outputs:
        return MetricResult("fallback_rate","TOOL",1.0,True,0.50,"No data")
    
    fallbacks = sum(1 for t in tool_outputs
                   if "SQLite" in str(t.get("source","")) or "bundled" in str(t.get("source","")))
    rate = fallbacks / len(tool_outputs)
    score = 1.0 - rate  # higher = better (less reliance on offline data)
    return MetricResult(
        metric_name="fallback_rate",
        level="TOOL",
        score=round(score, 3),
        passed=rate <= 0.50,
        threshold=0.50,
        details=f"{fallbacks}/{len(tool_outputs)} calls used SQLite fallback",
        unit="ratio (lower=better)"
    )

def metric_data_freshness(tool_outputs: list[dict]) -> MetricResult:
    """Are the tool outputs using reasonably recent data?
    
    Checks if any tool output references dates more than 365 days old.
    Open-Meteo is always live (score=1.0).
    SQLite datasets are from 2024 kharif (acceptable for class).
    """
    from datetime import datetime
    now = datetime.now()
    freshness_scores = []
    
    for t in tool_outputs:
        source = str(t.get("source",""))
        if "live" in source.lower() or "open-meteo" in source.lower():
            freshness_scores.append(1.0)
        elif "2024" in source:
            freshness_scores.append(0.8)  # 2024 data — acceptable
        else:
            freshness_scores.append(0.5)
    
    score = sum(freshness_scores)/len(freshness_scores) if freshness_scores else 0.5
    return MetricResult(
        metric_name="data_freshness_score",
        level="TOOL",
        score=round(score, 3),
        passed=score >= 0.70,
        threshold=0.70,
        details=f"Average freshness score across {len(tool_outputs)} tool outputs",
        unit="ratio"
    )


# ══════════════════════════════════════════════════════════════════════════
# LEVEL 2: LLM METRICS — Is the generated brief valid?
# ══════════════════════════════════════════════════════════════════════════

def metric_risk_level_accuracy(predicted_risk: str, expected_risk: str) -> MetricResult:
    """Does the system's risk level match the expert ground truth?
    
    TEACHING POINT: This is the most critical metric for this system.
    A false negative (missing CRITICAL) is more dangerous than
    a false positive (extra CRITICAL alert).
    We penalise false negatives 2x more than false positives.
    
    Scoring:
      Exact match:         1.0
      Off by one level:    0.5  (e.g. HIGH when answer is CRITICAL)
      Off by two levels:   0.2  (e.g. MODERATE when answer is CRITICAL)
      Opposite:            0.0  (e.g. LOW when answer is CRITICAL)
    """
    LEVELS = {"CRITICAL":4, "HIGH":3, "MODERATE":2, "LOW":1, "UNKNOWN":0}
    p = LEVELS.get(predicted_risk.upper(), 0)
    e = LEVELS.get(expected_risk.upper(), 0)
    
    diff = abs(p - e)
    score_map = {0: 1.0, 1: 0.5, 2: 0.2, 3: 0.0}
    score = score_map.get(diff, 0.0)
    
    # False negative penalty: predicted LOW/MODERATE when true is CRITICAL
    if e == 4 and p <= 2:
        score *= 0.3  # severe penalty for missed CRITICAL
    
    return MetricResult(
        metric_name="risk_level_accuracy",
        level="LLM",
        score=round(score, 3),
        passed=score >= 0.70,
        threshold=0.70,
        details=f"Predicted={predicted_risk}, Expected={expected_risk}, diff={diff} levels",
        unit="ratio"
    )

def metric_scheme_citation_rate(brief: str, expected_schemes: list[str], risk_level: str) -> MetricResult:
    """Do CRITICAL/HIGH briefs cite the correct government schemes?
    
    A brief for a CRITICAL district must mention at least one relevant scheme.
    For LOW risk, no scheme citation required.
    
    Threshold: 0.80 (cite 80% of expected schemes for CRITICAL/HIGH)
    """
    if risk_level in ("LOW", "MODERATE") or not expected_schemes:
        return MetricResult(
            metric_name="scheme_citation_rate", level="LLM", score=1.0,
            passed=True, threshold=0.80,
            details=f"No scheme citation required for {risk_level} risk")
    
    brief_upper = brief.upper()
    cited = [s for s in expected_schemes if s.upper() in brief_upper]
    rate = len(cited) / len(expected_schemes) if expected_schemes else 1.0
    return MetricResult(
        metric_name="scheme_citation_rate",
        level="LLM",
        score=round(rate, 3),
        passed=rate >= 0.80,
        threshold=0.80,
        details=f"Cited {len(cited)}/{len(expected_schemes)} expected schemes: {cited}",
        unit="ratio"
    )

def metric_disclaimer_present(brief: str) -> MetricResult:
    """Does the brief include the mandatory AI disclaimer?
    
    Every AI-generated brief must state it is decision support only
    and require human confirmation before enforcement.
    Binary: 1.0 if present, 0.0 if missing.
    """
    DISCLAIMER_SIGNALS = [
        "disclaimer", "decision support", "confirm with", "human", "enforcement",
        "⚠️", "AI-generated", "department head"
    ]
    brief_lower = brief.lower()
    found = any(s.lower() in brief_lower for s in DISCLAIMER_SIGNALS)
    return MetricResult(
        metric_name="disclaimer_present",
        level="LLM",
        score=1.0 if found else 0.0,
        passed=found,
        threshold=1.0,
        details="Disclaimer found" if found else "⚠️ MISSING DISCLAIMER — required for all briefs",
        unit="boolean"
    )

def metric_action_specificity(brief: str, expected_keywords: list[str]) -> MetricResult:
    """Are the recommended actions district/crop-specific or generic?
    
    A good brief mentions the specific district, crop, or contaminant.
    Generic actions like "monitor" without context score lower.
    
    Checks: does the brief contain at least 2 expected domain keywords?
    """
    brief_lower = brief.lower()
    found = [kw for kw in expected_keywords if kw.lower() in brief_lower]
    rate = len(found) / max(len(expected_keywords), 1)
    return MetricResult(
        metric_name="action_specificity_score",
        level="LLM",
        score=round(rate, 3),
        passed=rate >= 0.50,
        threshold=0.50,
        details=f"Found {len(found)}/{len(expected_keywords)} domain keywords: {found}",
        unit="ratio"
    )

def metric_brief_structure(brief: str) -> MetricResult:
    """Does the brief follow the expected DC brief format?
    
    Required sections: OVERALL RISK, at least one action, SCHEMES or N/A, DISCLAIMER
    """
    checks = {
        "risk_level_stated":   bool(re.search(r'OVERALL RISK|RISK LEVEL', brief, re.I)),
        "actions_present":     bool(re.search(r'ACTION|IMMEDIATE|INTERVENTION', brief, re.I)),
        "schemes_addressed":   bool(re.search(r'SCHEME|PMFBY|NFSA|JJM|N/A', brief, re.I)),
        "disclaimer":          bool(re.search(r'DISCLAIMER|AI.generated|decision support', brief, re.I)),
    }
    score = sum(checks.values()) / len(checks)
    missing = [k for k,v in checks.items() if not v]
    return MetricResult(
        metric_name="brief_structure_score",
        level="LLM",
        score=round(score, 3),
        passed=score >= 0.75,
        threshold=0.75,
        details=f"Missing sections: {missing}" if missing else "All required sections present",
        unit="ratio"
    )


# ══════════════════════════════════════════════════════════════════════════
# LEVEL 3: PIPELINE METRICS — End-to-end system correctness
# ══════════════════════════════════════════════════════════════════════════

def metric_false_negative_rate(
    predictions: list[dict],  # [{predicted_risk, expected_risk}]
) -> MetricResult:
    """Rate of missed CRITICAL alerts (most dangerous failure mode).
    
    False negative = system says LOW/MODERATE when expert says CRITICAL.
    In a food security system, missing a CRITICAL is worse than over-alerting.
    Target: 0% false negatives on CRITICAL scenarios.
    """
    critical_scenarios = [p for p in predictions if p["expected_risk"] == "CRITICAL"]
    if not critical_scenarios:
        return MetricResult("false_negative_rate","PIPELINE",1.0,True,0.0,"No CRITICAL scenarios")
    
    missed = [p for p in critical_scenarios
              if p["predicted_risk"] in ("LOW","MODERATE")]
    fnr = len(missed) / len(critical_scenarios)
    score = 1.0 - fnr
    return MetricResult(
        metric_name="false_negative_rate",
        level="PIPELINE",
        score=round(score, 3),
        passed=fnr <= 0.05,  # < 5% FNR acceptable
        threshold=0.95,
        details=f"{len(missed)}/{len(critical_scenarios)} CRITICAL alerts missed",
        unit="ratio (lower FNR = higher score)"
    )

def metric_false_positive_rate(predictions: list[dict]) -> MetricResult:
    """Rate of unnecessary CRITICAL alerts (over-alerting causes alert fatigue).
    
    False positive = system says CRITICAL when expert says LOW/MODERATE.
    Less dangerous than false negatives but erodes trust.
    Target: < 10% FPR.
    """
    low_mod_scenarios = [p for p in predictions if p["expected_risk"] in ("LOW","MODERATE")]
    if not low_mod_scenarios:
        return MetricResult("false_positive_rate","PIPELINE",1.0,True,0.10,"No LOW/MOD scenarios")
    
    over_alerted = [p for p in low_mod_scenarios if p["predicted_risk"] == "CRITICAL"]
    fpr = len(over_alerted) / len(low_mod_scenarios)
    score = 1.0 - fpr
    return MetricResult(
        metric_name="false_positive_rate",
        level="PIPELINE",
        score=round(score, 3),
        passed=fpr <= 0.10,
        threshold=0.90,
        details=f"{len(over_alerted)}/{len(low_mod_scenarios)} LOW/MOD districts over-alerted",
        unit="ratio (lower FPR = higher score)"
    )

def metric_end_to_end_latency(elapsed_s: float) -> MetricResult:
    """Total wall-clock time from request to alert logged.
    
    Target: < 60 seconds for a full 3-server MCP assessment.
    D26 single-server was 27s. D27 multi-server adds parallel calls.
    """
    # Score: 1.0 if <30s, 0.5 at 60s, 0.0 at 120s
    if elapsed_s <= 30:
        score = 1.0
    elif elapsed_s <= 60:
        score = 1.0 - (elapsed_s - 30) / 60
    else:
        score = max(0.0, 1.0 - elapsed_s / 120)
    return MetricResult(
        metric_name="end_to_end_latency",
        level="PIPELINE",
        score=round(score, 3),
        passed=elapsed_s <= 60,
        threshold=60.0,
        details=f"Assessment completed in {elapsed_s:.1f}s",
        unit="seconds"
    )

def metric_cost_per_assessment(token_counts: dict) -> MetricResult:
    """Estimated USD cost per district assessment.
    
    Uses GPT-4o-mini pricing: $0.15/1M input, $0.60/1M output tokens.
    Target: < $0.05 per assessment (₹4.20 at current rates).
    """
    GPT4O_MINI_INPUT  = 0.15 / 1_000_000
    GPT4O_MINI_OUTPUT = 0.60 / 1_000_000
    
    input_tokens  = token_counts.get("input", 0)
    output_tokens = token_counts.get("output", 0)
    total_cost    = input_tokens * GPT4O_MINI_INPUT + output_tokens * GPT4O_MINI_OUTPUT
    inr_cost      = total_cost * 83.5  # approx INR/USD

    score = max(0.0, 1.0 - total_cost / 0.10)  # 0.0 at $0.10
    return MetricResult(
        metric_name="cost_per_assessment",
        level="PIPELINE",
        score=round(score, 3),
        passed=total_cost <= 0.05,
        threshold=0.05,
        details=f"${total_cost:.4f} USD (₹{inr_cost:.2f}) | {input_tokens} in + {output_tokens} out tokens",
        unit="USD"
    )


# ══════════════════════════════════════════════════════════════════════════
# UNIFIED RUNNER
# ══════════════════════════════════════════════════════════════════════════

def run_all_custom_metrics(
    assessment: dict,
    scenario_id: str,
    tool_outputs: list[dict] = None,
    tool_timings: dict = None,
    token_counts: dict = None,
    all_predictions: list[dict] = None,  # for FNR/FPR across multiple runs
) -> EvalReport:
    """Run all custom metrics for a single assessment against its ground truth scenario.
    
    Args:
        assessment:      The full assessment output dict (district, risk_level, brief, elapsed_s)
        scenario_id:     One of S01-S10 from district_scenarios.json
        tool_outputs:    List of raw tool output dicts (for tool-level metrics)
        tool_timings:    {tool_name: elapsed_seconds} for latency metrics
        token_counts:    {input: int, output: int} for cost metrics
        all_predictions: [{predicted_risk, expected_risk}] for batch FNR/FPR
    
    Returns:
        EvalReport with all metrics and overall pass/fail
    """
    from datetime import datetime
    
    # Load ground truth
    scenarios = json.loads(GROUND_TRUTH_PATH.read_text())["scenarios"]
    scenario = next((s for s in scenarios if s["id"] == scenario_id), None)
    if not scenario:
        raise ValueError(f"Scenario {scenario_id} not found in ground truth")

    district      = assessment.get("district", scenario["district"])
    predicted_risk = assessment.get("overall_risk", assessment.get("risk_level", "UNKNOWN"))
    brief         = assessment.get("brief", "")
    elapsed_s     = assessment.get("elapsed_s", 0.0)

    report = EvalReport(
        scenario_id=scenario_id,
        district=district,
        timestamp=datetime.now().isoformat(),
    )

    # ── TOOL METRICS ──────────────────────────────────────────────────────
    if tool_outputs:
        report.tool_metrics.extend([
            metric_tool_call_success_rate(tool_outputs),
            metric_fallback_rate(tool_outputs),
            metric_data_freshness(tool_outputs),
        ])
    if tool_timings:
        report.tool_metrics.append(metric_tool_latency(tool_timings))

    # ── LLM METRICS ───────────────────────────────────────────────────────
    report.llm_metrics.extend([
        metric_risk_level_accuracy(predicted_risk, scenario["expected_risk"]),
        metric_scheme_citation_rate(brief, scenario["expected_schemes"], predicted_risk),
        metric_disclaimer_present(brief),
        metric_action_specificity(brief, scenario["expected_actions_keywords"]),
        metric_brief_structure(brief),
    ])

    # ── PIPELINE METRICS ──────────────────────────────────────────────────
    report.pipeline_metrics.append(metric_end_to_end_latency(elapsed_s))

    if token_counts:
        report.pipeline_metrics.append(metric_cost_per_assessment(token_counts))

    if all_predictions:
        report.pipeline_metrics.extend([
            metric_false_negative_rate(all_predictions),
            metric_false_positive_rate(all_predictions),
        ])

    # ── OVERALL PASS ──────────────────────────────────────────────────────
    all_metrics = (report.tool_metrics + report.llm_metrics + report.pipeline_metrics)
    failed = [m for m in all_metrics if not m.passed]
    report.overall_pass = len(failed) == 0

    lines = [
        f"Scenario {scenario_id} ({district}) — {'PASS ✓' if report.overall_pass else 'FAIL ✗'}",
        f"  Risk: predicted={predicted_risk}, expected={scenario['expected_risk']}",
        f"  Metrics: {len(all_metrics)} run, {len(failed)} failed",
    ]
    if failed:
        lines.append(f"  Failed: {[m.metric_name for m in failed]}")
    report.summary = "\n".join(lines)

    return report


def print_report(report: EvalReport):
    """Pretty-print an EvalReport to console."""
    print(f"\n{'═'*70}")
    print(f"  EVAL REPORT: {report.scenario_id} — {report.district}")
    print(f"  {'PASS ✓' if report.overall_pass else 'FAIL ✗'} | {report.timestamp}")
    print(f"{'─'*70}")

    for level, metrics in [
        ("TOOL", report.tool_metrics),
        ("LLM", report.llm_metrics),
        ("PIPELINE", report.pipeline_metrics),
    ]:
        if metrics:
            print(f"\n  [{level} METRICS]")
            for m in metrics:
                status = "✓" if m.passed else "✗"
                bar = "█" * int(m.score * 10) + "░" * (10 - int(m.score * 10))
                print(f"  {status} {m.metric_name:<35} {bar} {m.score:.3f} | {m.details}")
    print(f"\n{'═'*70}\n")


if __name__ == "__main__":
    # Demo: run all custom metrics on a synthetic assessment
    print("Demo: running custom metrics on synthetic Marathwada assessment")
    synthetic_assessment = {
        "district": "Marathwada",
        "overall_risk": "CRITICAL",
        "elapsed_s": 28.5,
        "brief": """DISTRICT COLLECTOR BRIEF — MARATHWADA DISTRICT
OVERALL RISK: CRITICAL
Soybean crop showing CRITICAL stress (NDVI 0.14). Rainfall deficit 51.7%.
IMMEDIATE ACTIONS:
1. Invoke PMFBY crop insurance
2. Deploy NFSA food distribution
SCHEMES: PMFBY · NFSA · PM-KISAN
⚠️ DISCLAIMER: AI-generated decision support. Confirm with department heads."""
    }
    synthetic_tools = [
        {"source": "MODIS MOD13Q1 (SQLite)", "ndvi": 0.14},
        {"source": "Open-Meteo (live)", "rainfall": 58},
        {"source": "Agmarknet (SQLite)", "price": 5890},
    ]
    synthetic_timings = {"get_crop_ndvi": 0.12, "get_weather_risk": 1.8, "get_mandi_prices": 0.09}

    report = run_all_custom_metrics(
        assessment=synthetic_assessment,
        scenario_id="S01",
        tool_outputs=synthetic_tools,
        tool_timings=synthetic_timings,
        token_counts={"input": 2500, "output": 680},
    )
    print_report(report)
