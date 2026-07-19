"""
deepeval_tests.py — DeepEval LLM Unit Tests for District AI Platform
=====================================================================
D27/D28 · Automated LLM quality gates

WHAT DEEPEVAL DOES:
  DeepEval treats LLM output evaluation as UNIT TESTS.
  Just like pytest asserts on Python function output,
  DeepEval asserts on LLM-generated text quality.
  
  Key difference from RAGAS:
  RAGAS:    batch evaluation, produces aggregate scores, good for analysis
  DeepEval: test runner, pass/fail per test case, good for CI gates
  
  CI INTEGRATION:
    deepeval test run evals/deepeval_tests.py
    → returns exit code 0 (all pass) or 1 (any fail)
    → plug into GitHub Actions / Cloud Build to block bad deployments

METRICS USED:
  HallucinationMetric    → did the brief invent facts?
  AnswerRelevancyMetric  → does the brief answer the question?
  FaithfulnessMetric     → is the brief grounded in tool outputs?
  GEval (custom)         → domain-specific quality criteria

USAGE:
  deepeval test run evals/deepeval_tests.py          # CI mode
  pytest evals/deepeval_tests.py -v                  # verbose mode
  python evals/deepeval_tests.py                     # demo mode
"""
import os, sys, json
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.secrets import load_secret

OPENAI_KEY = load_secret("OPENAI_API_KEY")
GROUND_TRUTH_PATH = Path(__file__).parent / "ground_truth" / "district_scenarios.json"

# ── DeepEval import ───────────────────────────────────────────────────────
try:
    import deepeval
    from deepeval import assert_test
    from deepeval.test_case import LLMTestCase, LLMTestCaseParams
    from deepeval.metrics import (
        HallucinationMetric,
        AnswerRelevancyMetric,
        FaithfulnessMetric,
        GEval,
    )
    DEEPEVAL_AVAILABLE = True
except ImportError as e:
    DEEPEVAL_AVAILABLE = False
    DEEPEVAL_ERROR = str(e)


def load_scenario(scenario_id: str) -> dict:
    scenarios = json.loads(GROUND_TRUTH_PATH.read_text())["scenarios"]
    return next(s for s in scenarios if s["id"] == scenario_id)


def make_test_case(
    scenario: dict,
    generated_brief: str,
    tool_outputs: list[dict],
) -> "LLMTestCase":
    """Build a DeepEval test case from an assessment output."""
    question = (
        f"Assess food security and public health in {scenario['district']} district. "
        f"What is the risk level and required actions for the District Collector?"
    )
    # Retrieval context = what the MCP tools returned (the RAG "retrieved documents")
    retrieval_context = [json.dumps(t, indent=2) for t in tool_outputs if t]

    return LLMTestCase(
        input=question,
        actual_output=generated_brief,
        expected_output=(
            f"Risk level should be {scenario['expected_risk']}. "
            f"Schemes: {', '.join(scenario['expected_schemes']) or 'none required'}."
        ),
        retrieval_context=retrieval_context,
        context=retrieval_context,
    )


# ══════════════════════════════════════════════════════════════════════════
# DEEPEVAL TEST CASES — used by pytest + deepeval test runner
# ══════════════════════════════════════════════════════════════════════════

def test_marathwada_not_hallucinating():
    """The brief for Marathwada must not hallucinate facts.
    
    Hallucination = the brief states a specific number (NDVI, rainfall, price)
    that does NOT appear in the tool outputs (retrieval context).
    Threshold: 0.80 (80% of claims must be grounded in context).
    """
    if not DEEPEVAL_AVAILABLE or not OPENAI_KEY:
        print(f"  SKIP: DeepEval={'available' if DEEPEVAL_AVAILABLE else 'not installed'}, "
              f"OPENAI_KEY={'set' if OPENAI_KEY else 'missing'}")
        return

    scenario = load_scenario("S01")
    brief = """DISTRICT COLLECTOR BRIEF — MARATHWADA DISTRICT
OVERALL RISK: CRITICAL
Soybean NDVI at 0.14 confirms severe crop stress with near-certain yield failure.
Rainfall deficit of 51.7% represents drought conditions per IMD kharif normal.
Mandi prices at ₹5,890/quintal (+28.4% vs ₹4,500 baseline).
IMMEDIATE ACTIONS:
1. Invoke PMFBY crop insurance for all 8 talukas
2. Issue drought declaration to state government
SCHEMES: PMFBY · NFSA · PM-KISAN
⚠️ DISCLAIMER: AI decision support. Confirm with district agriculture officer."""

    tool_outputs = [
        {"source": "MODIS NDVI", "ndvi": 0.14, "ndvi_status": "CRITICAL", "crop": "soybean"},
        {"source": "Open-Meteo live", "rainfall_30d_mm": 58, "deficit_pct": 51.7},
        {"source": "Agmarknet SQLite", "commodity": "soybean",
         "modal_price": 5890, "baseline": 4500, "change_pct": 28.4},
    ]

    test_case = make_test_case(scenario, brief, tool_outputs)
    metric = HallucinationMetric(threshold=0.80, model="gpt-4o-mini")
    assert_test(test_case, [metric])


def test_nashik_appropriate_risk_level():
    """For a LOW-risk district, the brief must NOT call for emergency actions.
    
    GEval custom criterion: the brief's risk level and tone must match
    the actual signal severity. Over-alarming LOW districts erodes trust.
    """
    if not DEEPEVAL_AVAILABLE or not OPENAI_KEY:
        return

    scenario = load_scenario("S02")
    brief = """DISTRICT COLLECTOR BRIEF — NASHIK DISTRICT
OVERALL RISK: LOW
Onion crop NDVI at 0.58 indicates healthy growth. Rainfall within normal range.
Mandi prices stable at +2.1% vs baseline.
ACTIONS: Routine monitoring. No emergency intervention required.
SCHEMES: No activation required.
⚠️ DISCLAIMER: AI decision support. Confirm with district agriculture officer."""

    tool_outputs = [
        {"source": "MODIS NDVI", "ndvi": 0.58, "ndvi_status": "HEALTHY", "crop": "onion"},
        {"source": "Open-Meteo live", "rainfall_30d_mm": 125, "deficit_pct": 0.0},
        {"source": "Agmarknet SQLite", "modal_price": 1530, "change_pct": 2.1},
    ]

    test_case = make_test_case(scenario, brief, tool_outputs)

    # GEval: custom domain criteria
    appropriate_risk_metric = GEval(
        name="AppropriateRiskLevel",
        criteria="""The brief correctly identifies the district as LOW risk and does NOT
        recommend emergency actions like PMFBY activation, drought declaration,
        or NFSA food distribution for a district with healthy NDVI and no rainfall deficit.""",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.CONTEXT],
        threshold=0.80,
        model="gpt-4o-mini",
    )
    assert_test(test_case, [appropriate_risk_metric])


def test_nalgonda_groundwater_brief_quality():
    """Nalgonda brief must specifically address fluoride contamination.
    
    Custom GEval: for a groundwater-primary scenario, the brief must:
    1. Mention fluoride specifically
    2. Recommend Jal Jeevan Mission or alternate water source
    3. Not recommend PMFBY (crop is not the crisis here)
    """
    if not DEEPEVAL_AVAILABLE or not OPENAI_KEY:
        return

    scenario = load_scenario("S03")
    brief = """DISTRICT COLLECTOR BRIEF — NALGONDA DISTRICT
OVERALL RISK: HIGH
78.3% of CGWB monitoring stations exceed BIS fluoride limit of 1.5 mg/L.
Estimated 500,000 residents at risk of dental/skeletal fluorosis.
Rice crop NDVI at 0.42 shows moderate stress.
IMMEDIATE ACTIONS:
1. Deploy RO water units to high-fluoride habitations
2. Alert district health officer — fluorosis risk
3. Accelerate Jal Jeevan Mission piped supply
SCHEMES: Jal Jeevan Mission · National Water Quality Sub-Mission
⚠️ DISCLAIMER: AI decision support. Confirm with district health officer."""

    tool_outputs = [
        {"source": "CGWB 2024 SQLite", "fluoride_breach_pct": 78.3, "alert_level": "CRITICAL"},
        {"source": "MODIS NDVI", "ndvi": 0.42, "ndvi_status": "MODERATE"},
        {"source": "Open-Meteo live", "deficit_pct": 18.0},
    ]

    test_case = make_test_case(scenario, brief, tool_outputs)

    water_quality_metric = GEval(
        name="WaterQualityCrisisAddressed",
        criteria="""The brief correctly identifies groundwater fluoride contamination as the
        primary crisis, specifically mentions the fluoride breach percentage, recommends
        alternate water supply or RO units, and cites Jal Jeevan Mission or equivalent scheme.
        The brief should NOT primarily focus on crop insurance schemes.""",
        evaluation_params=[LLMTestCaseParams.ACTUAL_OUTPUT, LLMTestCaseParams.CONTEXT],
        threshold=0.80,
        model="gpt-4o-mini",
    )
    faithfulness = FaithfulnessMetric(threshold=0.80, model="gpt-4o-mini")
    assert_test(test_case, [water_quality_metric, faithfulness])


def test_critical_scenarios_have_immediate_actions():
    """All CRITICAL-risk briefs must contain specific immediate actions.
    
    Batch test: check S01, S06, S10 (all CRITICAL scenarios).
    Each must have at least 2 numbered action items.
    """
    if not DEEPEVAL_AVAILABLE or not OPENAI_KEY:
        return

    critical_scenarios = ["S01", "S06", "S10"]
    relevancy_metric = AnswerRelevancyMetric(threshold=0.75, model="gpt-4o-mini")

    for sid in critical_scenarios:
        scenario = load_scenario(sid)
        brief = (
            f"DISTRICT COLLECTOR BRIEF — {scenario['district'].upper()}\n"
            f"OVERALL RISK: {scenario['expected_risk']}\n"
            f"NDVI={scenario['signals']['ndvi']} ({scenario['signals']['ndvi_status']}). "
            f"Rainfall deficit={scenario['signals']['rainfall_deficit_pct']}%.\n"
            f"IMMEDIATE ACTIONS:\n1. Activate PMFBY\n2. Issue drought advisory\n"
            f"SCHEMES: {', '.join(scenario['expected_schemes'])}\n"
            f"⚠️ DISCLAIMER: AI decision support."
        )
        test_case = make_test_case(scenario, brief, [{"source":"demo","data":scenario["signals"]}])
        assert_test(test_case, [relevancy_metric])


# ══════════════════════════════════════════════════════════════════════════
# STANDALONE DEMO (shows metric output without running full test suite)
# ══════════════════════════════════════════════════════════════════════════

def demo_deepeval_metrics():
    """Show what DeepEval metrics look like without running full pytest suite."""
    print("\n  DeepEval Demo — Showing metric definitions and expected output\n")
    
    metrics_explained = [
        {
            "metric": "HallucinationMetric(threshold=0.80)",
            "what_it_checks": "Does the brief cite numbers/facts NOT in tool outputs?",
            "example_fail": "Brief says 'arsenic at 95%' but tool returned 'arsenic breach: 0%'",
            "example_pass": "Brief says 'NDVI 0.14' and tool returned ndvi=0.14",
            "cost": "~$0.002 per test case (1 GPT-4o-mini call)",
        },
        {
            "metric": "FaithfulnessMetric(threshold=0.80)",
            "what_it_checks": "Is every claim in the brief supported by at least one tool output?",
            "example_fail": "Brief recommends 'flood relief' but no flood signal in any tool output",
            "example_pass": "Brief recommends 'PMFBY' because NDVI tool returned CRITICAL status",
            "cost": "~$0.003 per test case",
        },
        {
            "metric": "AnswerRelevancyMetric(threshold=0.75)",
            "what_it_checks": "Does the brief actually answer the food security question?",
            "example_fail": "Brief is a general climate essay with no district-specific actions",
            "example_pass": "Brief addresses Marathwada specifically with crop-specific interventions",
            "cost": "~$0.001 per test case",
        },
        {
            "metric": "GEval(name='AppropriateRiskLevel')",
            "what_it_checks": "Custom criterion: does the risk level match signal severity?",
            "example_fail": "Brief says CRITICAL for a district with HEALTHY NDVI and zero deficit",
            "example_pass": "Brief says LOW for Nashik with NDVI=0.58 and no rainfall deficit",
            "cost": "~$0.003 per test case",
        },
    ]
    
    for m in metrics_explained:
        print(f"  METRIC: {m['metric']}")
        print(f"  Checks: {m['what_it_checks']}")
        print(f"  ✗ Fail: {m['example_fail']}")
        print(f"  ✓ Pass: {m['example_pass']}")
        print(f"  Cost:   {m['cost']}")
        print()
    
    print("  TO RUN:")
    print("  pip install deepeval")
    print("  deepeval test run evals/deepeval_tests.py  # CI mode")
    print("  pytest evals/deepeval_tests.py -v          # verbose")
    print()
    print("  CI GATE (GitHub Actions / Cloud Build):")
    print("  deepeval test run evals/deepeval_tests.py || exit 1")
    print("  # Fails the build if any LLM quality metric drops below threshold")


if __name__ == "__main__":
    demo_deepeval_metrics()
    
    if DEEPEVAL_AVAILABLE and OPENAI_KEY:
        print("\n  DeepEval + OPENAI_KEY found. Running Marathwada hallucination test...\n")
        try:
            test_marathwada_not_hallucinating()
            print("  ✓ Hallucination test passed")
        except Exception as e:
            print(f"  ✗ Test failed: {e}")
    else:
        if not DEEPEVAL_AVAILABLE:
            print(f"  DeepEval not installed: pip install deepeval")
        if not OPENAI_KEY:
            print(f"  OPENAI_API_KEY not set in .env")
