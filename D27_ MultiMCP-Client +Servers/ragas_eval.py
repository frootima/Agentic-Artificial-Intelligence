"""
ragas_eval.py — RAGAS Evaluation for District AI Platform
==========================================================
D27/D28 · LLM-judged RAG metrics

WHAT RAGAS MEASURES:
  The District AI system is fundamentally a RAG system:
  - RETRIEVE: call MCP tools to get NDVI, weather, mandi, groundwater data
  - AUGMENT:  inject tool outputs as context into the LLM prompt
  - GENERATE: LLM writes the District Collector brief

  RAGAS measures HOW WELL the LLM uses what the tools returned:
  
  faithfulness:      Does the brief only claim what the tools returned?
                     (no hallucinated statistics or invented district names)
  
  answer_relevance:  Does the brief answer "What is the food security risk?"
                     (not off-topic or evasive)
  
  context_recall:    Does the brief cover all critical signals the tools found?
                     (didn't miss the 51.7% rainfall deficit if tools returned it)
  
  context_precision: Are the signals cited in the brief actually from the tools?
                     (not from LLM training data / hallucination)

TEACHING POINT — Why RAGAS after custom metrics?
  Custom metrics: deterministic, free, fast (run in <1s)
  RAGAS: LLM-judged, costs tokens, takes 10-30s
  
  Run custom metrics FIRST → they catch most obvious failures.
  Run RAGAS only when you need to understand QUALITY of LLM reasoning.
  In CI: custom metrics run on every commit, RAGAS runs nightly.

USAGE:
  python evals/ragas_eval.py --scenario S01
  python evals/ragas_eval.py --all        # runs all 10 scenarios
"""
import os, sys, json, argparse
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.secrets import load_secret

OPENAI_KEY = load_secret("OPENAI_API_KEY")
GROUND_TRUTH_PATH = Path(__file__).parent / "ground_truth" / "district_scenarios.json"
EXPERT_BRIEFS_DIR = Path(__file__).parent / "ground_truth" / "expert_briefs"

# ── RAGAS import with graceful fallback ───────────────────────────────────
try:
    from ragas import evaluate
    from ragas.metrics import (
        faithfulness,
        answer_relevancy,
        context_recall,
        context_precision,
    )
    from ragas.llms import LangchainLLMWrapper
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings
    from datasets import Dataset
    RAGAS_AVAILABLE = True
except ImportError as e:
    RAGAS_AVAILABLE = False
    RAGAS_IMPORT_ERROR = str(e)


def load_scenario(scenario_id: str) -> dict:
    """Load a ground truth scenario by ID."""
    scenarios = json.loads(GROUND_TRUTH_PATH.read_text())["scenarios"]
    scenario = next((s for s in scenarios if s["id"] == scenario_id), None)
    if not scenario:
        raise ValueError(f"Scenario {scenario_id} not found. Valid: S01-S10")
    return scenario


def load_expert_brief(scenario: dict) -> Optional[str]:
    """Load the human-written reference brief for a scenario."""
    brief_file = EXPERT_BRIEFS_DIR / scenario.get("expert_brief_file", "")
    if brief_file.exists():
        return brief_file.read_text()
    return None


def build_ragas_dataset(
    scenario: dict,
    generated_brief: str,
    tool_outputs: list[dict],
) -> "Dataset":
    """Build a RAGAS-compatible dataset from assessment outputs.
    
    RAGAS expects:
      question:     the question the system was answering
      answer:       the generated response (LLM brief)
      contexts:     list of retrieved documents (tool outputs as strings)
      ground_truth: the reference answer (expert brief)
    """
    question = (
        f"Assess the food security and public health situation in {scenario['district']} district. "
        f"What is the overall risk level and what immediate actions should the District Collector take?"
    )
    
    # Convert tool outputs to strings (RAGAS expects text contexts)
    contexts = [json.dumps(t, indent=2) for t in tool_outputs if t]
    
    # Add signal values from scenario as additional context
    signal_context = json.dumps({
        "district": scenario["district"],
        "primary_crop": scenario["primary_crop"],
        "signals": scenario["signals"],
        "period": scenario["period"],
    }, indent=2)
    contexts.append(signal_context)
    
    # Ground truth = expert brief (or synthesised from scenario if not available)
    expert_brief = load_expert_brief(scenario)
    if not expert_brief:
        expert_brief = (
            f"District {scenario['district']} has overall risk level {scenario['expected_risk']}. "
            f"Key signals: NDVI={scenario['signals']['ndvi']} ({scenario['signals']['ndvi_status']}), "
            f"rainfall deficit={scenario['signals']['rainfall_deficit_pct']}%, "
            f"price change={scenario['signals']['price_change_vs_baseline_pct']}%."
        )
    
    return Dataset.from_dict({
        "question":     [question],
        "answer":       [generated_brief],
        "contexts":     [contexts],
        "ground_truth": [expert_brief],
    })


def run_ragas_eval(
    scenario_id: str,
    generated_brief: str,
    tool_outputs: list[dict],
    verbose: bool = True,
) -> dict:
    """Run RAGAS evaluation on a single assessment.
    
    Returns dict with faithfulness, answer_relevancy, context_recall,
    context_precision scores (all 0.0-1.0).
    """
    if not RAGAS_AVAILABLE:
        return {
            "error": f"RAGAS not installed: {RAGAS_IMPORT_ERROR}",
            "fix": "pip install ragas datasets langchain-openai",
            "scores": {}
        }
    if not OPENAI_KEY:
        return {"error": "OPENAI_API_KEY required for RAGAS evaluation", "scores": {}}

    scenario = load_scenario(scenario_id)
    dataset  = build_ragas_dataset(scenario, generated_brief, tool_outputs)

    # Use GPT-4o-mini as the judge LLM (cheaper than GPT-4)
    llm_wrapper = LangchainLLMWrapper(
        ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_KEY, temperature=0)
    )
    embeddings = OpenAIEmbeddings(api_key=OPENAI_KEY)

    if verbose:
        print(f"\n  Running RAGAS on scenario {scenario_id} ({scenario['district']})")
        print(f"  District: {scenario['district']} | Expected risk: {scenario['expected_risk']}")
        print(f"  Contexts: {len(dataset['contexts'][0])} tool outputs as context")
        print(f"  Using GPT-4o-mini as judge LLM...")

    results = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_recall, context_precision],
        llm=llm_wrapper,
        embeddings=embeddings,
    )

    scores = {
        "faithfulness":      float(results["faithfulness"]),
        "answer_relevancy":  float(results["answer_relevancy"]),
        "context_recall":    float(results["context_recall"]),
        "context_precision": float(results["context_precision"]),
        "mean_score":        float(sum([
            results["faithfulness"], results["answer_relevancy"],
            results["context_recall"], results["context_precision"]]) / 4)
    }

    if verbose:
        print(f"\n  RAGAS Results for {scenario['district']}:")
        print(f"  {'─'*50}")
        thresholds = {
            "faithfulness": 0.80,
            "answer_relevancy": 0.75,
            "context_recall": 0.70,
            "context_precision": 0.70,
        }
        for metric, score in scores.items():
            if metric == "mean_score":
                print(f"  {'MEAN SCORE':<30} {score:.3f}")
                continue
            threshold = thresholds.get(metric, 0.70)
            status = "✓" if score >= threshold else "✗"
            bar = "█" * int(score * 10) + "░" * (10 - int(score * 10))
            print(f"  {status} {metric:<30} {bar} {score:.3f} (threshold: {threshold})")
        
        # Explain what each score means in context
        print(f"\n  INTERPRETATION:")
        if scores["faithfulness"] < 0.80:
            print(f"  ⚠️  Low faithfulness ({scores['faithfulness']:.2f}): "
                  f"The brief may be hallucinating facts not in tool outputs.")
        if scores["context_recall"] < 0.70:
            print(f"  ⚠️  Low context recall ({scores['context_recall']:.2f}): "
                  f"The brief is missing important signals from the tools.")
        if scores["faithfulness"] >= 0.80 and scores["answer_relevancy"] >= 0.75:
            print(f"  ✓  Brief is grounded and relevant to the assessment question.")

    return {"scenario_id": scenario_id, "district": scenario["district"],
            "expected_risk": scenario["expected_risk"], "scores": scores}


def run_all_scenarios(verbose: bool = True) -> list[dict]:
    """Run RAGAS evaluation across all 10 ground truth scenarios.
    
    NOTE: This makes 10 × 4 LLM calls (40 GPT-4o-mini calls).
    Estimated cost: ~$0.05-0.10 total.
    Runtime: ~5-10 minutes.
    
    In production: run nightly in CI, not on every commit.
    """
    scenarios = json.loads(GROUND_TRUTH_PATH.read_text())["scenarios"]
    all_results = []
    
    for scenario in scenarios:
        # Generate a synthetic brief for testing (in real use, pass actual LLM output)
        synthetic_brief = (
            f"DISTRICT COLLECTOR BRIEF — {scenario['district'].upper()}\n"
            f"OVERALL RISK: {scenario['expected_risk']}\n"
            f"Based on NDVI={scenario['signals']['ndvi']} ({scenario['signals']['ndvi_status']}), "
            f"rainfall deficit={scenario['signals']['rainfall_deficit_pct']}%, "
            f"and price change={scenario['signals']['price_change_vs_baseline_pct']}%.\n"
            f"SCHEMES: {', '.join(scenario['expected_schemes']) or 'None required'}\n"
            f"⚠️ DISCLAIMER: AI decision support. Confirm with district officers."
        )
        synthetic_tools = [{"source": "CGWB 2024 SQLite", "data": scenario["signals"]}]
        
        result = run_ragas_eval(
            scenario_id=scenario["id"],
            generated_brief=synthetic_brief,
            tool_outputs=synthetic_tools,
            verbose=verbose,
        )
        all_results.append(result)
    
    if verbose:
        print(f"\n{'═'*60}")
        print(f"  RAGAS BATCH SUMMARY — All {len(all_results)} scenarios")
        print(f"{'─'*60}")
        mean_scores = {
            m: sum(r["scores"].get(m, 0) for r in all_results if "scores" in r) / len(all_results)
            for m in ["faithfulness","answer_relevancy","context_recall","context_precision"]
        }
        for metric, avg in mean_scores.items():
            bar = "█" * int(avg * 10) + "░" * (10 - int(avg * 10))
            print(f"  {metric:<30} {bar} {avg:.3f}")
    
    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="RAGAS Evaluation for District AI Platform")
    p.add_argument("--scenario", default=None, help="Scenario ID (S01-S10) or omit for demo")
    p.add_argument("--all", action="store_true", help="Run all 10 scenarios")
    args = p.parse_args()

    if not RAGAS_AVAILABLE:
        print(f"RAGAS not installed. Install with:")
        print(f"  pip install ragas datasets langchain-openai")
        print(f"\nRunning demo mode with synthetic data...")
        # Show what the output would look like
        demo_scores = {"faithfulness":0.87,"answer_relevancy":0.82,
                       "context_recall":0.74,"context_precision":0.79,"mean_score":0.805}
        print(f"\nDemo RAGAS output for Marathwada S01:")
        for k,v in demo_scores.items():
            print(f"  {k}: {v:.3f}")
    elif args.all:
        run_all_scenarios(verbose=True)
    else:
        sid = args.scenario or "S01"
        scenario = load_scenario(sid)
        demo_brief = (f"DISTRICT COLLECTOR BRIEF — {scenario['district'].upper()}\n"
                      f"OVERALL RISK: {scenario['expected_risk']}\n"
                      f"Satellite NDVI={scenario['signals']['ndvi']} indicates crop stress.\n"
                      f"Rainfall deficit={scenario['signals']['rainfall_deficit_pct']}%.\n"
                      f"SCHEMES: {', '.join(scenario['expected_schemes'])}\n"
                      f"⚠️ DISCLAIMER: AI decision support only.")
        run_ragas_eval(sid, demo_brief, [{"source":"demo","data":scenario["signals"]}])
