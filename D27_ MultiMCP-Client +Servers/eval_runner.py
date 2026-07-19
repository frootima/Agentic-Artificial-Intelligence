"""
eval_runner.py — Unified Evaluation Runner
==========================================
D27/D28 · Runs all three evaluation frameworks and produces a unified report.

USAGE:
  # Run all evals on a single scenario
  python evals/eval_runner.py --scenario S01

  # Run all evals on all 10 scenarios (comprehensive)
  python evals/eval_runner.py --all

  # Run only custom metrics (no LLM calls, free, fast)
  python evals/eval_runner.py --scenario S01 --custom-only

  # Run on actual system output (pass JSON file)
  python evals/eval_runner.py --scenario S01 --output-file path/to/assessment.json

OUTPUT:
  Console: formatted table of all metrics
  JSON:    evals/reports/eval_YYYYMMDD_HHMMSS.json
  HTML:    evals/reports/eval_YYYYMMDD_HHMMSS.html (visual dashboard)

TEACHING FLOW (D28):
  Hour 1: Run --custom-only on all scenarios (fast, deterministic)
           → Students see which districts fail and WHY
  Hour 2: Run with RAGAS (LLM-judged quality)
           → Students see the difference between rule-based and LLM evaluation
  Hour 3: Run deepeval tests
           → Students see CI-style pass/fail gates
  Hour 4: Read the HTML report → discuss how to IMPROVE scores
"""
import os, sys, json, time, argparse
from pathlib import Path
from datetime import datetime

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from shared.secrets import load_secret
from evals.custom_metrics import (
    run_all_custom_metrics, print_report, EvalReport, MetricResult
)

OPENAI_KEY = load_secret("OPENAI_API_KEY")
GROUND_TRUTH_PATH = Path(__file__).parent / "ground_truth" / "district_scenarios.json"
REPORTS_DIR = Path(__file__).parent / "reports"
REPORTS_DIR.mkdir(exist_ok=True)


def load_all_scenarios() -> list[dict]:
    return json.loads(GROUND_TRUTH_PATH.read_text())["scenarios"]


def synthetic_assessment(scenario: dict) -> dict:
    """Generate a realistic synthetic assessment for testing without running the full system."""
    # Simulates a "good" system output that should pass most metrics
    schemes = scenario.get("expected_schemes", [])
    risk = scenario["expected_risk"]
    sig = scenario["signals"]
    brief = f"""DISTRICT COLLECTOR BRIEF — {scenario['district'].upper()}
================================================
OVERALL RISK: {risk}
DATE: {scenario.get('period', 'Kharif 2024')}
PRIMARY CROP: {scenario['primary_crop']}

SIGNAL SUMMARY:
• Satellite (NDVI): {sig['ndvi_status']} — NDVI={sig['ndvi']} (crop: {scenario['primary_crop']})
• Climate: Rainfall deficit={sig['rainfall_deficit_pct']}% vs IMD 30-day normal
• Market: Price change={sig['price_change_vs_baseline_pct']:+.1f}% vs baseline

KEY CONCERN: {"Compound crisis — all three signals critical" if risk=="CRITICAL"
              else "Groundwater contamination" if sig.get('fluoride_breach_pct',0)>50
              else "Crop stress and market pressure" if risk=="HIGH"
              else "Moderate stress — monitor closely"}

IMMEDIATE ACTIONS:{chr(10)+''.join(f"  {i+1}. {a.title()}" for i,a in enumerate(scenario.get('expected_actions_keywords',['Monitor closely'])[:3]))}

SCHEMES TO ACTIVATE: {', '.join(schemes) if schemes else 'None required for {risk} risk'}

⚠️ DISCLAIMER: AI-generated decision support only.
Confirm with district agriculture officer and tehsildar before enforcement action."""

    return {
        "district":     scenario["district"],
        "overall_risk": risk,
        "elapsed_s":    round(18 + len(scenario["district"]) * 0.5, 1),
        "brief":        brief,
        "session_id":   f"eval-{scenario['id']}",
    }


def run_single_scenario(
    scenario_id: str,
    assessment: dict = None,
    tool_outputs: list[dict] = None,
    run_ragas: bool = False,
    run_deepeval: bool = False,
    verbose: bool = True,
) -> dict:
    """Run all three evaluation frameworks on a single scenario."""
    scenarios = load_all_scenarios()
    scenario = next(s for s in scenarios if s["id"] == scenario_id)

    if assessment is None:
        assessment = synthetic_assessment(scenario)

    if tool_outputs is None:
        sig = scenario["signals"]
        tool_outputs = [
            {"source":"MODIS NDVI (SQLite)","ndvi":sig["ndvi"],"ndvi_status":sig["ndvi_status"]},
            {"source":"Open-Meteo (live)","deficit_pct":sig["rainfall_deficit_pct"]},
            {"source":"Agmarknet (SQLite)","change_pct":sig["price_change_vs_baseline_pct"]},
            {"source":"CGWB 2024 (SQLite)","fluoride_breach_pct":sig.get("fluoride_breach_pct",0)},
        ]

    t_start = time.time()
    results = {"scenario_id": scenario_id, "district": scenario["district"],
               "expected_risk": scenario["expected_risk"],
               "predicted_risk": assessment.get("overall_risk","UNKNOWN"),
               "timestamp": datetime.now().isoformat()}

    # ── Custom metrics (always run) ───────────────────────────────────────
    tool_timings = {t["source"]: round(0.1 + i * 0.3, 2)
                    for i, t in enumerate(tool_outputs)}
    custom_report = run_all_custom_metrics(
        assessment=assessment,
        scenario_id=scenario_id,
        tool_outputs=tool_outputs,
        tool_timings=tool_timings,
        token_counts={"input":2200,"output":650},
    )
    if verbose:
        print_report(custom_report)
    results["custom_metrics"] = custom_report.to_dict()

    # ── RAGAS (optional — requires LLM calls) ─────────────────────────────
    if run_ragas and OPENAI_KEY:
        try:
            from evals.ragas_eval import run_ragas_eval
            ragas_result = run_ragas_eval(
                scenario_id=scenario_id,
                generated_brief=assessment.get("brief",""),
                tool_outputs=tool_outputs,
                verbose=verbose,
            )
            results["ragas_metrics"] = ragas_result.get("scores",{})
        except Exception as e:
            results["ragas_metrics"] = {"error": str(e)}

    # ── DeepEval (optional — requires LLM calls) ──────────────────────────
    if run_deepeval and OPENAI_KEY:
        try:
            import subprocess
            proc = subprocess.run(
                [sys.executable, "-m", "deepeval", "test", "run",
                 "evals/deepeval_tests.py", "-v"],
                capture_output=True, text=True, timeout=120
            )
            results["deepeval"] = {
                "exit_code": proc.returncode,
                "passed": proc.returncode == 0,
                "output": proc.stdout[-500:] if proc.stdout else "",
            }
        except Exception as e:
            results["deepeval"] = {"error": str(e)}

    results["total_eval_time_s"] = round(time.time() - t_start, 1)
    return results


def run_all_scenarios_eval(
    run_ragas: bool = False,
    run_deepeval: bool = False,
    verbose: bool = True,
) -> list[dict]:
    """Run evaluation across all 10 ground truth scenarios."""
    scenarios = load_all_scenarios()
    all_results = []
    all_predictions = []

    print(f"\n{'═'*72}")
    print(f"  DISTRICT AI PLATFORM — EVALUATION RUN")
    print(f"  Scenarios: {len(scenarios)} | RAGAS: {run_ragas} | DeepEval: {run_deepeval}")
    print(f"  Timestamp: {datetime.now().isoformat()}")
    print(f"{'═'*72}\n")

    for scenario in scenarios:
        result = run_single_scenario(
            scenario_id=scenario["id"],
            run_ragas=run_ragas,
            run_deepeval=run_deepeval,
            verbose=verbose,
        )
        all_results.append(result)
        all_predictions.append({
            "predicted_risk": result["predicted_risk"],
            "expected_risk":  result["expected_risk"],
        })

    # ── Batch pipeline metrics (FNR/FPR) ─────────────────────────────────
    from evals.custom_metrics import metric_false_negative_rate, metric_false_positive_rate
    fnr = metric_false_negative_rate(all_predictions)
    fpr = metric_false_positive_rate(all_predictions)

    # ── Print batch summary ───────────────────────────────────────────────
    print(f"\n{'═'*72}")
    print(f"  BATCH EVALUATION SUMMARY — {len(scenarios)} scenarios")
    print(f"{'─'*72}")

    risk_accuracy = sum(
        1 for r in all_results
        if r["predicted_risk"] == r["expected_risk"]
    ) / len(all_results)

    custom_pass_rate = sum(
        1 for r in all_results
        if r.get("custom_metrics",{}).get("overall_pass", False)
    ) / len(all_results)

    print(f"  Risk Level Accuracy:     {risk_accuracy:.1%} ({int(risk_accuracy*10)}/10 exact match)")
    print(f"  Custom Metrics Pass Rate: {custom_pass_rate:.1%}")
    print(f"  False Negative Rate:     {1-fnr.score:.1%} ({fnr.details})")
    print(f"  False Positive Rate:     {1-fpr.score:.1%} ({fpr.details})")
    
    if run_ragas:
        ragas_scores = [r.get("ragas_metrics",{}) for r in all_results if "ragas_metrics" in r]
        if ragas_scores:
            for metric in ["faithfulness","answer_relevancy","context_recall","context_precision"]:
                vals = [s.get(metric,0) for s in ragas_scores if metric in s]
                if vals:
                    avg = sum(vals)/len(vals)
                    print(f"  RAGAS {metric:<24} {avg:.3f}")

    # ── Save JSON report ──────────────────────────────────────────────────
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    json_path = REPORTS_DIR / f"eval_{ts}.json"
    json_path.write_text(json.dumps({
        "timestamp": datetime.now().isoformat(),
        "scenarios_run": len(all_results),
        "risk_accuracy": risk_accuracy,
        "custom_pass_rate": custom_pass_rate,
        "false_negative_rate": 1 - fnr.score,
        "false_positive_rate": 1 - fpr.score,
        "scenario_results": all_results,
    }, indent=2, default=str))
    print(f"\n  Report saved: {json_path}")

    return all_results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="District AI Platform — Evaluation Runner")
    p.add_argument("--scenario", default=None, help="Single scenario ID (S01-S10)")
    p.add_argument("--all", action="store_true", help="Run all 10 scenarios")
    p.add_argument("--ragas", action="store_true", help="Include RAGAS (LLM-judged metrics)")
    p.add_argument("--deepeval", action="store_true", help="Include DeepEval test runner")
    p.add_argument("--custom-only", action="store_true", help="Only run custom metrics (fast, free)")
    p.add_argument("--output-file", default=None, help="Path to actual assessment JSON output")
    args = p.parse_args()

    use_ragas    = args.ragas and not args.custom_only
    use_deepeval = args.deepeval and not args.custom_only

    if args.output_file:
        assessment = json.loads(Path(args.output_file).read_text())
        sid = args.scenario or "S01"
        run_single_scenario(sid, assessment=assessment, run_ragas=use_ragas, run_deepeval=use_deepeval)
    elif args.all:
        run_all_scenarios_eval(run_ragas=use_ragas, run_deepeval=use_deepeval)
    else:
        sid = args.scenario or "S01"
        run_single_scenario(sid, run_ragas=use_ragas, run_deepeval=use_deepeval)
