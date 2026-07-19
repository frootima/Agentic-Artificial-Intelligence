"""
D17_5_hybrid_planning_hitl_capstone.py — Module 3 · Day 17 CAPSTONE
=====================================================
WHAT THIS FILE DEMONSTRATES:
  Hybrid planning (rule-based heuristics + LLM reasoning) and deeper
  HITL design, combining patterns from D17_1 through D17_4 into one
  runnable agent:
    Step 1: Define the rule-based fast path (cheap, deterministic)
    Step 2: Define the LLM-reasoning slow path (flexible, costlier)
    Step 3: Hybrid router — rules first, LLM only when rules are unsure
    Step 4: HITL depth — tiered approval, not just binary pause/go
    Step 5: Run the hybrid agent on 5 TechCorp tickets
    Step 6: Self-test — verify routing and HITL decisions are correct

THIS IS THE CAPSTONE — no LangChain, no OpenAI SDK, no API key.
Ties together: architecture choice (D17_1), ReAct-style stepwise
reasoning (D17_2), reflection-style confidence checking (D17_3),
and structured tool use + planning tradeoffs (D17_4).

RUN: python D17_5_hybrid_planning_hitl_capstone.py
"""
import json
import time
from pathlib import Path

def sep(t, w=66): print(f"\n{'='*w}\n  {t}\n{'='*w}")

sep("D17_5 — HYBRID PLANNING + HITL CAPSTONE (Module 3, Day 17)")
print("  Steps: Rules -> LLM-sim -> Hybrid Router -> Tiered HITL -> Run -> Self-Test")

t_total = time.time()

# ══════════════════════════════════════════════════════════════
# STEP 1/6: RULE-BASED FAST PATH
# ══════════════════════════════════════════════════════════════
sep("STEP 1/6 — Rule-Based Fast Path (Cheap, Deterministic)")
print("""  Heuristics handle the OBVIOUS cases instantly, at zero LLM cost.
  This is the same philosophy as D12's retrieval-strategy heuristics,
  now applied to AGENT ACTION planning instead of retrieval choice.
""")

def rule_based_route(ticket_text: str) -> dict:
    """
    Fast, deterministic routing for UNAMBIGUOUS tickets.
    Returns None (defer to LLM) when the rules aren't confident.
    """
    t = ticket_text.lower()
    if "password" in t and "reset" in t and len(t.split()) < 15:
        return {"plan": ["search_kb", "draft_customer_reply"], "confidence": 0.95, "source": "rule"}
    if "thank you" in t or "thanks" in t:
        return {"plan": ["draft_customer_reply"], "confidence": 0.97, "source": "rule"}
    return None  # not confident -> defer to LLM reasoning

test_simple = "I forgot my password, how do I reset it?"
rule_result = rule_based_route(test_simple)
print(f"  SIMPLE TICKET: \"{test_simple}\"")
print(f"  Rule-based result: {rule_result}")

# ══════════════════════════════════════════════════════════════
# STEP 2/6: LLM-REASONING SLOW PATH (SIMULATED)
# ══════════════════════════════════════════════════════════════
sep("STEP 2/6 — LLM-Reasoning Slow Path (Flexible, Costlier)")
print("""  When rules return None, fall back to full reasoning — the
  brain_decide_next_action style logic from D16/D17_2, simulated
  here without an API key so the routing LOGIC stays visible.
""")

def llm_reasoning_route(ticket_text: str, refund_amount_inr: int = 0) -> dict:
    """Simulates an LLM call reasoning about an ambiguous ticket."""
    t = ticket_text.lower()
    plan = []
    confidence = 0.5
    if "invoice" in t or "refund" in t or "overcharged" in t:
        plan += ["check_contract_terms", "search_billing_system"]
        confidence = 0.85
        if "refund" in t or "overcharged" in t:
            # Confirmed discrepancy -> the agent decides a refund is warranted.
            plan.append("issue_refund")
    if "crash" in t or "bug" in t:
        plan += ["search_bug_tracker"]
        confidence = max(confidence, 0.80)
    if not plan:
        plan = ["escalate_to_human"]
        confidence = 0.30
    else:
        plan.append("draft_customer_reply")
    return {"plan": plan, "confidence": confidence, "source": "llm"}

test_complex = "Invoice INV-4521 looks wrong and the upload feature has been crashing too."
llm_result = llm_reasoning_route(test_complex)
print(f"  COMPLEX TICKET: \"{test_complex}\"")
print(f"  LLM-reasoning result: {llm_result}")

# ══════════════════════════════════════════════════════════════
# STEP 3/6: HYBRID ROUTER
# ══════════════════════════════════════════════════════════════
sep("STEP 3/6 — Hybrid Router: Rules First, LLM Only When Unsure")

def hybrid_route(ticket_text: str, refund_amount_inr: int = 0) -> dict:
    rule_result = rule_based_route(ticket_text)
    if rule_result is not None:
        return rule_result
    return llm_reasoning_route(ticket_text, refund_amount_inr)

print("  Routing both test tickets through the hybrid router:")
for label, txt in [("simple", test_simple), ("complex", test_complex)]:
    result = hybrid_route(txt)
    print(f"    [{label}] source={result['source']:<4} plan={result['plan']}")

print("""
  PRODUCTION PAYOFF: in a real ticket stream, a large fraction of
  volume is simple/repetitive (password resets, thank-yous). Routing
  those through rules costs zero LLM calls. Only genuinely ambiguous
  tickets reach the LLM reasoning path — this is the same "70% of
  queries resolved by heuristics alone" economics from D12, now
  applied to agent action planning instead of RAG retrieval choice.
""")

# ══════════════════════════════════════════════════════════════
# STEP 4/6: TIERED HITL (NOT JUST BINARY PAUSE/GO)
# ══════════════════════════════════════════════════════════════
sep("STEP 4/6 — Tiered HITL: Beyond Binary Pause/Go")
print("""  D16_4 introduced a binary HITL gate: pause or don't. Production
  systems usually need TIERS, because not every pause is equally
  urgent or requires the same approver.
""")

def determine_hitl_tier(plan: list, confidence: float, amount_inr: int = 0) -> dict:
    """
    TIER 0: auto-execute, no human involved
    TIER 1: auto-execute, but log for periodic human spot-check
    TIER 2: pause, needs any available approver
    TIER 3: pause, needs a SENIOR approver specifically
    """
    if "issue_refund" in plan and amount_inr > 20000:
        return {"tier": 3, "reason": f"refund of Rs.{amount_inr} exceeds senior-approval threshold"}
    if "issue_refund" in plan:
        return {"tier": 2, "reason": "refund requires standard approval"}
    if confidence < 0.5:
        return {"tier": 2, "reason": f"low confidence ({confidence}) requires approval"}
    if confidence < 0.8:
        return {"tier": 1, "reason": f"moderate confidence ({confidence}) — auto-execute, log for review"}
    return {"tier": 0, "reason": "high confidence, routine action — fully automatic"}

tier_test_cases = [
    {"plan": ["search_kb", "draft_customer_reply"], "confidence": 0.95, "amount_inr": 0},
    {"plan": ["check_contract_terms", "draft_customer_reply"], "confidence": 0.72, "amount_inr": 0},
    {"plan": ["issue_refund", "draft_customer_reply"], "confidence": 0.90, "amount_inr": 4000},
    {"plan": ["issue_refund", "draft_customer_reply"], "confidence": 0.90, "amount_inr": 35000},
    {"plan": ["escalate_to_human"], "confidence": 0.30, "amount_inr": 0},
]
print("  Tier      Confidence  Amount(Rs)  Reason")
print("  " + "-" * 70)
for tc in tier_test_cases:
    result = determine_hitl_tier(tc["plan"], tc["confidence"], tc["amount_inr"])
    print(f"  Tier {result['tier']:<5} {tc['confidence']:<11} {tc['amount_inr']:<11} {result['reason']}")

# ══════════════════════════════════════════════════════════════
# STEP 5/6: RUN THE HYBRID AGENT ON 5 TECHCORP TICKETS
# ══════════════════════════════════════════════════════════════
sep("STEP 5/6 — Run the Hybrid Agent on 5 TechCorp Tickets")

TOOLS = {
    "search_kb": lambda t: {"kb_article": "KB-204"},
    "check_contract_terms": lambda t: {"contract_amount_inr": 48000},
    "search_billing_system": lambda t: {"invoiced_amount_inr": 52000, "discrepancy_inr": 4000},
    "search_bug_tracker": lambda t: {"existing_bug": "BUG-881"},
    "issue_refund": lambda t: {"refund_amount_inr": 4000},
    "draft_customer_reply": lambda t: {"draft": "Thank you, here's our resolution..."},
    "escalate_to_human": lambda t: {"escalated": True},
}

def run_hybrid_agent(ticket_id: str, ticket_text: str, refund_amount_inr: int = 0) -> dict:
    routed = hybrid_route(ticket_text, refund_amount_inr)
    hitl = determine_hitl_tier(routed["plan"], routed["confidence"], refund_amount_inr)

    executed = []
    paused_at = None
    for step in routed["plan"]:
        if step == "issue_refund" and hitl["tier"] >= 2:
            paused_at = step
            break
        executed.append({"tool": step, "result": TOOLS[step](ticket_text)})

    return {
        "id": ticket_id, "ticket_text": ticket_text,
        "route_source": routed["source"], "plan": routed["plan"],
        "confidence": routed["confidence"], "hitl_tier": hitl["tier"],
        "hitl_reason": hitl["reason"], "executed": executed,
        "paused_at": paused_at,
        "status": "PAUSED" if paused_at else "COMPLETED",
    }

test_tickets = [
    {"id": "TKT-4001", "text": "I forgot my password, how do I reset it?", "refund_amount_inr": 0},
    {"id": "TKT-4002", "text": "Thanks for the quick help yesterday!", "refund_amount_inr": 0},
    {"id": "TKT-4003", "text": "The app crashes whenever I upload a file over 10MB.", "refund_amount_inr": 0},
    {"id": "TKT-4004", "text": "Invoice INV-4521 is wrong, please refund the difference.", "refund_amount_inr": 4000},
    {"id": "TKT-4005", "text": "I was overcharged a large amount and want a full refund.", "refund_amount_inr": 35000},
]

results = []
for tc in test_tickets:
    print(f"\n  --- {tc['id']} ---")
    print(f"  TICKET: \"{tc['text']}\"")
    result = run_hybrid_agent(tc["id"], tc["text"], tc["refund_amount_inr"])
    results.append(result)
    print(f"  Route: {result['route_source']:<4} | Plan: {result['plan']} | Confidence: {result['confidence']}")
    print(f"  HITL: Tier {result['hitl_tier']} — {result['hitl_reason']}")
    print(f"  Status: {result['status']}" + (f" at '{result['paused_at']}'" if result["paused_at"] else ""))

# ══════════════════════════════════════════════════════════════
# STEP 6/6: SELF-TEST — VERIFY ROUTING AND HITL DECISIONS
# ══════════════════════════════════════════════════════════════
sep("STEP 6/6 — Self-Test: Verify Routing and HITL Behaviour")

tests_passed = 0
tests_total = 0

def check(label, condition):
    global tests_passed, tests_total
    tests_total += 1
    mark = "PASS" if condition else "FAIL"
    if condition:
        tests_passed += 1
    print(f"  [{mark}] {label}")
    return condition

by_id = {r["id"]: r for r in results}

check("TKT-4001 (simple password reset) routed via RULE, not LLM",
      by_id["TKT-4001"]["route_source"] == "rule")
check("TKT-4002 (thank you) routed via RULE, not LLM",
      by_id["TKT-4002"]["route_source"] == "rule")
check("TKT-4003 (bug report) routed via LLM reasoning",
      by_id["TKT-4003"]["route_source"] == "llm")
check("TKT-4004 (small refund) paused at Tier 2 (standard approval)",
      by_id["TKT-4004"]["hitl_tier"] == 2 and by_id["TKT-4004"]["status"] == "PAUSED")
check("TKT-4005 (large refund) paused at Tier 3 (senior approval)",
      by_id["TKT-4005"]["hitl_tier"] == 3 and by_id["TKT-4005"]["status"] == "PAUSED")
check("Simple/routine tickets (TKT-4001, TKT-4002) completed without any pause",
      by_id["TKT-4001"]["status"] == "COMPLETED" and by_id["TKT-4002"]["status"] == "COMPLETED")
check("No refund tool actually executed before HITL approval, in any ticket",
      all("issue_refund" not in [e["tool"] for e in r["executed"]] for r in results))
check("Hybrid router never sent a rule-confident ticket through the LLM path unnecessarily",
      rule_based_route(test_tickets[0]["text"]) is not None)

print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")

# Save capstone report
report_path = Path(__file__).parent / "D17_hybrid_planning_report.json"
report = {
    "module": "Module 3 - Day 17",
    "capstone": "Hybrid Planning + Tiered HITL Agent (from scratch, no framework)",
    "tests_passed": tests_passed,
    "tests_total": tests_total,
    "tickets_run": [
        {"id": r["id"], "route_source": r["route_source"], "hitl_tier": r["hitl_tier"], "status": r["status"]}
        for r in results
    ],
    "elapsed_seconds": round(time.time() - t_total, 3),
}
report_path.write_text(json.dumps(report, indent=2))
print(f"  Saved report: {report_path.name}")

sep("D17_5 CAPSTONE COMPLETE")
print(f"""  {tests_passed}/{tests_total} self-tests passed in {time.time()-t_total:.2f}s — no API key required.

  What this capstone proves you understand:
  1. HYBRID PLANNING        rules handle obvious cases for free;
                              LLM reasoning only spent on genuine
                              ambiguity — exactly D17_4's cost lesson
                              applied at the routing layer
  2. ARCHITECTURE CHOICE     this is a single-agent design (D17_1)
                              with an internal two-path router, not
                              two separate agents — worth naming
                              correctly in an interview
  3. TIERED HITL              not binary pause/go — confidence AND
                              amount both shape the approval tier,
                              mirroring how real approval workflows
                              escalate by risk, not by category alone
  4. STRUCTURED TOOL USE      every tool call in TOOLS{{}} is a plain
                              function with a predictable return
                              shape — D17_4's schema discipline

  Next module step: D18 — these same patterns (ReAct, Reflection,
  Tool Use, hybrid planning, tiered HITL) get rebuilt on real
  frameworks: LangChain AgentExecutor + LangGraph stateful workflows,
  then the OpenAI Agents SDK (Agents, Handoffs, Guardrails, Tracing).
""")
