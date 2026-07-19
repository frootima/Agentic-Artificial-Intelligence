"""
D16_5_mini_agent_capstone.py — Module 3 · Day 16 CAPSTONE
=====================================================
WHAT THIS FILE DEMONSTRATES:
  A complete, from-scratch, zero-framework agent that uses EVERY
  concept from D16_1 through D16_4 in one runnable system:
    Step 1: Define tools (the "hands")
    Step 2: Define the brain (perception + cognition + planning)
    Step 3: Wire the Thought -> Action -> Observation loop
    Step 4: Add HITL gate + reliability ceilings
    Step 5: Run the agent on 3 TechCorp tickets
    Step 6: Self-test — verify the agent behaves correctly

THIS IS THE CAPSTONE — no LangChain, no OpenAI SDK, no API key.
Pure Python, so you see exactly what those frameworks automate
for you before D17 hands you the framework version.

RUN: python D16_5_mini_agent_capstone.py
"""
import json
import time
from pathlib import Path

def sep(t, w=66): print(f"\n{'='*w}\n  {t}\n{'='*w}")

sep("D16_5 — MINI AGENT CAPSTONE (Module 3, Day 16)")
print("  Steps: Tools -> Brain -> Loop -> HITL+Reliability -> Run -> Self-Test")

t_total = time.time()

# ══════════════════════════════════════════════════════════════
# STEP 1/6: DEFINE TOOLS (THE "HANDS")
# ══════════════════════════════════════════════════════════════
sep("STEP 1/6 — Define Tools (the Hands)")

def tool_check_contract_terms(ticket_text):
    return {"contract_amount_inr": 48000, "source": "Contract CT-2024-117"}

def tool_search_billing_system(ticket_text):
    return {"invoiced_amount_inr": 52000, "discrepancy_inr": 4000, "cause": "tax_miscalculation"}

def tool_search_bug_tracker(ticket_text):
    if "upload" in ticket_text.lower():
        return {"existing_bug": "BUG-881", "status": "known issue, fix in progress"}
    return {"existing_bug": None, "status": "no match"}

def tool_search_kb(ticket_text):
    return {"kb_article": "KB-204: Password reset instructions", "relevance": 0.81}

def tool_issue_refund(ticket_text):
    return {"refund_amount_inr": 4000, "status": "pending_approval"}

def tool_escalate_to_human(ticket_text):
    return {"escalated": True, "team": "Senior Support"}

def tool_draft_customer_reply(ticket_text):
    return {"draft": "Thank you for reaching out — here is a summary of what we found..."}

TOOLS = {
    "check_contract_terms": tool_check_contract_terms,
    "search_billing_system": tool_search_billing_system,
    "search_bug_tracker": tool_search_bug_tracker,
    "search_kb": tool_search_kb,
    "issue_refund": tool_issue_refund,
    "escalate_to_human": tool_escalate_to_human,
    "draft_customer_reply": tool_draft_customer_reply,
}

# Tools that require human approval before they can actually execute
IRREVERSIBLE_TOOLS = {"issue_refund"}

print(f"  Registered {len(TOOLS)} tools: {list(TOOLS.keys())}")
print(f"  Irreversible tools requiring HITL: {IRREVERSIBLE_TOOLS}")

# ══════════════════════════════════════════════════════════════
# STEP 2/6: DEFINE THE BRAIN
# ══════════════════════════════════════════════════════════════
sep("STEP 2/6 — Define the Brain (Perception + Cognition + Planning)")

def perceive(ticket_text: str) -> dict:
    t = ticket_text.lower()
    return {
        "has_billing": any(w in t for w in ["invoice", "rs.", "refund", "charge"]),
        "has_bug": any(w in t for w in ["crash", "error", "bug", "upload", "fails"]),
        "has_login": any(w in t for w in ["password", "login", "log in", "locked out"]),
        "urgent": any(w in t for w in ["urgent", "immediately", "asap", "critical"]),
    }

def brain_decide_next_action(goal: str, ticket_text: str, facts_known: dict) -> dict:
    """
    THE BRAIN — decides exactly ONE next action given current memory.
    Re-evaluates the FULL situation every call (true ReAct behaviour),
    rather than following a pre-written sequence.
    """
    p = perceive(ticket_text)

    if p["has_billing"] and "contract_check" not in facts_known:
        return {"thought": "Billing signal present, need contract terms first.",
                "action": "check_contract_terms"}
    if p["has_billing"] and "contract_check" in facts_known and "billing_check" not in facts_known:
        return {"thought": "Have contract terms, now verify against billing system.",
                "action": "search_billing_system"}
    if p["has_billing"] and "billing_check" in facts_known:
        disc = facts_known["billing_check"].get("discrepancy_inr", 0)
        if disc > 0 and "refund_issued" not in facts_known:
            return {"thought": f"Confirmed discrepancy of Rs.{disc}. Issue a refund.",
                    "action": "issue_refund"}
    if p["has_bug"] and "bug_check" not in facts_known:
        return {"thought": "Bug/crash signal present, checking bug tracker.",
                "action": "search_bug_tracker"}
    if p["has_login"] and "kb_check" not in facts_known:
        return {"thought": "Login issue, searching knowledge base for resolution steps.",
                "action": "search_kb"}
    if not any([p["has_billing"], p["has_bug"], p["has_login"]]) and "kb_check" not in facts_known:
        return {"thought": "No clear category detected — low confidence, escalating.",
                "action": "escalate_to_human"}
    if "reply_drafted" not in facts_known:
        return {"thought": "Have enough information. Drafting customer reply.",
                "action": "draft_customer_reply"}
    return {"thought": "Goal satisfied. Nothing more to do.", "action": "FINISH"}

print("  Brain function defined: perceives signal, re-decides ONE action per call.")

# ══════════════════════════════════════════════════════════════
# STEP 3/6: WIRE THE THOUGHT -> ACTION -> OBSERVATION LOOP
# ══════════════════════════════════════════════════════════════
sep("STEP 3/6 — Wire the Thought -> Action -> Observation Loop")

FACT_KEY_BY_ACTION = {
    "check_contract_terms": "contract_check",
    "search_billing_system": "billing_check",
    "search_bug_tracker": "bug_check",
    "search_kb": "kb_check",
    "issue_refund": "refund_issued",
    "draft_customer_reply": "reply_drafted",
}

class MiniAgentMemory:
    def __init__(self, goal, ticket_text):
        self.goal = goal
        self.ticket_text = ticket_text
        self.facts = {}
        self.trajectory = []
        self.tool_call_counts = {}

    def record(self, thought, action, observation, hitl_pending=False):
        self.trajectory.append({
            "thought": thought, "action": action,
            "observation": observation, "hitl_pending": hitl_pending,
        })
        key = FACT_KEY_BY_ACTION.get(action)
        if key and not hitl_pending:
            self.facts[key] = observation
        self.tool_call_counts[action] = self.tool_call_counts.get(action, 0) + 1

print("  MiniAgentMemory class defined: tracks facts, trajectory, per-tool call counts.")

# ══════════════════════════════════════════════════════════════
# STEP 4/6: ADD HITL GATE + RELIABILITY CEILINGS
# ══════════════════════════════════════════════════════════════
sep("STEP 4/6 — Add HITL Gate + Reliability Ceilings")

MAX_ITERATIONS = 8
MAX_SAME_TOOL_REPEATS = 2

def run_mini_agent(goal: str, ticket_text: str) -> dict:
    memory = MiniAgentMemory(goal, ticket_text)
    status = "RUNNING"

    for i in range(1, MAX_ITERATIONS + 1):
        decision = brain_decide_next_action(goal, ticket_text, memory.facts)
        action = decision["action"]

        if action == "FINISH":
            status = "FINISHED"
            memory.trajectory.append({"thought": decision["thought"], "action": "FINISH", "observation": None})
            break

        if memory.tool_call_counts.get(action, 0) >= MAX_SAME_TOOL_REPEATS:
            status = "TERMINATED_REPEAT_TOOL_LIMIT"
            break

        hitl_pending = action in IRREVERSIBLE_TOOLS
        observation = TOOLS[action](ticket_text)
        memory.record(decision["thought"], action, observation, hitl_pending=hitl_pending)

        if hitl_pending:
            status = "PAUSED_FOR_HUMAN_APPROVAL"
            break
    else:
        status = "TERMINATED_MAX_ITERATIONS"

    return {
        "goal": goal, "ticket_text": ticket_text, "status": status,
        "facts": memory.facts, "trajectory": memory.trajectory,
        "iterations_used": len(memory.trajectory),
    }

print(f"  Reliability ceilings: MAX_ITERATIONS={MAX_ITERATIONS}, "
      f"MAX_SAME_TOOL_REPEATS={MAX_SAME_TOOL_REPEATS}")
print(f"  HITL gate: any action in {IRREVERSIBLE_TOOLS} pauses the loop for approval")

# ══════════════════════════════════════════════════════════════
# STEP 5/6: RUN THE AGENT ON 3 TECHCORP TICKETS
# ══════════════════════════════════════════════════════════════
sep("STEP 5/6 — Run the Agent on 3 TechCorp Tickets")

test_tickets = [
    {
        "id": "TKT-3001",
        "goal": "resolve billing discrepancy",
        "text": "Invoice INV-4521 shows Rs.52,000 but my contract says Rs.48,000. Please fix this.",
        "expect_status": "PAUSED_FOR_HUMAN_APPROVAL",  # refund needs approval
    },
    {
        "id": "TKT-3002",
        "goal": "resolve technical issue",
        "text": "The app crashes every single time I try to upload a file.",
        "expect_status": "FINISHED",
    },
    {
        "id": "TKT-3003",
        "goal": "resolve login issue",
        "text": "I forgot my password and the login page won't send a reset email.",
        "expect_status": "FINISHED",
    },
]

results = []
for tc in test_tickets:
    print(f"\n  --- {tc['id']} ---")
    print(f"  TICKET: \"{tc['text']}\"")
    result = run_mini_agent(tc["goal"], tc["text"])
    results.append({**result, "id": tc["id"], "expect_status": tc["expect_status"]})
    for step in result["trajectory"]:
        marker = " [HITL PAUSE]" if step.get("hitl_pending") else ""
        print(f"    Thought: {step['thought']}{marker}")
        if step["action"] != "FINISH":
            print(f"      Action: {step['action']} -> {step['observation']}")
    print(f"  STATUS: {result['status']}  (iterations used: {result['iterations_used']})")

# ══════════════════════════════════════════════════════════════
# STEP 6/6: SELF-TEST — VERIFY THE AGENT BEHAVES CORRECTLY
# ══════════════════════════════════════════════════════════════
sep("STEP 6/6 — Self-Test: Verify Agent Behaviour")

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

for r in results:
    check(f"{r['id']}: status matches expected ({r['expect_status']})",
          r["status"] == r["expect_status"])

check("TKT-3001: billing discrepancy correctly detected",
      results[0]["facts"].get("billing_check", {}).get("discrepancy_inr") == 4000)

check("TKT-3001: refund did NOT silently execute (HITL gate held)",
      "refund_issued" not in results[0]["facts"])

check("TKT-3002: existing bug correctly matched",
      results[1]["facts"].get("bug_check", {}).get("existing_bug") == "BUG-881")

check("TKT-3002: reply was drafted before finishing",
      "reply_drafted" in results[1]["facts"])

check("TKT-3003: knowledge base was searched for the login issue",
      "kb_check" in results[2]["facts"])

check("All tickets stayed within MAX_ITERATIONS ceiling",
      all(r["iterations_used"] <= MAX_ITERATIONS for r in results))

# Reliability stress test: a ticket with no clear signal should escalate
ambiguous = run_mini_agent("unclear", "Hello, I have a question about something.")
check("Ambiguous ticket escalates to human instead of guessing",
      any(s["action"] == "escalate_to_human" for s in ambiguous["trajectory"]))

print(f"\n  RESULT: {tests_passed}/{tests_total} self-tests passed")

# Save capstone report
report_path = Path(__file__).parent / "D16_agent_capstone_report.json"
report = {
    "module": "Module 3 - Day 16",
    "capstone": "Mini ReAct Agent (from scratch, no framework)",
    "tests_passed": tests_passed,
    "tests_total": tests_total,
    "tickets_run": [{"id": r["id"], "status": r["status"], "iterations": r["iterations_used"]} for r in results],
    "elapsed_seconds": round(time.time() - t_total, 3),
}
report_path.write_text(json.dumps(report, indent=2))
print(f"  Saved report: {report_path.name}")

sep("D16_5 CAPSTONE COMPLETE")
print(f"""  {tests_passed}/{tests_total} self-tests passed in {time.time()-t_total:.2f}s — no API key required.

  What this capstone proves you understand:
  1. PERCEPTION + COGNITION       brain_decide_next_action() reads
                                    signal and re-decides every turn
  2. PLANNING (emergent, not fixed) each ticket took a DIFFERENT
                                    path through the same tool set
  3. ACTION                        tools execute, never reason
  4. MEMORY                        facts dict prevents redundant
                                    tool calls within one run
  5. ADAPTABILITY (hook point)     trajectory + status are exactly
                                    what an eval pipeline (D17+) reads
                                    to decide if behaviour should change
  6. HITL                          issue_refund paused for approval
                                    instead of executing silently
  7. RELIABILITY                   max_iterations + repeat-tool limit
                                    + explicit status on every exit

  Next module step: D17 — same six blocks, same loop, now built with
  LangChain AgentExecutor and the ReAct pattern by name, then the
  OpenAI Agents SDK equivalent (Agents, Handoffs, Guardrails, Tracing).
""")
