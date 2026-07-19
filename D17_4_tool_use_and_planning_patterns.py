"""
D17_4_tool_use_and_planning_patterns.py — Module 3 · Day 17
Tool Use (Structured Calling, Error Handling, Max-Iteration Safety)
and the Planning Family: Plan-and-Execute, Tree-of-Thought, ReWOO
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D17_4_tool_use_and_planning_patterns.py

What this file demonstrates:
  D1. Structured tool calling — schemas instead of free-text parsing
  D2. Error handling — a tool call that fails, and how the agent recovers
  D3. Max-iteration safety — recap and one new failure mode: cost
  D4. Plan-and-Execute — plan once, execute the whole plan, then check
  D5. Tree-of-Thought — explore multiple reasoning branches, pick the best
  D6. ReWOO — separate planning from execution to cut token cost
  D7. Choosing a planning pattern — a decision guide
"""
import json

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D17 — TOOL USE AND THE PLANNING FAMILY")

# ── D1: Structured tool calling ───────────────────────────────────
sep("D1. Structured Tool Calling — Schemas Instead of Free-Text", "-")
print("""  Early agent frameworks had the LLM output free text like
  "I should search the billing system for invoice INV-4521" and then
  REGEX-PARSED that sentence to figure out what to call. Fragile —
  any phrasing change breaks the parser.

  Modern tool calling uses a SCHEMA: the LLM outputs structured JSON
  matching a predefined shape, which is parsed deterministically.
""")

TOOL_SCHEMAS = {
    "search_billing_system": {
        "type": "object",
        "properties": {"invoice_id": {"type": "string"}},
        "required": ["invoice_id"],
    },
    "check_contract_terms": {
        "type": "object",
        "properties": {"contract_id": {"type": "string"}},
        "required": ["contract_id"],
    },
}

# What the LLM is expected to output — structured, not prose
llm_tool_call_output = {
    "tool": "search_billing_system",
    "arguments": {"invoice_id": "INV-4521"},
}

def validate_tool_call(call: dict, schemas: dict) -> dict:
    tool_name = call.get("tool")
    schema = schemas.get(tool_name)
    if schema is None:
        return {"valid": False, "error": f"unknown tool '{tool_name}'"}
    missing = [f for f in schema["required"] if f not in call.get("arguments", {})]
    if missing:
        return {"valid": False, "error": f"missing required fields: {missing}"}
    return {"valid": True, "error": None}

print(f"  LLM OUTPUT: {json.dumps(llm_tool_call_output)}")
validation = validate_tool_call(llm_tool_call_output, TOOL_SCHEMAS)
print(f"  VALIDATION: {validation}")
print("""
  This is exactly what OpenAI's function calling / tool calling API
  and LangChain's @tool decorator do under the hood: define a schema,
  let the model fill it in, validate before executing. You'll use
  this directly once we move into LangChain's tool-calling API.
""")

# ── D2: Error handling ──────────────────────────────────────────────
sep("D2. Error Handling — When a Tool Call Fails", "-")
print("""  Tools fail in production: a downstream API times out, an ID
  doesn't exist, a rate limit is hit. The agent needs an explicit
  error-handling path — not a crash, and not silent failure.
""")

def search_billing_system_unreliable(invoice_id: str) -> dict:
    """Simulates a tool that fails for an unknown invoice ID."""
    known_invoices = {"INV-4521": {"amount_inr": 52000}}
    if invoice_id not in known_invoices:
        raise ValueError(f"Invoice '{invoice_id}' not found in billing system")
    return known_invoices[invoice_id]

def call_tool_with_error_handling(tool_fn, *args, retries: int = 1) -> dict:
    attempt = 0
    while attempt <= retries:
        try:
            result = tool_fn(*args)
            return {"success": True, "result": result, "attempts": attempt + 1}
        except Exception as e:
            attempt += 1
            if attempt > retries:
                return {"success": False, "error": str(e), "attempts": attempt}
    return {"success": False, "error": "unreachable", "attempts": attempt}

print("  Calling with a VALID invoice ID:")
ok_result = call_tool_with_error_handling(search_billing_system_unreliable, "INV-4521")
print(f"    {ok_result}")

print("\n  Calling with an INVALID invoice ID:")
fail_result = call_tool_with_error_handling(search_billing_system_unreliable, "INV-9999")
print(f"    {fail_result}")
print("""
  When success=False reaches the brain, the correct next Thought is
  NOT to retry the same call again blindly — it's something like:
  "the invoice ID I extracted may be wrong, let me re-read the
  original ticket" or "escalate, this exceeds what I can resolve."
  Treating tool errors as fresh OBSERVATIONS (feeding back into
  reasoning) rather than crashes is the core idea here.
""")

# ── D3: Max-iteration safety, plus the cost failure mode ─────────────
sep("D3. Max-Iteration Safety — Recap, Plus the Cost Failure Mode", "-")
print("""  You've seen max_iterations prevent infinite loops (D16_3) and
  bound reasoning drift (D17_2). There's a THIRD reason it matters
  that's purely about money: every iteration is at least one LLM
  call. An ungoverned agent can rack up real cost on a single ticket.
""")

def estimate_cost_inr(iterations: int, cost_per_call_inr: float = 0.42) -> float:
    return round(iterations * cost_per_call_inr, 2)

for n in [3, 8, 20, 50]:
    print(f"    {n:>3} iterations -> approx Rs.{estimate_cost_inr(n)} "
          f"(at gpt-4o-mini pricing, ~Rs.0.42/call)")
print("""
  At 50 iterations on ONE ticket, you've spent roughly what a clean
  3-step resolution would cost 15 TIMES. max_iterations isn't just
  a safety feature — it's a cost control, and in interviews this is
  the angle that shows you think about agents as PRODUCTION systems,
  not demos.
""")

# ── D4: Plan-and-Execute ──────────────────────────────────────────────
sep("D4. Plan-and-Execute — Plan Once, Execute, Then Check", "-")
print("""  Unlike ReAct's step-by-step interleaving, Plan-and-Execute
  splits clearly into two phases: a PLANNER produces the full
  sequence of steps up front, then an EXECUTOR runs through them.
  Re-planning only happens if execution reveals the plan was wrong.
""")

def planner(goal: str) -> list:
    return ["check_contract_terms", "search_billing_system", "draft_customer_reply"]

def executor(plan: list) -> list:
    results = []
    for step in plan:
        results.append({"step": step, "result": f"executed {step} successfully"})
    return results

plan = planner("resolve billing discrepancy")
print(f"  PLAN (decided upfront): {plan}")
exec_results = executor(plan)
for r in exec_results:
    print(f"    {r['step']:<28} -> {r['result']}")
print("""
  WHEN TO USE: tasks where the steps are well-understood and rarely
  change based on intermediate results — e.g. a known compliance
  checklist. FEWER LLM calls than ReAct (one planning call instead
  of re-reasoning every step), at the cost of being less adaptive
  if step 2's result invalidates step 3's premise.
""")

# ── D5: Tree-of-Thought ───────────────────────────────────────────────
sep("D5. Tree-of-Thought — Explore Multiple Branches, Pick the Best", "-")
print("""  Instead of committing to ONE reasoning path, Tree-of-Thought
  generates SEVERAL candidate approaches, evaluates each, and keeps
  the best — optionally branching further from the winner. Useful
  when there's no obviously correct first move.
""")

def generate_candidate_approaches(problem: str) -> list:
    return [
        {"approach": "Offer full refund immediately", "risk": "high cost, fast resolution"},
        {"approach": "Investigate root cause first, then decide", "risk": "slower, more accurate"},
        {"approach": "Escalate directly to senior support", "risk": "fastest for customer, may be unnecessary"},
    ]

def score_approach(approach: dict) -> float:
    # Simulated scoring — in a real ToT agent, an LLM call scores each
    scores = {
        "Offer full refund immediately": 0.55,
        "Investigate root cause first, then decide": 0.82,
        "Escalate directly to senior support": 0.40,
    }
    return scores.get(approach["approach"], 0.0)

problem = "Customer disputes an invoice amount with no clear contract reference"
candidates = generate_candidate_approaches(problem)
print(f"  PROBLEM: \"{problem}\"\n")
for c in candidates:
    score = score_approach(c)
    print(f"    Branch: \"{c['approach']}\" (risk: {c['risk']}) -> score {score}")

best = max(candidates, key=score_approach)
print(f"\n  SELECTED BRANCH: \"{best['approach']}\" (highest score)")
print("""
  WHEN TO USE: ambiguous problems with several plausible first moves
  and a real cost to choosing wrong — e.g. a complex escalation
  decision. EXPENSIVE: generating + scoring N branches multiplies
  LLM calls by roughly N compared to a single linear approach.
""")

# ── D6: ReWOO ───────────────────────────────────────────────────────
sep("D6. ReWOO — Reasoning WithOut Observation, Cutting Token Cost", "-")
print("""  ReWOO's key insight: in ReAct, the FULL observation from every
  tool call gets fed back into the next reasoning call — and that
  reasoning call re-reads the ENTIRE growing trajectory each time.
  For long trajectories, that's a lot of repeated tokens.

  ReWOO separates planning from execution more aggressively than
  Plan-and-Execute: the PLANNER produces a plan with PLACEHOLDER
  variables for tool outputs (not yet knowing the real values), all
  tools run in a batch, and only THEN does a final reasoning call
  substitute in the real results — once, not after every single step.
""")

def rewoo_plan_with_placeholders(goal: str) -> list:
    return [
        {"step": 1, "tool": "check_contract_terms", "output_var": "#E1"},
        {"step": 2, "tool": "search_billing_system", "output_var": "#E2"},
        {"step": 3, "tool": "compare_amounts", "uses": ["#E1", "#E2"], "output_var": "#E3"},
    ]

def rewoo_execute_batch(plan: list) -> dict:
    """All tool calls run WITHOUT any intermediate LLM reasoning call."""
    results = {}
    results["#E1"] = {"contract_amount_inr": 48000}
    results["#E2"] = {"invoiced_amount_inr": 52000}
    results["#E3"] = {"discrepancy_inr": results["#E2"]["invoiced_amount_inr"] - results["#E1"]["contract_amount_inr"]}
    return results

plan = rewoo_plan_with_placeholders("resolve billing discrepancy")
print("  PLAN WITH PLACEHOLDERS (one planning call, before any tool runs):")
for step in plan:
    print(f"    {step}")

print("\n  EXECUTING ALL TOOLS IN BATCH (zero reasoning calls between them):")
results = rewoo_execute_batch(plan)
for var, val in results.items():
    print(f"    {var} = {val}")

print(f"\n  FINAL SYNTHESIS (one reasoning call, substituting real values):")
print(f"    \"Discrepancy of Rs.{results['#E3']['discrepancy_inr']} found "
      f"(contract {results['#E1']} vs invoice {results['#E2']})\"")
print("""
  COMPARE LLM CALL COUNT for this 3-tool task:
    ReAct:           4 reasoning calls (one per step + final answer)
    Plan-and-Execute: 1 planning call + 1 final check call = 2
    ReWOO:            1 planning call + 1 synthesis call = 2, but the
                       synthesis call's prompt is SHORTER (no repeated
                       trajectory history, just final substituted values)
  WHEN TO USE: high tool-call-count tasks where minimizing token
  spend matters more than adapting mid-execution.
""")

# ── D7: Choosing a planning pattern ───────────────────────────────────
sep("D7. Choosing a Planning Pattern — Decision Guide", "-")
print("""  ┌────────────────┬────────────────────────────┬───────────────────┐
  │ Pattern         │ Best When                    │ LLM Call Cost      │
  ├────────────────┼────────────────────────────┼───────────────────┤
  │ ReAct           │ Steps depend on prior results│ High (1 per step)  │
  │ Plan-and-Execute│ Steps well-known, rarely shift│ Low (1-2 total)    │
  │ Tree-of-Thought │ Ambiguous first move, high     │ Very high (Nx)      │
  │                 │ stakes if wrong                │                     │
  │ ReWOO           │ Many tools, cost-sensitive,    │ Low, shorter prompts│
  │                 │ steps mostly independent        │                     │
  └────────────────┴────────────────────────────┴───────────────────┘

  Interview signal: naming ReWOO or Tree-of-Thought correctly, and
  explaining the LLM-call-count tradeoff, is a strong differentiator
  — most candidates only know ReAct by name.
""")

sep("D17_4 COMPLETE")
print("""  Key takeaways:
  1. Structured tool calling (schema + validation) replaced fragile
     free-text parsing — this is what function/tool-calling APIs do.
  2. Tool errors should become OBSERVATIONS fed back to the brain,
     not crashes or silent failures.
  3. max_iterations is also a COST control, not just a safety net —
     iteration count maps directly to LLM spend.
  4. Plan-and-Execute, Tree-of-Thought, and ReWOO are alternatives to
     ReAct, each trading adaptability against LLM call cost
     differently — choose based on task shape, not habit.

  Next file: D17_5 — the capstone: hybrid planning (rules + LLM) and
  HITL depth, combining several of today's patterns into one agent.
""")
