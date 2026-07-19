"""
D16_4_production_agents_and_hitl.py — Module 3 · Day 16
Agent vs Traditional Software in Production, Human-in-the-Loop (HITL),
and Agent Reliability Patterns
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D16_4_production_agents_and_hitl.py

What this file demonstrates:
  D1. Traditional software failure mode on a novel input
  D2. The SAME input handled by an agent — graceful reasoning
  D3. Human-in-the-Loop (HITL) — when and how to add it
  D4. Reliability patterns: max iterations, fallback, safe termination
  D5. Context Engineering — system prompt + goal framing done right
  D6. A capstone-preview: this is the design you'll build in D16_5
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D16 — PRODUCTION AGENTS, HITL, AND RELIABILITY")

# ── D1: Traditional software failure mode ───────────────────────────
sep("D1. Traditional Software Failure Mode on a Novel Input", "-")
print("""  Traditional if/else routing only works for inputs the developer
  anticipated. Watch it break on a real (slightly unusual) ticket.
""")

def traditional_router(ticket: str) -> str:
    """A classic if/else router — the kind D8 deliberately replaced."""
    t = ticket.lower()
    if "invoice" in t or "refund" in t:
        return "ROUTE: Billing Team"
    elif "crash" in t or "error" in t:
        return "ROUTE: Technical Team"
    elif "password" in t:
        return "ROUTE: IT Support"
    else:
        return "ROUTE: General Queue (unrecognised pattern)"

novel_ticket = "My manager approved a refund last week but I never got the credit, and now the portal won't even let me log in to check."

print(f"  TICKET: \"{novel_ticket}\"\n")
result = traditional_router(novel_ticket)
print(f"  Traditional router output: {result}")
print("""
  PROBLEM: this ticket is BOTH a billing issue (missing refund) AND
  a login/IT issue. The if/elif chain hit "refund" first and routed
  the WHOLE ticket to Billing — silently dropping the login problem.
  No error was raised. The system looks like it worked. It didn't.
""")

# ── D2: Same input, handled by an agent ──────────────────────────────
sep("D2. The Same Input, Handled by an Agent", "-")
print("""  An agent doesn't pick ONE bucket — it reasons about ALL signals
  present and can take multiple actions for one input.
""")

def agent_handle_ticket(ticket: str) -> list:
    t = ticket.lower()
    actions = []
    if "refund" in t:
        actions.append("DECIDED: missing refund detected -> notify_billing_team()")
    if "log in" in t or "login" in t or "password" in t:
        actions.append("DECIDED: login blocker detected -> notify_it_support()")
    if len(actions) > 1:
        actions.append("DECIDED: multiple issues -> link both tickets to same customer record")
    actions.append("DECIDED: draft a single combined reply acknowledging both issues")
    return actions

print(f"  TICKET: \"{novel_ticket}\"\n")
for a in agent_handle_ticket(novel_ticket):
    print(f"    {a}")
print("""
  Neither issue got silently dropped. This is the practical payoff
  of "autonomous decision-making" — not a buzzword, just: the system
  noticed BOTH problems because it reasoned about the whole input
  instead of matching the first keyword and stopping.
""")

# ── D3: Human-in-the-Loop (HITL) ─────────────────────────────────────
sep("D3. Human-in-the-Loop (HITL) — When and How to Add It", "-")
print("""  Full autonomy sounds appealing but is RARELY what production
  systems actually deploy. Three concrete reasons to add a human
  checkpoint, with the TechCorp example for each:

  1. IRREVERSIBLE ACTIONS
     Sending money, deleting records, emailing a customer directly.
     TechCorp example: agent drafts a refund of Rs.15,000 — a human
     approves before the transaction actually executes.

  2. LOW CONFIDENCE
     The agent itself isn't sure. TechCorp example: agent's
     classification confidence is 0.40 (see D16_2) — instead of
     guessing, it pauses and asks a human to confirm the category.

  3. NOVEL / OUT-OF-DISTRIBUTION INPUT
     The agent has never seen anything like this ticket before.
     TechCorp example: a ticket mentions a product line that
     doesn't exist in the knowledge base — escalate rather than
     hallucinate an answer.

  Here's the HITL gate as code — notice it's just ONE extra check
  inserted into the loop from D16_3, not a different architecture:
""")

def needs_human_approval(action: str, confidence: float, amount_inr: int = 0) -> bool:
    if action in ("issue_refund", "send_customer_email", "delete_record"):
        return True
    if confidence < 0.6:
        return True
    if amount_inr > 10000:
        return True
    return False

test_cases = [
    {"action": "search_kb", "confidence": 0.95, "amount_inr": 0},
    {"action": "issue_refund", "confidence": 0.95, "amount_inr": 15000},
    {"action": "draft_customer_reply", "confidence": 0.35, "amount_inr": 0},
    {"action": "create_jira_ticket", "confidence": 0.88, "amount_inr": 0},
]
print("  Action                  Confidence  Amount(Rs)  Needs Human Approval?")
print("  " + "-" * 68)
for tc in test_cases:
    gate = needs_human_approval(tc["action"], tc["confidence"], tc["amount_inr"])
    print(f"  {tc['action']:<24} {tc['confidence']:<11} {tc['amount_inr']:<11} {'YES — pause' if gate else 'no — proceed'}")

print("""
  In LangGraph (D17+) this exact gate becomes `interrupt_before` on
  a graph node. In OpenAI Agents SDK it's a guardrail. Different
  syntax, same idea: a checkpoint where the loop PAUSES and waits
  for a human decision before the action actually executes.
""")

# ── D4: Reliability patterns ──────────────────────────────────────────
sep("D4. Reliability Patterns — Max Iterations, Fallback, Safe Termination", "-")
print("""  D16_3 showed why max_iterations matters. Here are the THREE
  reliability patterns every production agent needs, together:
""")

class ReliableAgentLoop:
    def __init__(self, max_iterations=5, max_same_tool_repeats=2):
        self.max_iterations = max_iterations
        self.max_same_tool_repeats = max_same_tool_repeats
        self.tool_call_counts = {}

    def check_safe_to_call(self, tool_name: str) -> bool:
        """FALLBACK PATTERN: refuse to call the same tool too many times."""
        count = self.tool_call_counts.get(tool_name, 0)
        return count < self.max_same_tool_repeats

    def record_call(self, tool_name: str):
        self.tool_call_counts[tool_name] = self.tool_call_counts.get(tool_name, 0) + 1

    def run(self, decisions: list):
        """SAFE TERMINATION PATTERN: every exit path is logged and explicit."""
        for i, decision in enumerate(decisions, 1):
            if i > self.max_iterations:
                print(f"    [SAFE STOP] Hit max_iterations={self.max_iterations}. "
                      f"Returning best-effort partial answer + flag for human review.")
                return "TERMINATED: max_iterations"
            tool = decision["action"]
            if tool == "FINISH":
                print(f"    [CLEAN STOP] Agent decided it's done at iteration {i}.")
                return "TERMINATED: agent_finished"
            if not self.check_safe_to_call(tool):
                print(f"    [SAFE STOP] Tool '{tool}' already called "
                      f"{self.max_same_tool_repeats}x — likely stuck. Escalating to human.")
                return "TERMINATED: repeat_tool_limit"
            self.record_call(tool)
            print(f"    Iteration {i}: calling '{tool}' (call #{self.tool_call_counts[tool]})")
        print(f"    [SAFE STOP] Ran out of decisions to process.")
        return "TERMINATED: no_more_decisions"

print("  SCENARIO A — agent stuck repeating one tool:")
stuck_decisions = [{"action": "search_kb"}] * 6
loop_a = ReliableAgentLoop(max_iterations=5, max_same_tool_repeats=2)
outcome_a = loop_a.run(stuck_decisions)
print(f"    Outcome: {outcome_a}\n")

print("  SCENARIO B — agent finishes cleanly within budget:")
clean_decisions = [{"action": "search_kb"}, {"action": "draft_reply"}, {"action": "FINISH"}]
loop_b = ReliableAgentLoop(max_iterations=5, max_same_tool_repeats=2)
outcome_b = loop_b.run(clean_decisions)
print(f"    Outcome: {outcome_b}")

print("""
  Three patterns shown here, all standard interview talking points:
    - max_iterations          -> hard ceiling on total loop turns
    - max_same_tool_repeats   -> detects "stuck in a rut" behaviour
    - explicit termination    -> every exit path is named and logged,
                                  never a silent crash or timeout
""")

# ── D5: Context Engineering ───────────────────────────────────────────
sep("D5. Context Engineering — System Prompt and Goal Framing", "-")
print("""  "Context engineering" is the discipline of deciding exactly what
  goes into the LLM's context window at each turn: the system
  prompt, the goal statement, which tools are described, and how
  much trajectory history to include. Get this wrong and the agent
  either ignores the goal or runs out of context mid-task.

  A WEAK system prompt vs a WELL-ENGINEERED one for the same agent:
""")

weak_prompt = "You are a helpful assistant. Help the user with their support ticket."

strong_prompt = """You are TechCorp's Tier-1 support triage agent.

GOAL: For each ticket, identify ALL issues present (a ticket can have
more than one), gather the minimum information needed to resolve or
route each issue, then produce ONE combined customer-facing reply.

AVAILABLE TOOLS: check_contract_terms, search_billing_system,
search_bug_tracker, escalate_to_human, draft_customer_reply.

RULES:
- Never call the same tool more than twice for one ticket.
- If your confidence in the category is below 0.6, escalate_to_human
  instead of guessing.
- Any action involving a refund over Rs.10,000 requires human approval
  before execution — draft it but mark status="pending_approval".
- Stop once you have enough information to fully answer; do not call
  extra tools "just in case"."""

print("  WEAK PROMPT:")
print(f"    \"{weak_prompt}\"")
print(f"    Problems: no goal precision, no tool list, no stop")
print(f"    criteria, no safety rules. The LLM has to guess all of it.\n")

print("  WELL-ENGINEERED PROMPT (excerpt):")
for line in strong_prompt.split("\n")[:6]:
    print(f"    {line}")
print("    ...")
print("""
  Notice the strong prompt encodes EXACTLY the reliability patterns
  from D4 (tool repeat limits, confidence threshold, HITL trigger)
  directly into context — so the brain (D16_3, C2) has these rules
  available on every single reasoning turn, not just once at setup.
""")

# ── D6: Capstone preview ───────────────────────────────────────────────
sep("D6. Capstone Preview — What You'll Build in D16_5", "-")
print("""  Everything in D16_1 through D16_4 — chain vs agent, the six
  blocks, the loop, HITL, reliability patterns, context engineering
  — comes together in D16_5 as ONE small but complete agent built
  from scratch, with zero framework dependencies. It mirrors the
  two real capstone projects this module builds toward:

    1. RESEARCH AGENT       (ReAct pattern + OpenAI Agents SDK,
                              built properly in D17+)
    2. EMAIL-DRAFT AGENT     (LangGraph + human approval gate,
                              built properly in D18+)

  D16_5 is the from-scratch "see how the engine works before you
  drive the framework's car" version — so when LangGraph's
  `interrupt_before` or the OpenAI SDK's guardrails show up next,
  you already know exactly what they're automating for you.
""")

sep("D16_4 COMPLETE")
print("""  Key takeaways:
  1. Traditional if/else routing silently drops information on
     multi-issue inputs. Agents reason about the WHOLE input.
  2. HITL gates belong wherever actions are irreversible, confidence
     is low, or the input is out-of-distribution — not everywhere.
  3. Reliability = max_iterations + repeat-tool detection + explicit,
     logged termination on every exit path.
  4. Context engineering means deliberately deciding what's in the
     prompt: goal, tools, rules, and stop criteria — not vibes.

  Next file: D16_5 — the full from-scratch agent capstone, tying
  every block from this module into one runnable mini ReAct agent.
""")
