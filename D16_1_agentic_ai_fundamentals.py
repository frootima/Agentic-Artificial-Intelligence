"""
D16_1_agentic_ai_fundamentals.py — Module 3 · Day 16
Introduction to Agentic AI: What Makes an Agent an Agent
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D16_1_agentic_ai_fundamentals.py

What this file demonstrates:
  A1. What is Agentic AI? A working definition
  A2. Agent vs Chain — the key distinction (with runnable comparison)
  A3. Why TechCorp's ticket router needed to become an agent
  A4. Agent vs traditional software — autonomous decision-making
  A5. The vocabulary you will use for the rest of this module
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D16 — INTRODUCTION TO AGENTIC AI")

# ── A1: What is Agentic AI? ─────────────────────────────────────────────
sep("A1. What is Agentic AI? A Working Definition", "-")
print("""
  Everything you built in Module 2 (D8-D15) was a CHAIN.
  A chain is a FIXED sequence of steps you wrote in advance:

      ticket -> [classify] -> [retrieve policy] -> [generate answer]

  You decided the order. You decided how many steps. The LLM only
  filled in the content at each step — it never decided WHAT TO DO
  NEXT or WHETHER to do something else instead.

  An AGENT is different. An agent is given:
    - A GOAL          ("resolve this ticket")
    - A SET OF TOOLS   (search_kb, check_policy, escalate, reply)
    - A LOOP           (think -> act -> observe -> think again)

  ...and the LLM itself DECIDES which tool to call, in what order,
  how many times, and when it's done. The control flow is no longer
  written by you in Python — it emerges from the LLM's reasoning.

  ┌─────────────────────────────────────────────────────────────────┐
  │  DEFINITION                                                      │
  │  An agentic AI system is one where an LLM uses reasoning to      │
  │  decide its own next action from a set of available tools,       │
  │  repeating that decision loop until the goal is satisfied —      │
  │  rather than following a path that a human pre-programmed.       │
  └─────────────────────────────────────────────────────────────────┘
""")

# ── A2: Agent vs Chain — runnable comparison ────────────────────────────
sep("A2. Agent vs Chain — The Key Distinction", "-")

print("""  Let's make this concrete with TechCorp's support desk.
  Same ticket. Two different control-flow philosophies.\n""")

ticket = "Customer says invoice INV-4521 shows Rs.52,000 but contract says Rs.48,000. Also app crashes on upload."


def chain_handle_ticket(ticket: str) -> list:
    """
    CHAIN APPROACH — fixed pipeline, written by a human (you).
    Every ticket goes through ALL FOUR steps, in this exact order,
    no matter what the ticket actually needs.
    """
    steps_executed = []
    steps_executed.append("Step 1 (ALWAYS): classify_ticket()")
    steps_executed.append("Step 2 (ALWAYS): retrieve_policy()")
    steps_executed.append("Step 3 (ALWAYS): generate_draft_reply()")
    steps_executed.append("Step 4 (ALWAYS): log_to_crm()")
    return steps_executed


class SimpleAgent:
    """
    AGENT APPROACH — the agent decides which tools it needs,
    based on reasoning about THIS specific ticket. A billing
    question and a bug report need completely different tools.
    """
    def __init__(self):
        self.tools_available = [
            "search_billing_system", "search_bug_tracker",
            "check_contract_terms", "create_jira_ticket",
            "draft_customer_reply", "escalate_to_human",
        ]

    def reason_and_act(self, ticket: str) -> list:
        # In a real agent this reasoning is done BY THE LLM.
        # We simulate the LLM's decision process here so you can
        # see exactly what "the agent decides" means in practice.
        actions_taken = []
        if "invoice" in ticket.lower() or "rs." in ticket.lower():
            actions_taken.append("DECIDED: this has a billing component -> call check_contract_terms()")
            actions_taken.append("DECIDED: discrepancy found -> call search_billing_system()")
        if "crash" in ticket.lower() or "bug" in ticket.lower():
            actions_taken.append("DECIDED: this has a bug component -> call search_bug_tracker()")
            actions_taken.append("DECIDED: no existing bug found -> call create_jira_ticket()")
        actions_taken.append("DECIDED: enough information gathered -> call draft_customer_reply()")
        actions_taken.append("DECIDED: goal satisfied -> STOP (no more tool calls)")
        return actions_taken


print(f"  TICKET: \"{ticket}\"\n")

print("  --- CHAIN approach (fixed steps, written in advance) ---")
for s in chain_handle_ticket(ticket):
    print(f"    {s}")

print("\n  --- AGENT approach (LLM decides at runtime) ---")
agent = SimpleAgent()
for a in agent.reason_and_act(ticket):
    print(f"    {a}")

print("""
  Notice: the agent called search_billing_system() AND search_bug_tracker()
  because THIS ticket needed both. A simpler ticket ("forgot my password")
  would have triggered a completely different, shorter sequence.
  The chain would still run all 4 fixed steps regardless.
""")

# ── A3: The TechCorp problem that forced this upgrade ───────────────────
sep("A3. Why TechCorp's Router Had to Become an Agent", "-")
print("""
  Recall the D8 chain: classify -> retrieve -> generate.
  It worked great for single-topic tickets. Then TechCorp's support
  lead brought a real backlog sample and three problems appeared:

  PROBLEM 1 — Multi-issue tickets
    "Invoice wrong AND app crashes" needs TWO different tool paths,
    not one classification label.

  PROBLEM 2 — Unknown number of steps
    Some tickets resolve in 1 lookup. Others need: check contract ->
    check refund policy -> check exception history -> THEN decide.
    A fixed chain can't flex its own length.

  PROBLEM 3 — Conditional escalation
    If the agent's own confidence is low, it should call
    escalate_to_human() — a decision that depends on the OUTCOME
    of earlier steps, which a pre-written chain cannot react to.

  Agentic AI exists specifically to solve these three problems:
  variable tool selection, variable step count, and reactive
  branching based on intermediate results.
""")

# ── A4: Agent vs traditional software ────────────────────────────────────
sep("A4. Agent vs Traditional Software — Autonomous Decision-Making", "-")
print("""  Traditional software:           if/else trees written by a developer.
  Every possible path was anticipated and coded by a human in advance.

      if ticket.category == "billing":
          route_to_billing_team()
      elif ticket.category == "technical":
          route_to_tech_team()
      else:
          route_to_general_queue()

  This works ONLY for paths the developer thought of. A ticket that
  is 60% billing and 40% technical breaks the if/else model — it has
  to be forced into one bucket, losing information.

  Agentic software: the DEVELOPER writes the TOOLS and the GOAL.
  The LLM writes the DECISION LOGIC, fresh, for every single input.

  ┌────────────────────────┬──────────────────────────────────────┐
  │ Traditional Software    │ Agentic AI System                    │
  ├────────────────────────┼──────────────────────────────────────┤
  │ Developer writes paths  │ Developer writes tools + goal         │
  │ Fixed control flow      │ LLM-generated control flow            │
  │ Breaks on novel inputs  │ Reasons about novel inputs             │
  │ Deterministic, testable │ Probabilistic, needs guardrails        │
  │ if/else, switch/case     │ Thought -> Action -> Observation loop │
  └────────────────────────┴──────────────────────────────────────┘

  This is exactly why interviewers ask "what's the difference between
  an agent and a chain" — they're testing whether you understand WHO
  controls the flow: the developer, or the model.
""")

# ── A5: Vocabulary for this module ──────────────────────────────────────
sep("A5. Vocabulary You Will Use For the Rest of Module 3", "-")
print("""  AGENT        An LLM-driven system that decides its own actions
               toward a goal, using tools, in a loop.

  TOOL         A function the agent can call (search, calculator,
               database query, send email). The agent decides WHEN
               and WHETHER to call it.

  GOAL         What the agent is trying to accomplish. Stated once,
               in the system prompt or task description.

  LOOP         The repeating cycle: think about what to do next,
               do it, observe the result, think again.

  TRAJECTORY   The full sequence of thoughts/actions/observations
               an agent produces while solving one task. This is
               what you evaluate (D17+), not just the final answer.

  AUTONOMY     The degree to which the agent makes decisions without
               human confirmation at each step. Full autonomy is
               rare in production — most real systems use HITL
               (Human-In-The-Loop) checkpoints, covered in D16_4.

  Next file: D16_2 — the six building blocks every agent is made of
  (Perception, Cognition/Reasoning, Planning, Action, Memory, Adaptability)
""")

sep("D16_1 COMPLETE")
print("""  Key takeaways:
  1. A chain has control flow written by you. An agent has control
     flow generated by the LLM at runtime.
  2. Agents solve three problems chains can't: variable tool
     selection, variable step count, reactive branching.
  3. Traditional software anticipates paths in advance. Agentic
     software reasons about paths fresh, per input.
  4. The vocabulary — agent, tool, goal, loop, trajectory, autonomy —
     will recur in every file from here through Module 3.
""")
