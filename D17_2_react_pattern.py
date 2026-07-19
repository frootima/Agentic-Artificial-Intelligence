"""
D17_2_react_pattern.py — Module 3 · Day 17
The ReAct Pattern: Reason + Act — Thought -> Action -> Observation
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D17_2_react_pattern.py

What this file demonstrates:
  B1. ReAct, formally — same loop as D16_3, now with the industry name
  B2. Why "interleaving" reasoning and acting beats "plan once, then act"
  B3. The canonical ReAct trace format (what you'll see in LangSmith/traces)
  B4. ReAct's known failure mode: reasoning drift across many steps
  B5. A from-scratch ReAct agent answering a multi-step TechCorp question
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D17 — THE REACT PATTERN, FORMALISED")

# ── B1: ReAct formally ────────────────────────────────────────────
sep("B1. ReAct, Formally — Same Loop, Industry Name", "-")
print("""  In D16_3 you built: Thought -> Action -> Observation -> repeat.
  That loop has a name in the literature and in every framework
  you'll touch next: ReAct (Yao et al., 2022) — short for
  "Reason + Act".

  ReAct's core claim: an LLM that INTERLEAVES reasoning traces with
  actions (rather than reasoning once, then acting blindly, or
  acting without any reasoning at all) produces more reliable,
  more interpretable agent behaviour.

  The canonical format, verbatim, is what you'll see in LangChain
  verbose output and LangSmith traces starting next class:

      Thought: <the model's reasoning about what to do next>
      Action: <tool name>
      Action Input: <arguments for the tool>
      Observation: <what the tool returned>
      ... (repeat) ...
      Thought: I now know the final answer
      Final Answer: <the answer to the original question>

  You already built every piece of this in D16_3's brain/hands/
  memory functions — ReAct is the formal name for that exact loop.
""")

# ── B2: Interleaving vs plan-once-then-act ──────────────────────────
sep("B2. Why Interleaving Beats Plan-Once-Then-Act", "-")
print("""  Compare two strategies on the same multi-step question.
""")

question = "Is Priya Kumar's manager's department governed by a WFH policy, and if so what does it allow?"

def plan_once_then_act(question: str) -> list:
    """
    NAIVE STRATEGY: decide the FULL plan up front, before seeing any
    results, then execute blindly.
    """
    plan = ["lookup_employee", "lookup_manager", "lookup_department", "lookup_policy"]
    print(f"    Plan decided BEFORE any tool call: {plan}")
    return plan

def react_interleaved(question: str) -> list:
    """
    REACT STRATEGY: decide ONE step, observe the result, THEN decide
    the next step — informed by what was actually found.
    """
    facts = {}
    steps_taken = []

    decision = "lookup_employee"
    print(f"    Thought: need to find Priya Kumar's record first.")
    facts["employee"] = {"name": "Priya Kumar", "manager": "Ravi Sharma"}
    steps_taken.append(decision)

    print(f"    Observation: manager is Ravi Sharma.")
    print(f"    Thought: now I need Ravi's department.")
    decision = "lookup_manager_department"
    facts["department"] = "Sales"
    steps_taken.append(decision)

    print(f"    Observation: department is Sales.")
    print(f"    Thought: now check if Sales has a WFH policy.")
    decision = "lookup_policy"
    facts["policy_exists"] = True
    steps_taken.append(decision)

    print(f"    Observation: WFH Policy 2025 found, applies to Sales.")
    print(f"    Thought: I have everything needed. No further lookups required.")
    return steps_taken

print("  STRATEGY A — plan-once-then-act:")
plan_a = plan_once_then_act(question)
print(f"    PROBLEM: if 'lookup_employee' returns 'Priya has NO manager on file',")
print(f"    steps 2-4 of this fixed plan are now meaningless, but they still run.\n")

print("  STRATEGY B — ReAct (interleaved):")
plan_b = react_interleaved(question)
print(f"\n    Steps actually taken: {plan_b}")
print("""
  ReAct's advantage isn't fewer steps — it's that each step is
  informed by the PREVIOUS step's real result, so the agent can
  stop early, change direction, or retry, instead of executing a
  plan that's already known to be pointless.
""")

# ── B3: Canonical trace format ───────────────────────────────────────
sep("B3. The Canonical ReAct Trace Format", "-")
print("""  This is exactly what shows up in LangChain's verbose=True output
  or a LangSmith trace — memorise this shape, you'll read dozens of
  these in the next few classes:
""")

react_trace = [
    {"thought": "I need to find who Priya Kumar reports to.",
     "action": "lookup_employee", "action_input": "Priya Kumar",
     "observation": "Priya Kumar reports to Ravi Sharma."},
    {"thought": "Now I need Ravi Sharma's department.",
     "action": "lookup_manager_department", "action_input": "Ravi Sharma",
     "observation": "Ravi Sharma manages the Sales department."},
    {"thought": "Now I need to check if Sales has a WFH policy.",
     "action": "lookup_policy", "action_input": "Sales",
     "observation": "WFH Policy 2025 applies to Sales: 3 days/week remote."},
    {"thought": "I now know the final answer.",
     "action": "FINISH", "action_input": None,
     "observation": None},
]

for i, step in enumerate(react_trace, 1):
    print(f"  Step {i}:")
    print(f"    Thought: {step['thought']}")
    if step["action"] != "FINISH":
        print(f"    Action: {step['action']}")
        print(f"    Action Input: {step['action_input']}")
        print(f"    Observation: {step['observation']}")
    else:
        print(f"    Final Answer: Yes — WFH Policy 2025 applies to Sales, allowing 3 remote days/week.")
    print()

# ── B4: ReAct's known failure mode ────────────────────────────────────
sep("B4. ReAct's Known Failure Mode — Reasoning Drift", "-")
print("""  As the trajectory grows long (8, 10, 15+ steps), the model's
  later Thoughts start drifting from the ORIGINAL question — it
  optimises for "what's a sensible next step given recent context"
  rather than "what does the original question actually need."

  This is exactly why D16_3's max_iterations ceiling matters for a
  SECOND reason beyond infinite-loop safety: it also bounds how far
  reasoning can drift before you force a stop and re-evaluate.
""")

def simulate_drift(steps: int):
    original_goal = "Is Sales governed by a WFH policy?"
    current_focus = original_goal
    drift_log = []
    drift_events = ["check policy approval chain", "check policy's history of amendments",
                     "check who approved the original policy", "check that approver's other policies",
                     "check department headcount trends", "check unrelated HR metrics"]
    for i in range(steps):
        if i < len(drift_events):
            current_focus = drift_events[i]
        drift_log.append(current_focus)
    return original_goal, drift_log

goal, drift = simulate_drift(6)
print(f"  ORIGINAL GOAL: \"{goal}\"")
print(f"  Thought-by-thought focus across 6 simulated steps:")
for i, focus in enumerate(drift, 1):
    flag = "  <-- already off-topic" if i >= 3 else ""
    print(f"    Step {i}: {focus}{flag}")
print("""
  Mitigations you'll use in practice (covered properly in D17_3 and
  D17_4): periodic Reflection steps that re-check progress against
  the ORIGINAL goal, and tighter max_iterations for tasks where
  drift risk is high.
""")

# ── B5: A from-scratch ReAct agent ───────────────────────────────────
sep("B5. A From-Scratch ReAct Agent on a Multi-Step Question", "-")
print("""  Putting it together: one runnable ReAct loop answering the
  multi-hop TechCorp question end to end.
""")

KB = {
    "Priya Kumar": {"manager": "Ravi Sharma"},
    "Ravi Sharma": {"department": "Sales"},
    "Sales": {"policy": "WFH Policy 2025: 3 remote days/week"},
}

def react_tool_lookup(key: str) -> dict:
    return KB.get(key, {"error": "not found"})

def react_brain(question: str, facts: dict) -> dict:
    if "manager" not in facts:
        return {"thought": "Need the employee's manager first.", "action": "lookup_employee", "query": "Priya Kumar"}
    if "department" not in facts:
        return {"thought": "Need the manager's department.", "action": "lookup_manager", "query": facts["manager"]}
    if "policy" not in facts:
        return {"thought": "Need the department's WFH policy.", "action": "lookup_department", "query": facts["department"]}
    return {"thought": "I now know the final answer.", "action": "FINISH", "query": None}

def run_react(question: str, max_steps: int = 6) -> str:
    facts = {}
    for i in range(1, max_steps + 1):
        decision = react_brain(question, facts)
        print(f"  Step {i} — Thought: {decision['thought']}")
        if decision["action"] == "FINISH":
            break
        result = react_tool_lookup(decision["query"])
        print(f"           Action: {decision['action']}({decision['query']!r}) -> Observation: {result}")
        if decision["action"] == "lookup_employee":
            facts["manager"] = result.get("manager")
        elif decision["action"] == "lookup_manager":
            facts["department"] = result.get("department")
        elif decision["action"] == "lookup_department":
            facts["policy"] = result.get("policy")
    return f"Final Answer: {facts.get('policy', 'unable to determine')}"

print(f"  QUESTION: \"{question}\"\n")
answer = run_react(question)
print(f"\n  {answer}")

sep("D17_2 COMPLETE")
print("""  Key takeaways:
  1. ReAct = the name for the Thought->Action->Observation loop you
     already built in D16_3. Same mechanics, industry-standard term.
  2. Interleaving reasoning with acting beats planning the full
     sequence upfront — each step is informed by the real previous
     result, not a guess made before any evidence existed.
  3. The canonical trace format (Thought/Action/Action Input/
     Observation/Final Answer) is exactly what LangChain verbose
     output and LangSmith traces show you.
  4. Long ReAct trajectories can drift from the original goal —
     max_iterations bounds this, and Reflection (next file) corrects it.

  Next file: D17_3 — the Reflection pattern: agents that critique
  and improve their own output before finalising an answer.
""")
