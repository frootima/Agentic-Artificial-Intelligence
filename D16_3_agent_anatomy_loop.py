"""
D16_3_agent_anatomy_loop.py — Module 3 · Day 16
Agent Anatomy: Perception -> Reasoning -> Action Loop
"LLM as the brain, tools as hands, memory as context"
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D16_3_agent_anatomy_loop.py

What this file demonstrates:
  C1. The anatomy diagram: how the six blocks collapse into ONE loop
  C2. "LLM as the brain" — the reasoning engine, isolated
  C3. "Tools as hands" — the action interface, isolated
  C4. "Memory as context" — what gets fed back into the brain
  C5. The full Perception -> Reasoning -> Action loop, running live
  C6. Why the loop needs a STOP condition — and what happens without one
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D16 — AGENT ANATOMY: THE REASONING LOOP")

# ── C1: The anatomy diagram ──────────────────────────────────────────
sep("C1. The Anatomy Diagram — Six Blocks Collapse Into One Loop", "-")
print("""  D16_2 gave you six separate blocks. In a running agent, four of
  them (Perception, Cognition, Planning, Action) actually execute as
  ONE repeating loop, while Memory and Adaptability sit ALONGSIDE
  the loop, feeding it and being fed by it.

                    ┌─────────────────────────────┐
                    │                               │
                    ▼                               │
            ┌───────────────┐                       │
            │  PERCEPTION    │   (read input/        │
            │  + COGNITION   │    observation,       │
            │  "THOUGHT"     │    reason about it)    │
            └───────┬────────┘                       │
                    │ decides next action             │
                    ▼                                 │
            ┌───────────────┐                         │
            │   ACTION       │   (call a tool)         │
            │  "ACT"         │                         │
            └───────┬────────┘                         │
                    │ tool returns a result            │
                    ▼                                 │
            ┌───────────────┐                         │
            │  OBSERVATION   │   (result becomes        │
            │                │    new input)            │
            └───────┬────────┘                         │
                    └─────────────────────────────────┘
                       loops back to THOUGHT, with the
                       observation now part of context

            MEMORY sits beside this loop — every Thought,
            Action, and Observation gets appended to it.
            Each new Thought READS memory as part of its context.

  This is the THOUGHT -> ACTION -> OBSERVATION cycle. You'll meet it
  again by name in D17 as the "ReAct" pattern — what you're seeing
  here is ReAct's actual mechanics, built without any framework.
""")

# ── C2: LLM as the brain ─────────────────────────────────────────────
sep("C2. \"LLM as the Brain\" — The Reasoning Engine, Isolated", "-")
print("""  The brain's ONLY job: given everything it currently knows
  (the context), decide the SINGLE next action. Not the whole plan
  — just the next step. This is a critical detail: ReAct-style
  agents re-reason after EVERY action, not just once at the start.

  We simulate the brain's decision function below. In production
  this function body is replaced by one LLM call with a system
  prompt describing the available tools and the goal.
""")

def brain_decide_next_action(context: dict) -> dict:
    """
    THE BRAIN. Looks at current context (goal + memory so far) and
    decides exactly ONE next action: which tool, or whether to stop.
    """
    goal = context["goal"]
    known_facts = context["memory"]["facts"]

    if "billing" in goal.lower() and "contract_check" not in known_facts:
        return {"thought": "I need the contract terms before I can verify the invoice.",
                "action": "check_contract_terms", "action_input": {}}
    if "billing" in goal.lower() and "contract_check" in known_facts and "billing_check" not in known_facts:
        return {"thought": "I have the contract terms. Now compare against the billing system.",
                "action": "search_billing_system", "action_input": {}}
    if "contract_check" in known_facts and "billing_check" in known_facts:
        return {"thought": "I have enough information to answer. No more tools needed.",
                "action": "FINISH", "action_input": {}}
    return {"thought": "Unclear goal, escalating.", "action": "escalate_to_human", "action_input": {}}

print("  Example single decision (goal: resolve a billing discrepancy):")
ctx_demo = {"goal": "resolve billing discrepancy", "memory": {"facts": {}}}
decision = brain_decide_next_action(ctx_demo)
print(f"    Thought: {decision['thought']}")
print(f"    Action chosen: {decision['action']}")
print("""
  Notice the brain only decided ONE step — "check_contract_terms" —
  not the entire plan. It will be called again after that tool
  returns, with the updated context, to decide the NEXT step.
""")

# ── C3: Tools as hands ───────────────────────────────────────────────
sep("C3. \"Tools as Hands\" — The Action Interface, Isolated", "-")
print("""  Hands don't think. They execute precisely what the brain asked
  for, and report back exactly what happened — no interpretation,
  no judgement. This separation matters: if a tool ALSO tried to
  "decide" things, you'd have reasoning duplicated in two places,
  which is how agents become unpredictable and hard to debug.
""")

def tool_check_contract_terms(_input):
    return {"contract_amount_inr": 48000, "source": "Contract CT-2024-117"}

def tool_search_billing_system(_input):
    return {"invoiced_amount_inr": 52000, "discrepancy_inr": 4000}

def tool_escalate_to_human(_input):
    return {"escalated": True, "team": "Senior Support"}

HANDS = {
    "check_contract_terms": tool_check_contract_terms,
    "search_billing_system": tool_search_billing_system,
    "escalate_to_human": tool_escalate_to_human,
}

def hands_execute(action_name: str, action_input: dict) -> dict:
    """THE HANDS. Pure execution. No reasoning happens here."""
    fn = HANDS.get(action_name)
    if fn is None:
        return {"error": f"no hand registered for tool '{action_name}'"}
    return fn(action_input)

print("  Executing the brain's chosen action:")
result = hands_execute(decision["action"], decision["action_input"])
print(f"    hands_execute('{decision['action']}') -> {result}")
print("""
  The hands returned a raw dict. It is the BRAIN's job (next loop
  iteration) to interpret what this dict means for the goal — the
  hands themselves never interpret their own output.
""")

# ── C4: Memory as context ───────────────────────────────────────────
sep("C4. \"Memory as Context\" — What Gets Fed Back Into the Brain", "-")
print("""  This is the piece that makes the loop actually loop with
  GROWING knowledge instead of repeating itself. After every
  Action -> Observation, memory is updated, and the FULL updated
  memory is handed back to the brain as part of its next context.
""")

class LoopMemory:
    def __init__(self, goal):
        self.goal = goal
        self.facts = {}
        self.trajectory = []

    def update(self, thought, action, action_input, observation):
        self.trajectory.append({
            "thought": thought, "action": action,
            "action_input": action_input, "observation": observation,
        })
        if action == "check_contract_terms":
            self.facts["contract_check"] = observation
        if action == "search_billing_system":
            self.facts["billing_check"] = observation

    def as_context(self):
        return {"goal": self.goal, "memory": {"facts": self.facts, "trajectory": self.trajectory}}

mem = LoopMemory(goal="resolve billing discrepancy")
mem.update(decision["thought"], decision["action"], decision["action_input"], result)
print(f"  Memory after step 1: facts={list(mem.facts.keys())}, trajectory_len={len(mem.trajectory)}")
print("""
  This `as_context()` dict is EXACTLY what gets passed back into
  brain_decide_next_action() for the next loop iteration. The brain
  now SEES that "contract_check" is already known, and won't repeat
  that tool call. This is "memory as context" in one sentence:
  memory isn't a separate database the brain queries — it IS the
  brain's input on every single turn.
""")

# ── C5: The full loop, running live ──────────────────────────────────
sep("C5. The Full Perception -> Reasoning -> Action Loop, Running Live", "-")
print("""  Now we run the ENTIRE loop end to end: brain decides, hands
  execute, memory updates, repeat — until the brain itself says
  FINISH. Watch how the brain's decision changes each iteration
  because memory (context) has grown.
""")

def run_agent_loop(goal: str, max_iterations: int = 6):
    memory = LoopMemory(goal=goal)
    print(f"  GOAL: {goal}\n")
    for i in range(1, max_iterations + 1):
        context = memory.as_context()
        decision = brain_decide_next_action(context)
        print(f"  --- Iteration {i} ---")
        print(f"    [BRAIN]  Thought: {decision['thought']}")
        if decision["action"] == "FINISH":
            print(f"    [BRAIN]  Decided to FINISH. Loop ends.")
            break
        print(f"    [BRAIN]  Action:  {decision['action']}")
        observation = hands_execute(decision["action"], decision["action_input"])
        print(f"    [HANDS]  Observation: {observation}")
        memory.update(decision["thought"], decision["action"], decision["action_input"], observation)
    else:
        print(f"    !! Hit max_iterations={max_iterations} without finishing — see C6.")
    print(f"\n  FINAL MEMORY: {memory.facts}")
    print(f"  TOTAL TRAJECTORY STEPS: {len(memory.trajectory)}")
    return memory

run_agent_loop("resolve billing discrepancy")

# ── C6: Why the loop needs a stop condition ───────────────────────────
sep("C6. Why the Loop Needs a STOP Condition", "-")
print("""  The loop above stopped cleanly because the brain eventually
  returned action="FINISH". But what if the brain's logic has a bug
  and NEVER returns FINISH? Watch what happens with a broken brain:
""")

def broken_brain_decide(context):
    # BUG: always asks to check the contract again, never finishes.
    return {"thought": "Let me check the contract terms.",
            "action": "check_contract_terms", "action_input": {}}

def run_broken_loop(goal: str, max_iterations: int = 4):
    memory = LoopMemory(goal=goal)
    for i in range(1, max_iterations + 1):
        decision = broken_brain_decide(memory.as_context())
        print(f"    Iteration {i}: action={decision['action']} (would repeat forever without max_iterations)")
        observation = hands_execute(decision["action"], decision["action_input"])
        memory.update(decision["thought"], decision["action"], decision["action_input"], observation)
    print(f"    STOPPED by max_iterations={max_iterations}, not by the agent's own judgement.")

run_broken_loop("resolve billing discrepancy")

print("""
  This is why every production agent loop has TWO stop conditions,
  never just one:
    1. The brain's own "FINISH" decision (the intended exit)
    2. A hard max_iterations / max_tool_calls ceiling (the safety
       net for when #1 fails — infinite loops, runaway API cost,
       or an agent stuck calling the same tool forever)

  You will see max_iterations as a required parameter in EVERY
  framework you touch next: LangChain AgentExecutor's
  max_iterations, LangGraph's recursion_limit, OpenAI Agents SDK's
  max_turns. Now you know exactly why it exists.
""")

sep("D16_3 COMPLETE")
print("""  Key takeaways:
  1. Perception+Cognition+Planning+Action collapse into ONE loop at
     runtime: Thought -> Action -> Observation, repeating.
  2. "LLM as the brain" = decides ONE next action per turn, given
     full context. It never executes anything directly.
  3. "Tools as hands" = pure execution, zero reasoning. Keeping
     reasoning and execution separate is what makes agents debuggable.
  4. "Memory as context" = memory isn't a side database — it's
     literally the input handed back to the brain every turn.
  5. Every real agent loop needs BOTH a soft stop (brain says
     FINISH) and a hard stop (max_iterations) — never just one.

  Next file: D16_4 — agent vs traditional software in production,
  Human-in-the-Loop checkpoints, and the two hands-on capstone
  projects for this module (Research Agent, Email-Draft Agent).
""")
