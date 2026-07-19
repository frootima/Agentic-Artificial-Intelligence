"""
D16_2_agent_building_blocks.py — Module 3 · Day 16
Core AI Agent Building Blocks: Perception, Cognition, Planning,
Action, Memory, Adaptability & Learning
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D16_2_agent_building_blocks.py

What this file demonstrates:
  B1. The six building blocks, defined and isolated
  B2. PERCEPTION — turning raw input into structured signal
  B3. COGNITION/REASONING — deciding what the input means
  B4. PLANNING — deciding the sequence of actions needed
  B5. ACTION — executing a tool call
  B6. MEMORY — carrying state across turns/steps
  B7. ADAPTABILITY & LEARNING — adjusting behaviour from feedback
  B8. Putting all six blocks together on one TechCorp ticket
"""

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D16 — THE SIX BUILDING BLOCKS OF AN AGENT")

# ── B1: Overview ──────────────────────────────────────────────────────
sep("B1. The Six Building Blocks — Defined and Isolated", "-")
print("""  Every agent, regardless of framework (LangGraph, OpenAI Agents SDK,
  CrewAI, AutoGen...), is built from the SAME six conceptual blocks.
  Frameworks just give you different syntax for wiring them together.

    1. PERCEPTION    What does the agent SEE? (raw input -> structured)
    2. COGNITION      What does the agent THINK? (reasoning over input)
    3. PLANNING        What STEPS will the agent take? (sequencing)
    4. ACTION          What does the agent DO? (tool execution)
    5. MEMORY          What does the agent REMEMBER? (state, history)
    6. ADAPTABILITY    How does the agent IMPROVE? (feedback -> change)

  We will isolate each block with a tiny runnable example, then in
  B8 wire all six together on one realistic TechCorp ticket so you
  see how they actually interact.
""")

# ── B2: PERCEPTION ───────────────────────────────────────────────────
sep("B2. PERCEPTION — Raw Input to Structured Signal", "-")
print("""  Perception is the agent's "senses". Raw input (text, a ticket,
  an API response, a sensor reading) is messy. Perception turns it
  into something the reasoning step can actually work with.

  For an LLM agent, perception usually means: parsing the input,
  pulling out entities, and noting what TYPE of input this is.
""")

def perceive(raw_input: str) -> dict:
    """Turn a raw support ticket string into structured signal."""
    signal = {
        "raw": raw_input,
        "has_billing_terms": any(w in raw_input.lower() for w in ["invoice", "rs.", "charge", "refund"]),
        "has_bug_terms": any(w in raw_input.lower() for w in ["crash", "error", "bug", "fails"]),
        "urgency_words": [w for w in ["urgent", "immediately", "asap", "critical"] if w in raw_input.lower()],
        "length_words": len(raw_input.split()),
    }
    return signal

raw_ticket = "URGENT: Invoice INV-4521 shows Rs.52,000 but contract says Rs.48,000. Please fix immediately."
perceived = perceive(raw_ticket)
print(f"  RAW INPUT: \"{raw_ticket}\"\n")
print("  PERCEIVED (structured):")
for k, v in perceived.items():
    if k != "raw":
        print(f"    {k}: {v}")
print("""
  Notice: perception did NOT decide what to do. It just made the
  input legible. That decision belongs to the NEXT block: cognition.
""")

# ── B3: COGNITION / REASONING ────────────────────────────────────────
sep("B3. COGNITION / REASONING — Deciding What the Input Means", "-")
print("""  Cognition is where the LLM (the "brain") interprets perceived
  signal and forms a judgement. In a real agent this is an LLM call
  with a reasoning prompt. We simulate the judgement here so the
  LOGIC is visible without needing an API key.
""")

def reason(perceived: dict) -> dict:
    """Form a judgement about what kind of problem this is."""
    judgement = {"category": [], "priority": "normal", "confidence": 0.0}
    if perceived["has_billing_terms"]:
        judgement["category"].append("billing")
    if perceived["has_bug_terms"]:
        judgement["category"].append("technical")
    if perceived["urgency_words"]:
        judgement["priority"] = "high"
    judgement["confidence"] = 0.92 if judgement["category"] else 0.40
    judgement["reasoning_trace"] = (
        f"Detected category signals {judgement['category']} and "
        f"urgency markers {perceived['urgency_words']!r} -> "
        f"priority={judgement['priority']}, confidence={judgement['confidence']}"
    )
    return judgement

judgement = reason(perceived)
print("  COGNITION OUTPUT (the agent's judgement):")
for k, v in judgement.items():
    print(f"    {k}: {v}")
print("""
  This is the "Thought" step in the classic ReAct pattern you'll
  build explicitly in D17 (Thought -> Action -> Observation).
""")

# ── B4: PLANNING ─────────────────────────────────────────────────────
sep("B4. PLANNING — Deciding the Sequence of Actions Needed", "-")
print("""  Planning turns a judgement into an ORDERED list of actions.
  This is where "how many steps" and "which tools, in what order"
  get decided — the part a fixed chain cannot do dynamically.
""")

def plan(judgement: dict) -> list:
    """Build a plan (ordered list of tool calls) from the judgement."""
    steps = []
    if "billing" in judgement["category"]:
        steps.append({"tool": "check_contract_terms", "reason": "billing category detected"})
        steps.append({"tool": "search_billing_system", "reason": "verify invoice against contract"})
    if "technical" in judgement["category"]:
        steps.append({"tool": "search_bug_tracker", "reason": "technical category detected"})
    if judgement["priority"] == "high":
        steps.append({"tool": "flag_for_priority_queue", "reason": "urgency markers present"})
    if judgement["confidence"] < 0.5:
        steps.append({"tool": "escalate_to_human", "reason": "low confidence in categorisation"})
    steps.append({"tool": "draft_customer_reply", "reason": "always produce a response draft"})
    return steps

plan_steps = plan(judgement)
print("  PLAN (sequence the agent decided to execute):")
for i, step in enumerate(plan_steps, 1):
    print(f"    {i}. {step['tool']:<28} <- because: {step['reason']}")
print("""
  Compare this to D16_1's chain example: there, the four steps were
  ALWAYS the same four steps. Here, the plan LENGTH and CONTENTS
  change based on what cognition found. That's planning's whole job.
""")

# ── B5: ACTION ───────────────────────────────────────────────────────
sep("B5. ACTION — Executing a Tool Call", "-")
print("""  Action is where intentions become real side effects: an API
  call, a database write, a search query. This block doesn't decide
  WHAT to do (that's planning) — it just DOES the thing reliably,
  and reports back what happened (the "Observation").
""")

def tool_check_contract_terms(_):
    return {"contract_amount": "Rs.48,000", "source": "Contract CT-2024-117"}

def tool_search_billing_system(_):
    return {"invoiced_amount": "Rs.52,000", "discrepancy": "Rs.4,000", "likely_cause": "tax miscalculation"}

def tool_search_bug_tracker(_):
    return {"existing_bug": None, "action": "no match — would create new ticket"}

def tool_flag_for_priority_queue(_):
    return {"queue": "priority", "sla_minutes": 30}

def tool_escalate_to_human(_):
    return {"escalated": True, "team": "Senior Support"}

def tool_draft_customer_reply(_):
    return {"draft": "Dear customer, we found a Rs.4,000 discrepancy due to a tax miscalculation..."}

TOOL_REGISTRY = {
    "check_contract_terms": tool_check_contract_terms,
    "search_billing_system": tool_search_billing_system,
    "search_bug_tracker": tool_search_bug_tracker,
    "flag_for_priority_queue": tool_flag_for_priority_queue,
    "escalate_to_human": tool_escalate_to_human,
    "draft_customer_reply": tool_draft_customer_reply,
}

def act(plan_steps: list) -> list:
    """Execute each planned tool call and collect observations."""
    observations = []
    for step in plan_steps:
        fn = TOOL_REGISTRY.get(step["tool"])
        result = fn(step) if fn else {"error": "unknown tool"}
        observations.append({"tool": step["tool"], "result": result})
    return observations

observations = act(plan_steps)
print("  OBSERVATIONS (what each action returned):")
for obs in observations:
    print(f"    {obs['tool']:<28} -> {obs['result']}")
print("""
  Each tool call's RESULT is fed back to cognition in a real agent
  loop — that's the "Observation" feeding the NEXT "Thought". We
  show that explicit loop wiring in D16_3.
""")

# ── B6: MEMORY ───────────────────────────────────────────────────────
sep("B6. MEMORY — Carrying State Across Turns and Steps", "-")
print("""  Without memory, every step of the loop starts from zero — the
  agent would re-discover the same facts and could loop forever.
  Memory is what lets the agent say "I already checked the contract,
  no need to check it again."

  Three memory scopes you'll use constantly:
    SHORT-TERM (working memory) — facts gathered DURING this one task
    LONG-TERM (persistent memory) — facts that survive across tasks
                                     (you built this with vector
                                     memory in D9_3)
    EPISODIC (trajectory memory) — the full history of thoughts/
                                     actions/observations for this run
""")

class AgentMemory:
    """Minimal working memory for a single agent run."""
    def __init__(self):
        self.facts = {}
        self.trajectory = []

    def remember_fact(self, key, value):
        self.facts[key] = value

    def already_knows(self, key):
        return key in self.facts

    def log_step(self, step_type, content):
        self.trajectory.append({"type": step_type, "content": content})

memory = AgentMemory()
memory.log_step("perception", perceived)
memory.log_step("cognition", judgement)
for obs in observations:
    memory.remember_fact(obs["tool"], obs["result"])
    memory.log_step("action", obs)

print(f"  Facts remembered this run: {list(memory.facts.keys())}")
print(f"  Trajectory length: {len(memory.trajectory)} logged steps")
print(f"  Already knows 'check_contract_terms'? {memory.already_knows('check_contract_terms')}")
print("""
  If the agent's plan tried to call check_contract_terms() AGAIN,
  a well-built agent checks memory first and skips the redundant
  call. This is one of the most common production bugs: agents
  that re-call the same tool in a loop because memory isn't checked.
""")

# ── B7: ADAPTABILITY & LEARNING ─────────────────────────────────────
sep("B7. ADAPTABILITY & LEARNING — Adjusting Behaviour From Feedback", "-")
print("""  This is the block most teams skip, and the one interviewers
  probe hardest. It is NOT about retraining the model. In agentic
  systems, "learning" almost always means one of:

    1. REFLECTION        Agent critiques its own output and retries
                          (you'll build this explicitly in D17 —
                          the Reflection design pattern)
    2. FEEDBACK MEMORY    Storing "this approach failed before" so
                          future runs avoid the same mistake
    3. PROMPT/POLICY UPDATE  A human (or automated eval pipeline)
                          adjusts the system prompt or tool
                          descriptions based on observed failures

  Here's a tiny example of feedback memory in action:
""")

class AdaptiveAgent:
    def __init__(self):
        self.failed_strategies = set()

    def try_strategy(self, strategy: str, succeeded: bool):
        if not succeeded:
            self.failed_strategies.add(strategy)
            print(f"    Strategy '{strategy}' FAILED -> remembered, will avoid next time")
        else:
            print(f"    Strategy '{strategy}' SUCCEEDED")

    def choose_strategy(self, candidates: list) -> str:
        viable = [c for c in candidates if c not in self.failed_strategies]
        chosen = viable[0] if viable else candidates[0]
        print(f"    Candidates: {candidates} | Avoiding: {self.failed_strategies} | Chosen: {chosen}")
        return chosen

adaptive = AdaptiveAgent()
print("  RUN 1:")
s1 = adaptive.choose_strategy(["query_sql_directly", "use_search_tool", "ask_human"])
adaptive.try_strategy(s1, succeeded=False)
print("\n  RUN 2 (same task type, agent remembers RUN 1's failure):")
s2 = adaptive.choose_strategy(["query_sql_directly", "use_search_tool", "ask_human"])
adaptive.try_strategy(s2, succeeded=True)
print("""
  This is the entire idea behind "adaptability" in agentic systems:
  not retraining weights, but maintaining a feedback memory that
  changes future DECISIONS. This is cheap, fast, and is what most
  production agentic systems actually do.
""")

# ── B8: All six blocks together ─────────────────────────────────────
sep("B8. All Six Blocks Together — One TechCorp Ticket, End to End", "-")
print("""  Here is the full pipeline you just built, block by block,
  run as one continuous flow on a fresh ticket:
""")

def run_full_agent_blocks(raw_input: str):
    print(f"  INPUT: \"{raw_input}\"\n")
    p = perceive(raw_input)
    print(f"  [1 PERCEPTION]   has_billing={p['has_billing_terms']} has_bug={p['has_bug_terms']} urgency={p['urgency_words']}")
    j = reason(p)
    print(f"  [2 COGNITION]    category={j['category']} priority={j['priority']} confidence={j['confidence']}")
    pl = plan(j)
    print(f"  [3 PLANNING]     {len(pl)} steps planned: {[s['tool'] for s in pl]}")
    obs = act(pl)
    print(f"  [4 ACTION]       {len(obs)} tools executed")
    m = AgentMemory()
    for o in obs:
        m.remember_fact(o["tool"], o["result"])
    print(f"  [5 MEMORY]       {len(m.facts)} facts stored for this run")
    print(f"  [6 ADAPTABILITY] would log outcome (success/fail) for next time this category appears")
    return obs

run_full_agent_blocks("App crashes every time I upload a file over 10MB. This is blocking my whole team.")

sep("D16_2 COMPLETE")
print("""  Key takeaways:
  1. Every agent = Perception + Cognition + Planning + Action +
     Memory + Adaptability. Frameworks just wire these differently.
  2. Perception structures input. Cognition judges it. Planning
     sequences actions. Action executes. Memory persists state.
     Adaptability changes future decisions based on outcomes.
  3. "Learning" in agentic AI usually means feedback memory or
     reflection — NOT retraining the model.
  4. A common production bug: agents that don't check memory before
     re-calling a tool, causing redundant work or infinite loops.

  Next file: D16_3 — the Perception -> Reasoning -> Action LOOP,
  and why "LLM as the brain, tools as hands, memory as context" is
  the mental model interviewers expect you to use.
""")
