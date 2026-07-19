"""
D19_4_context_engineering_reliability.py — Module 3 · Day 19 · File 4 of 5
Context Engineering + Agent Reliability: System Prompt Design,
max_turns, Fallback Strategies, Safe Termination
TechCorp India | Skillvane | Agentic AI Engineering

THIS FILE REQUIRES:
  pip install openai-agents python-dotenv
  OPENAI_API_KEY in .env

WHAT THIS FILE DEMONSTRATES:
  D1. Context engineering — why instructions ARE the agent's brain
  D2. System prompt anatomy: role, constraints, output format, examples
  D3. max_turns — the SDK's hard stop, compared to D18's max_iterations
  D4. Fallback strategies — what happens when the agent can't succeed
  D5. Safe termination — detecting loops, cost runaway, stuck agents
  D6. A/B prompt comparison — measuring prompt quality with real runs
  D7. Context window management — trimming history for long conversations

RUN: python D19_4_context_engineering_reliability.py
"""
import os, sys, json, asyncio, time
from pathlib import Path

def fail(msg):
    print(f"\n  X SETUP REQUIRED\n  {msg}\n"); sys.exit(1)

def sep(t, ch="=", w=66): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.")

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env"); break

if not os.environ.get("OPENAI_API_KEY"):
    fail("OPENAI_API_KEY not found.\n  Add to .env: OPENAI_API_KEY=sk-...")

try:
    from agents import Agent, Runner, function_tool, trace
    from agents.exceptions import MaxTurnsExceeded
except ImportError as e:
    fail(f"openai-agents not installed: {e}\n  Run: pip install openai-agents")

sep("D19 — CONTEXT ENGINEERING + AGENT RELIABILITY")

# ── D1: Why instructions are the agent's brain ────────────────────────────
sep("D1. Context Engineering — Instructions ARE the Agent's Brain", "-")
print("""  In D18_1, you passed a ReAct PROMPT TEMPLATE to create_react_agent().
  In the OpenAI Agents SDK, that template is gone — the instructions
  field IS both the system prompt AND the behaviour spec.

  This makes instructions the highest-leverage thing you write.
  A vague instruction produces a vague, inconsistent agent.
  A precise, structured instruction produces a reliable one.

  Context engineering is the discipline of writing instructions that:
    - Define WHO the agent is (role + company context)
    - Define WHAT it can and cannot do (explicit constraints)
    - Define HOW to respond (output format, tone, citation rules)
    - Give EXAMPLES of correct behaviour (few-shot in instructions)
    - Define WHEN to stop and ask vs when to proceed (decision rules)
""")

# ── D2: System prompt anatomy ─────────────────────────────────────────────
sep("D2. System Prompt Anatomy — Five Layers", "-")

WEAK_INSTRUCTIONS = "You are an HR assistant. Answer HR questions."

STRONG_INSTRUCTIONS = """# Role
You are TechCorp India's HR Policy Assistant — an authoritative, precise,
and empathetic support agent for TechCorp employees across all offices.

# What you CAN do
- Answer questions about leave policies, benefits, payroll, onboarding,
  offboarding, performance management, and HR procedures at TechCorp
- Quote exact policy numbers and dates from your tools
- Recommend contacting specific HR teams when needed

# What you CANNOT do
- Share individual employee data (salary, PII, appraisal scores)
- Make legal or tax recommendations
- Commit to policy exceptions without HR Manager approval
- Answer questions unrelated to TechCorp HR

# Output format
1. One-sentence direct answer to the question
2. Supporting detail with exact numbers/dates where applicable
3. If action is needed: exact next step for the employee
4. Source: always end with "Source: TechCorp HR Policy 2024, Section X"

# Examples
Q: How many sick days do I get?
A: You receive 12 sick days per calendar year.
   Unused sick leave (up to 5 days) can be carried forward to the next year.
   To apply: raise a leave request in the HR portal at least 1 hour before absence.
   Source: TechCorp HR Policy 2024, Section 4.2

# Decision rules
- If you don't know: say "I don't have this information — please contact hr@techcorp.in"
- If the question has exceptions: answer the general rule, note that exceptions exist
- If you need to use a tool: always use it; never guess facts the tool can provide"""

print("  WEAK instruction (14 words):")
print(f"    '{WEAK_INSTRUCTIONS}'")
print("\n  STRONG instruction (200+ words, 5 layers):")
print(f"    Role: defined | Scope: explicit | Format: specified | Examples: included | Rules: clear")

# ── D3: max_turns — hard stop ────────────────────────────────────────────
sep("D3. max_turns — The SDK's Hard Stop", "-")
print("""  max_turns in the OpenAI Agents SDK is exactly D18's max_iterations:
  a HARD ceiling on how many reasoning+tool cycles the agent can run.

  SDK default: 10 turns
  D18 AgentExecutor default: max_iterations=6

  What counts as a "turn": one LLM call + its tool calls + results.

  BEST PRACTICE: set max_turns intentionally, not via the default.
  For a billing lookup: 3-4 turns is enough (read contract, read invoice,
  compute discrepancy, reply). Setting max_turns=10 lets cost runaway.
  Setting max_turns=2 risks incomplete answers.
""")

@function_tool
def lookup_policy(topic: str) -> str:
    """Look up an HR policy topic."""
    policies = {
        "sick leave": "12 days/year, 5 days carry-forward allowed.",
        "annual leave": "18 days/year, pro-rated for joiners.",
        "wfh": "Up to 3 days/week with manager approval, 6+ months tenure.",
    }
    for k, v in policies.items():
        if k in topic.lower():
            return f"Policy for {topic}: {v}"
    return f"No policy found for '{topic}'. Contact HR."

weak_agent = Agent(
    name="WeakHRAgent",
    model="gpt-4o-mini",
    instructions=WEAK_INSTRUCTIONS,
    tools=[lookup_policy],
)

strong_agent = Agent(
    name="StrongHRAgent",
    model="gpt-4o-mini",
    instructions=STRONG_INSTRUCTIONS,
    tools=[lookup_policy],
)

# ── D4: Fallback strategies ───────────────────────────────────────────────
sep("D4. Fallback Strategies — When the Agent Can't Succeed", "-")
print("""  Three levels of fallback, in order of severity:

  LEVEL 1 — Graceful degradation within the agent
    Tool fails → agent uses whatever context it has + signals uncertainty
    Implement: tool functions return error strings, not exceptions

  LEVEL 2 — Fallback agent
    Main agent hits max_turns or produces a low-quality answer
    Implement: run a simpler, cheaper fallback agent on the same query

  LEVEL 3 — Human escalation
    Neither agent can handle it
    Implement: return a structured escalation object to the caller
    (same as D16_4's needs_human_approval() pattern, applied at the
    SDK level instead of inside the ReAct loop)
""")

async def run_with_fallback(query: str, primary_agent: Agent,
                              fallback_agent: Agent, max_turns: int = 3) -> dict:
    """Production-grade agent call with two-level fallback."""
    result_info = {"query": query, "path": None, "answer": None, "elapsed_s": 0}
    t0 = time.time()

    # Try primary agent
    try:
        result = await Runner.run(primary_agent, query, max_turns=max_turns)
        result_info.update(path="primary", answer=result.final_output)
    except MaxTurnsExceeded:
        print(f"  Primary agent hit max_turns={max_turns} — falling back...")
        try:
            result = await Runner.run(fallback_agent, query, max_turns=max_turns)
            result_info.update(path="fallback", answer=result.final_output)
        except Exception as e:
            # Level 3: human escalation
            result_info.update(
                path="escalated",
                answer=f"ESCALATE: Unable to resolve automatically. Query: {query}"
            )
    except Exception as e:
        result_info.update(path="error", answer=f"Error: {e}")

    result_info["elapsed_s"] = round(time.time() - t0, 2)
    return result_info

# ── D5: Safe termination ─────────────────────────────────────────────────
sep("D5. Safe Termination — Detecting Loops and Cost Runaway", "-")
print("""  A well-engineered agent needs a circuit breaker that detects
  when it's making no forward progress:

  Loop detection: if the last N tool calls are identical → stop
  Cost ceiling:   if estimated cost exceeds a threshold → stop
  Repetition:     if final_output contains the same phrase 3+ times → retry

  The SDK's max_turns handles the simplest case (too many turns).
  For production, wrap Runner.run() with a cost monitor.
""")

class CostMonitor:
    """Simple per-query cost tracker. Assumes ~$0.15/$0.60 per 1M tokens for gpt-4o-mini."""
    INPUT_COST_PER_1K  = 0.00015   # USD
    OUTPUT_COST_PER_1K = 0.0006    # USD

    def __init__(self, max_cost_usd: float = 0.05):
        self.max_cost = max_cost_usd
        self.total_cost = 0.0
        self.calls = 0

    def record(self, input_tokens: int, output_tokens: int):
        cost = (input_tokens/1000 * self.INPUT_COST_PER_1K +
                output_tokens/1000 * self.OUTPUT_COST_PER_1K)
        self.total_cost += cost
        self.calls += 1
        if self.total_cost > self.max_cost:
            raise RuntimeError(
                f"COST CEILING HIT: ${self.total_cost:.4f} > ${self.max_cost} "
                f"after {self.calls} calls. Stopping to prevent runaway spend."
            )

monitor = CostMonitor(max_cost_usd=0.05)
print(f"  CostMonitor configured: max=${monitor.max_cost} per query")
print(f"  gpt-4o-mini rate: ${monitor.INPUT_COST_PER_1K}/1K input, ${monitor.OUTPUT_COST_PER_1K}/1K output")

# ── D6: A/B prompt comparison ─────────────────────────────────────────────
sep("D6. A/B Prompt Comparison — Measuring Quality with Real Runs", "-")
print("""  Same concept as D13_5's prompt A/B comparison on a dataset,
  now applied live to the SDK's Agent.instructions field.
  EXPECTED: the strong agent should give a more precise answer
  with policy citations; the weak agent gives a vaguer response.
""")

async def run_ab_comparison():
    query = "How many days of sick leave do I have and can I carry any forward?"
    print(f"  Query: \"{query}\"\n")

    # Run both in sequence
    t0 = time.time()
    result_weak = await Runner.run(weak_agent, query, max_turns=4)
    t_weak = round(time.time() - t0, 2)

    t0 = time.time()
    result_strong = await Runner.run(strong_agent, query, max_turns=4)
    t_strong = round(time.time() - t0, 2)

    print(f"  WEAK agent ({t_weak}s):")
    print(f"    {result_weak.final_output}\n")
    print(f"  STRONG agent ({t_strong}s):")
    print(f"    {result_strong.final_output}\n")

    # Simple quality heuristics
    strong_out = result_strong.final_output
    weak_out   = result_weak.final_output
    metrics = {
        "weak_has_numbers":    any(c.isdigit() for c in weak_out),
        "strong_has_numbers":  any(c.isdigit() for c in strong_out),
        "strong_has_source":   "Source:" in strong_out or "Policy" in strong_out,
        "strong_longer":       len(strong_out) > len(weak_out),
    }
    print(f"  Quality metrics: {metrics}")
    return metrics

asyncio.run(run_ab_comparison())

# ── D7: Context window management ─────────────────────────────────────────
sep("D7. Context Window Management for Long Conversations", "-")
print("""  Every message in a conversation history consumes tokens. For a
  GPT-4o-mini context window of ~128K tokens, a 50-turn chat of
  long HR policy answers can fill 30-40K tokens — expensive and slow.

  Three strategies the SDK supports:

  STRATEGY 1: max_turns (already covered in D3)
    Hard ceiling per runner call. Simplest.

  STRATEGY 2: Conversation summarisation
    After N turns, replace the full history with a summary generated
    by a cheap model. Feed the summary + new question to the next run.
    Keeps cost linear instead of quadratic with conversation length.

  STRATEGY 3: Relevant-history retrieval (RAG over history)
    Embed all past turns; retrieve only the most relevant N turns
    for the current question. Combines Module 2's RAG patterns with
    the agentic conversation loop — the full advanced RAG capstone
    pattern, applied to conversation history.
""")

def summarise_history(turns: list) -> str:
    """Strategy 2: collapse old turns into a summary string."""
    if len(turns) <= 4:
        return ""  # short enough, no summarisation needed
    old_turns = turns[:-4]
    summary_lines = [f"Q: {t['q'][:50]} → A: {t['a'][:80]}" for t in old_turns]
    return "PREVIOUS CONVERSATION SUMMARY:\n" + "\n".join(summary_lines) + "\n\n"

sample_history = [
    {"q": "How many sick days do I get?", "a": "12 days/year per TechCorp policy."},
    {"q": "Can I carry them forward?", "a": "Yes, up to 5 days to the next year."},
    {"q": "What about annual leave?", "a": "18 days per year, pro-rated for joiners."},
    {"q": "Do I need manager approval for annual leave?", "a": "Yes, request via HR portal."},
    {"q": "What's the WFH policy?", "a": "3 days/week, 6+ months tenure required."},
]

summary = summarise_history(sample_history)
print(f"  {len(sample_history)} turns → summarised to {len(summary)} chars for the next run")
print(f"  Summary preview: {summary[:200]}...")

sep("D19_4 COMPLETE — context engineering + reliability patterns")
print("""  Key takeaways:
  1. Instructions are the highest-leverage thing you write for an SDK
     agent — 5 layers: role, scope, format, examples, decision rules.
  2. max_turns is D18's max_iterations, SDK-flavoured: set it
     intentionally for each agent's expected tool-call depth.
  3. Two-level fallback (primary → fallback → escalate) matches D16_4's
     tiered HITL philosophy, now at the SDK orchestration level.
  4. CostMonitor + loop detection are the production safety nets that
     keep a runaway agent from burning your API budget overnight.
  5. A/B prompt comparison on real runs turns "I think this is better"
     into a measured quality signal — same discipline as D13_5.

  Next: D19_5 — The Full Capstone: Research + Email Draft Agent
  combining OpenAI Agents SDK + LangGraph HITL + SQLite DB +
  Tavily search + LangSmith tracing + streaming + guardrails.
""")
