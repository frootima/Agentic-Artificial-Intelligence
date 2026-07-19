"""
D19_1_openai_agents_sdk.py — Module 3 · Day 19 · File 1 of 5
OpenAI Agents SDK: Agents, Runner, Tool Registration, Streaming
TechCorp India | Skillvane | Agentic AI Engineering

THIS FILE REQUIRES:
  pip install openai-agents python-dotenv
  OPENAI_API_KEY in .env

WHAT THIS FILE DEMONSTRATES:
  A1. The OpenAI Agents SDK mental model vs D18's AgentExecutor
  A2. Defining a real Agent with instructions + tools
  A3. Tool registration — @function_tool decorator (like @tool but SDK-native)
  A4. Runner.run() — the SDK's execution loop
  A5. Streaming — real token-by-token output as the agent reasons
  A6. Side-by-side: AgentExecutor vs Agents SDK — when to use which

RUN: python D19_1_openai_agents_sdk.py
"""
import os, sys, json, re
from pathlib import Path

def fail(msg):
    print(f"\n  X SETUP REQUIRED\n  {msg}\n"); sys.exit(1)

def sep(t, ch="=", w=66): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.\n  Run: pip install python-dotenv")

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env"); break

if not os.environ.get("OPENAI_API_KEY"):
    fail("OPENAI_API_KEY not found.\n  Add to .env: OPENAI_API_KEY=sk-...\n"
         "  This file makes real OpenAI Agents SDK calls — no offline mode.")

try:
    from agents import Agent, Runner, function_tool, trace
    from agents.exceptions import MaxTurnsExceeded, InputGuardrailTripwireTriggered
except ImportError as e:
    fail(f"openai-agents not installed: {e}\n"
         "  Run: pip install openai-agents\n"
         "  This is Anthropic's/OpenAI's Agents SDK — separate from langchain.\n"
         "  Docs: https://openai.github.io/openai-agents-python/")

import asyncio

sep("D19 — OPENAI AGENTS SDK (real SDK calls)")

# ── A1: Mental model comparison ──────────────────────────────────────────
sep("A1. OpenAI Agents SDK vs LangChain AgentExecutor — Mental Model", "-")
print("""  D18_1 built agents with LangChain AgentExecutor:
    - create_react_agent(llm, tools, prompt) → runner
    - Explicit ReAct prompt template you manage
    - Synchronous .invoke()
    - Great for: complex graph integration, existing LangChain pipelines

  D19 uses the OpenAI Agents SDK:
    - Agent(name, instructions, tools) — instructions ARE the system prompt
    - The SDK manages the ReAct loop internally (no explicit prompt template)
    - Async-native: Runner.run() is an async method
    - Built-in tracing, guardrails, handoffs as first-class concepts
    - Great for: multi-agent handoffs, streaming, production observability

  IMPORTANT: same underlying GPT model, same tool-calling mechanics.
  The SDK is a HIGHER-LEVEL abstraction that manages more for you.
  Pick AgentExecutor when you need LangGraph integration.
  Pick OpenAI Agents SDK when you need handoffs + built-in tracing.
""")

# ── A2: Define a real Agent ───────────────────────────────────────────────
sep("A2. Defining a Real Agent with Instructions + Tools", "-")

@function_tool
def check_contract_amount(contract_id: str) -> str:
    """Look up the agreed contract amount for a given contract ID.
    Use this when a support ticket mentions a billing discrepancy."""
    contracts = {"CT-2024-117": 48000, "CT-2024-118": 75000, "CT-2024-119": 32000}
    amount = contracts.get(contract_id)
    return f"Contract {contract_id}: Rs.{amount}" if amount else f"Contract {contract_id} not found."

@function_tool
def check_invoice_amount(invoice_id: str) -> str:
    """Look up the actual invoiced amount for a given invoice ID.
    Use this to compare against the contract amount."""
    invoices = {"INV-4521": 52000, "INV-4522": 75000, "INV-4523": 38000}
    amount = invoices.get(invoice_id)
    return f"Invoice {invoice_id}: Rs.{amount}" if amount else f"Invoice {invoice_id} not found."

@function_tool
def escalate_to_finance(ticket_id: str, discrepancy_amount: int, reason: str) -> str:
    """Escalate a billing discrepancy to the Finance team.
    Use this when discrepancy exceeds Rs.5,000."""
    return (f"ESCALATED: Ticket {ticket_id} sent to Finance. "
            f"Discrepancy: Rs.{discrepancy_amount}. Reason: {reason}. "
            f"Finance team will respond within 24 hours.")

billing_agent = Agent(
    name="TechCorp Billing Support Agent",
    instructions="""You are TechCorp India's billing support specialist.
    Your job is to investigate billing discrepancies by:
    1. Looking up the contract amount using check_contract_amount
    2. Looking up the invoiced amount using check_invoice_amount
    3. Computing the discrepancy
    4. If discrepancy > Rs.5,000, escalate using escalate_to_finance
    5. Always give the customer a clear, professional explanation

    Be precise with numbers. Always verify both amounts before concluding.""",
    model="gpt-4o-mini",
    tools=[check_contract_amount, check_invoice_amount, escalate_to_finance],
)
print(f"  Agent created: '{billing_agent.name}'")
print(f"  Model: {billing_agent.model}")
print(f"  Tools: {[t.name for t in billing_agent.tools]}")

# ── A3: Tool registration — what @function_tool does ───────────────────
sep("A3. @function_tool — SDK-Native Tool Registration", "-")
print("""  @function_tool wraps a Python function identically to D18's @tool,
  but registers it in the OpenAI Agents SDK's tool registry.
  Key differences from LangChain's @tool:

    LangChain @tool     → returns a StructuredTool, used by AgentExecutor
    @function_tool      → returns an agents.FunctionTool, used by Runner

  The DOCSTRING is still the description the LLM reads to decide when
  to call the tool — same lesson from D18_1 A2 applies here.
""")
for t in billing_agent.tools:
    print(f"  tool: {t.name}")
    if hasattr(t, 'description'):
        print(f"    description: {t.description[:80]}")

# ── A4: Runner.run() ─────────────────────────────────────────────────────
sep("A4. Runner.run() — The SDK's Execution Loop (LIVE)", "-")
print("""  Runner.run() takes an agent and a user message and runs the full
  tool-calling loop until the agent reaches a final answer.
  EXPECTED: should call check_contract_amount + check_invoice_amount,
  find a Rs.4,000 discrepancy, and since it's < Rs.5,000 it should
  NOT escalate — just explain the discrepancy professionally.
""")

async def run_agent_demo():
    result = await Runner.run(
        billing_agent,
        "My invoice INV-4521 looks wrong. My contract is CT-2024-117. "
        "Can you check and explain the discrepancy?"
    )
    print(f"  FINAL ANSWER:\n  {result.final_output}")
    return result

result = asyncio.run(run_agent_demo())

# ── A5: Streaming ────────────────────────────────────────────────────────
sep("A5. Streaming — Real Token-by-Token Output as the Agent Reasons", "-")
print("""  Runner.run_streamed() returns a stream of events — text deltas,
  tool calls, tool results — as they happen. This is what powers
  the "thinking out loud" UX in production chat interfaces.
  Watch the output appear incrementally below:
""")

async def run_streamed_demo():
    print("  [STREAMING] ", end="", flush=True)
    async with Runner.run_streamed(
        billing_agent,
        "Check invoice INV-4522 against contract CT-2024-118 and tell me if amounts match."
    ) as stream:
        async for event in stream.text_deltas():
            print(event, end="", flush=True)
    print("\n")
    print(f"  Stream complete.")

asyncio.run(run_streamed_demo())

# ── A6: Side-by-side comparison ──────────────────────────────────────────
sep("A6. AgentExecutor vs OpenAI Agents SDK — When to Use Which", "-")
print("""  +------------------------+---------------------------+-------------------------+
  | Dimension               | LangChain AgentExecutor   | OpenAI Agents SDK        |
  +------------------------+---------------------------+-------------------------+
  | Loop control            | Explicit ReAct prompt     | Managed internally       |
  | Async                   | Sync (.invoke)            | Async-native             |
  | Streaming               | Via callbacks             | Built-in .text_deltas()  |
  | Multi-agent handoffs    | Manual graph edges        | Built-in Handoff class   |
  | Guardrails              | Manual try/except         | Built-in InputGuardrail  |
  | Tracing                 | LangSmith integration     | Built-in trace() context |
  | LangGraph integration   | Native                    | Needs wrapper            |
  | Best for                | Graph workflows + RAG     | Handoffs + production    |
  +------------------------+---------------------------+-------------------------+

  D19_2 shows the SDK feature AgentExecutor CANNOT do natively: Handoffs.
""")

sep("D19_1 COMPLETE — real OpenAI Agents SDK, real tool calls, real streaming")
print("""  Key takeaways:
  1. Agent(name, instructions, tools) replaces create_react_agent() —
     instructions is both the system prompt AND the behaviour spec.
  2. @function_tool is @tool's SDK-native equivalent — same docstring-
     as-description principle from D18_1 A2.
  3. Runner.run() manages the loop; Runner.run_streamed() adds streaming.
  4. The SDK is async-native — always await or asyncio.run().
  5. Pick AgentExecutor for LangGraph workflows; pick Agents SDK for
     multi-agent handoffs and built-in production tracing.

  Next: D19_2 — Handoffs: routing between specialised agents with
  a real SQLite database as a live tool.
""")
