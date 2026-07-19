"""
D18_1_langchain_agentexecutor.py — Module 3 · Day 18 · File 1 of 5
ReAct Agents with LangChain AgentExecutor
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D18_1_langchain_agentexecutor.py
INSTALL: pip install langchain langchain-openai langchain-core python-dotenv

What this file demonstrates:
  A1. From hand-built loop (D16/D17) to AgentExecutor — what's the same, what's automated
  A2. @tool — turning a Python function into something the agent can call
  A3. create_react_agent() — wiring the LLM + tools + prompt into an agent
  A4. AgentExecutor — running the loop, with verbose=True showing the ReAct trace
  A5. max_iterations, early_stopping_method — the framework's safety net, by name
  A6. Reading an AgentExecutor trace like the one you'll see in interviews
"""
import os
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

API_KEY = os.environ.get("OPENAI_API_KEY", "")

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D18 — LANGCHAIN AGENTEXECUTOR")

# ── A1: From hand-built loop to AgentExecutor ───────────────────────
sep("A1. From Hand-Built Loop (D16/D17) to AgentExecutor", "-")
print("""  In D16_3 and D17_2 you wrote, by hand:
    - a brain function deciding ONE next action
    - a hands function executing tools
    - a memory object tracking facts + trajectory
    - a while-loop wiring them together with a max_iterations cap

  LangChain's AgentExecutor automates exactly that wiring. Here's
  the direct mapping so nothing here feels like new magic:

  ┌─────────────────────────┬──────────────────────────────────────┐
  │ What you built by hand   │ LangChain's name for it                │
  ├─────────────────────────┼──────────────────────────────────────┤
  │ brain_decide_next_action │ The LLM + the ReAct prompt template     │
  │ TOOL_REGISTRY             │ A list of @tool-decorated functions     │
  │ hands_execute()           │ AgentExecutor calling the chosen tool   │
  │ AgentMemory.trajectory    │ intermediate_steps                      │
  │ max_iterations (your loop)│ max_iterations (an AgentExecutor param) │
  │ "FINISH" action            │ AgentFinish (an internal LangChain type)│
  └─────────────────────────┴──────────────────────────────────────┘

  Nothing conceptually new is happening. What's new is less code.
""")

# ── A2: @tool — turning a function into something the agent can call ──
sep("A2. @tool — Turning a Python Function Into an Agent Tool", "-")
print("""  The @tool decorator wraps a plain function, automatically reading
  its docstring as the tool's DESCRIPTION — the text the LLM reads
  to decide whether and when to call it. This docstring is doing
  real work; treat it like a tiny prompt, not a comment.
""")

try:
    from langchain_core.tools import tool
except ImportError:
    print("  NOTE: langchain-core not installed — using a minimal @tool shim")
    print("  so this file still runs. Install with:")
    print("  pip install langchain langchain-openai langchain-core python-dotenv\n")

    class _ShimTool:
        """Minimal stand-in for langchain_core.tools.tool when the
        real package isn't installed, so this file still teaches the
        CONCEPT even without the dependency present."""
        def __init__(self, fn):
            self.func = fn
            self.name = fn.__name__
            self.description = fn.__doc__ or ""
            self.args = {"input": {"type": "string"}}

        def invoke(self, x):
            return self.func(x)

    def tool(fn):
        return _ShimTool(fn)

@tool
def check_contract_terms(employee_or_contract_id: str) -> str:
    """Look up the contract amount for a given contract ID.
    Use this when a ticket mentions an invoice or billing discrepancy
    and you need the AGREED amount before comparing against billing."""
    contracts = {"CT-2024-117": 48000}
    amount = contracts.get(employee_or_contract_id, contracts["CT-2024-117"])
    return f"Contract amount: Rs.{amount}"

@tool
def search_billing_system(invoice_id: str) -> str:
    """Look up the actual invoiced amount for a given invoice ID.
    Use this after check_contract_terms to compare agreed vs invoiced."""
    invoices = {"INV-4521": 52000}
    amount = invoices.get(invoice_id, invoices["INV-4521"])
    return f"Invoiced amount: Rs.{amount}"

@tool
def search_bug_tracker(description: str) -> str:
    """Search the bug tracker for an existing bug matching this
    description. Use this when a ticket mentions a crash or error."""
    if "upload" in description.lower():
        return "Found BUG-881: known issue, fix in progress."
    return "No matching bug found."

TOOLS = [check_contract_terms, search_billing_system, search_bug_tracker]
print(f"  Defined {len(TOOLS)} tools: {[t.name for t in TOOLS]}")
print(f"\n  Tool object inspection (what the LLM actually sees):")
print(f"    name: {check_contract_terms.name}")
print(f"    description: {check_contract_terms.description.strip()}")
print(f"    args schema: {check_contract_terms.args}")
print("""
  Compare to D17_4's manual TOOL_SCHEMAS dict — @tool generates
  that schema automatically from the function signature and
  docstring instead of you writing it by hand.
""")

# ── A3: create_react_agent() ─────────────────────────────────────────
sep("A3. create_react_agent() — Wiring LLM + Tools + Prompt", "-")
print("""  create_react_agent() takes an LLM, a tool list, and a PROMPT
  TEMPLATE, and returns a Runnable that knows how to produce ReAct-
  style Thought/Action/Action Input output. The prompt template is
  where the canonical ReAct format from D17_2 actually gets specified
  — LangChain doesn't invent new behaviour, it provides the scaffold.
""")

REACT_PROMPT_TEMPLATE = """Answer the following question as best you can.
You have access to the following tools:

{tools}

Use the following format:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final answer to the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""

print("  REACT_PROMPT_TEMPLATE (the actual scaffold create_react_agent uses):")
for line in REACT_PROMPT_TEMPLATE.split("\n")[:8]:
    print(f"    {line}")
print("    ...")
print("""
  Notice this is EXACTLY the trace format from D17_2's slide —
  LangChain didn't invent ReAct, it operationalised the published
  pattern into a reusable prompt template plus a parser for the
  model's structured output.
""")

agent_runnable = None
if API_KEY:
    try:
        from langchain_openai import ChatOpenAI
        from langchain.agents import create_react_agent
        from langchain_core.prompts import PromptTemplate

        llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
        prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)
        agent_runnable = create_react_agent(llm, TOOLS, prompt)
        print("  create_react_agent() succeeded — agent_runnable is ready.")
    except Exception as e:
        print(f"  create_react_agent() unavailable in this environment: {e}")
else:
    print("  No OPENAI_API_KEY found — skipping live agent creation.")
    print("  (Set OPENAI_API_KEY in .env to run this section live.)")

# ── A4: AgentExecutor — running the loop ──────────────────────────────
sep("A4. AgentExecutor — Running the Loop, With a Visible Trace", "-")
print("""  AgentExecutor takes the agent_runnable plus the same tool list and
  runs the actual Thought->Action->Observation loop until AgentFinish.
  verbose=True prints every step — this is the trace you'll be reading
  constantly from here forward.
""")

if agent_runnable is not None:
    try:
        from langchain.agents import AgentExecutor

        executor = AgentExecutor(
            agent=agent_runnable,
            tools=TOOLS,
            verbose=True,
            max_iterations=6,
            early_stopping_method="generate",
        )
        result = executor.invoke({
            "input": "Invoice INV-4521 looks wrong, contract CT-2024-117 says a different amount. What's the discrepancy?"
        })
        print(f"\n  FINAL OUTPUT: {result['output']}")
    except Exception as e:
        print(f"  AgentExecutor run failed/unavailable: {e}")
else:
    print("  SIMULATED TRACE (showing the shape you'd see live):\n")
    simulated_trace = """  > Entering new AgentExecutor chain...
  Thought: I need the contract amount first.
  Action: check_contract_terms
  Action Input: CT-2024-117
  Observation: Contract amount: Rs.48000
  Thought: Now I need the invoiced amount.
  Action: search_billing_system
  Action Input: INV-4521
  Observation: Invoiced amount: Rs.52000
  Thought: I now know the final answer.
  Final Answer: There is a Rs.4,000 discrepancy — contract says
  Rs.48,000, invoice shows Rs.52,000.

  > Finished chain."""
    print(simulated_trace)

# ── A5: max_iterations and early_stopping_method, by name ─────────────
sep("A5. max_iterations and early_stopping_method — The Framework's Safety Net", "-")
print("""  Recall D16_3 / D17_2's two-stop-condition rule: a soft stop (the
  agent decides FINISH) and a hard stop (a ceiling). AgentExecutor
  exposes BOTH as named constructor parameters:

    max_iterations=6          <- the hard stop, identical concept to
                                  your own max_iterations from D16_3
    early_stopping_method=    <- WHAT TO DO when the hard stop is hit
      "generate"                  "generate": ask the LLM for one
                                  final best-effort answer using
                                  whatever's in the scratchpad so far
      "force"                     "force": immediately return a
                                  generic "agent stopped" message,
                                  no extra LLM call

  Interview-ready distinction: "generate" costs one more LLM call
  but produces a usable answer; "force" is free but produces a
  templated non-answer. Most production systems use "generate" and
  treat a max_iterations hit as a signal to log for human review —
  exactly the HITL-on-low-confidence idea from D16_4 and D17_5,
  triggered here by exhausting the iteration budget instead of an
  explicit confidence score.
""")

# ── A6: Reading an AgentExecutor trace ───────────────────────────────
sep("A6. Reading an AgentExecutor Trace Like an Interviewer Would", "-")
print("""  When you're shown a trace (in an interview, in LangSmith, in logs),
  read it in this order, every time:

    1. What was the ORIGINAL question? (sets the goal)
    2. How many Thought/Action/Observation cycles ran? (cost signal)
    3. Did any Observation look like an ERROR or empty result?
       (signals a tool or argument problem, not necessarily a model
       reasoning problem — see D17_4's error-handling discussion)
    4. Did the Final Answer actually use information from the
       Observations, or does it look unconnected to them?
       (a disconnect here is a grounding/hallucination red flag —
       this is exactly what D15's M1 Groundedness metric checks for,
       just applied here to an agent trace instead of a RAG answer)

  This four-step read is a genuinely useful habit — most debugging
  of "why did my agent do something weird" starts here, not in code.
""")

sep("D18_1 COMPLETE")
print("""  Key takeaways:
  1. AgentExecutor automates exactly the loop you built by hand in
     D16/D17 — brain, hands, memory, max_iterations all map directly.
  2. @tool turns a function + its docstring into something the LLM
     can call; the docstring IS the tool's description, write it well.
  3. create_react_agent() operationalises the published ReAct prompt
     format from D17_2 — same Thought/Action/Observation shape.
  4. max_iterations + early_stopping_method give you the SAME two-
     stop-condition safety net as your hand-built loop, by name.
  5. Reading a trace: goal, cycle count, error observations, then
     whether the final answer is actually grounded in what was found.

  Next file: D18_2 — tool selection logic with real-world tools:
  Tavily web search, a calculator, and a database/SQL tool.
""")
