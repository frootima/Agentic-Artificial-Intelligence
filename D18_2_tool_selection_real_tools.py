"""
D18_2_tool_selection_real_tools.py — Module 3 · Day 18 · File 2 of 5
Tool Selection Logic and Real-World Tools: Tavily, Calculator, Database
TechCorp India | Skillvane | Agentic AI Engineering

RUN: python D18_2_tool_selection_real_tools.py
INSTALL: pip install langchain langchain-openai langchain-community
         langchain-tavily python-dotenv
         (TAVILY_API_KEY optional — file falls back to a simulated
          search tool if it's not set)

What this file demonstrates:
  B1. Why tool SELECTION is a harder problem than tool EXECUTION
  B2. TavilySearch — a real web search tool, with graceful fallback
  B3. A calculator tool — and why LLMs are bad at arithmetic directly
  B4. A database/SQL tool — structured queries, not free-text DB access
  B5. Tool selection failure modes: wrong tool, right tool wrong args
  B6. A tool-selection accuracy mini-benchmark across 8 sample queries
"""
import os
import re
from pathlib import Path
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

API_KEY = os.environ.get("OPENAI_API_KEY", "")
TAVILY_API_KEY = os.environ.get("TAVILY_API_KEY", "")

def sep(t, ch="=", w=62): print(f"\n{ch*w}\n  {t}\n{ch*w}\n")

sep("D18 — TOOL SELECTION LOGIC AND REAL-WORLD TOOLS")

# ── B1: Why tool selection is harder than tool execution ─────────────
sep("B1. Why Tool SELECTION Is Harder Than Tool EXECUTION", "-")
print("""  Once a tool is chosen, calling it is mechanical (D17_4's
  structured calling). The HARD problem is choosing the RIGHT tool
  among several plausible ones — and this gets harder as the tool
  list grows, which is exactly why D17_1 flagged tool count as a
  reason to split a single agent into multiple specialists.

  Three real-world tools we'll use today, each solving a problem
  the LLM is genuinely BAD at on its own:
    - Web search (Tavily)  -> LLM's knowledge has a cutoff date
    - Calculator             -> LLMs are unreliable at multi-digit math
    - Database/SQL tool      -> LLM has no access to YOUR live data
""")

# ── B2: TavilySearch — real web search, with fallback ─────────────────
sep("B2. TavilySearch — A Real Web Search Tool", "-")
print("""  Tavily is a search API purpose-built for LLM agents — results
  come back as clean, summarised snippets rather than raw HTML, which
  is exactly what you want feeding into a tool's Observation.
""")

tavily_tool = None
if TAVILY_API_KEY:
    try:
        from langchain_tavily import TavilySearch
        tavily_tool = TavilySearch(max_results=3)
        print("  TavilySearch tool initialised with your TAVILY_API_KEY.")
    except ImportError:
        print("  langchain-tavily not installed. Install with:")
        print("    pip install langchain-tavily")
else:
    print("  No TAVILY_API_KEY found — using a simulated search tool below")
    print("  so the SELECTION LOGIC stays visible without a live API key.")

def simulated_web_search(query: str) -> str:
    """Stand-in for TavilySearch when no API key is configured."""
    canned = {
        "rbi repo rate": "RBI's current repo rate (simulated result) is 6.50%.",
        "neo4j pricing": "Neo4j AuraDB has a free tier; paid plans start at "
                          "$65/month (simulated result).",
    }
    for key, val in canned.items():
        if key in query.lower():
            return val
    return f"(simulated) Top web result for '{query}': no canned answer available."

search_query = "What is the current RBI repo rate?"
if tavily_tool is not None:
    try:
        result = tavily_tool.invoke({"query": search_query})
        print(f"  LIVE Tavily result for \"{search_query}\": {result}")
    except Exception as e:
        print(f"  Tavily call failed: {e} — falling back to simulation.")
        print(f"  SIMULATED result: {simulated_web_search(search_query)}")
else:
    print(f"\n  QUERY: \"{search_query}\"")
    print(f"  SIMULATED RESULT: {simulated_web_search(search_query)}")
print("""
  Notice WHY this needed a web search tool at all: TechCorp's HR
  knowledge base (your ChromaDB from Module 2) has no idea what the
  RBI repo rate is today — that's outside both the LLM's training
  data AND the company's internal documents. A new tool, not a
  better prompt, is the fix for this category of question.
""")

# ── B3: Calculator tool ─────────────────────────────────────────────
sep("B3. A Calculator Tool — Why LLMs Are Bad at Arithmetic", "-")
print("""  LLMs predict tokens, not compute results — multi-digit
  arithmetic is a known weak spot, especially as numbers grow larger.
  Anything money-related at TechCorp (refunds, discrepancies, payroll
  math) should ALWAYS go through a real calculator tool, never be
  trusted from the model's own arithmetic.
""")

def calculator_tool(expression: str) -> str:
    """Safely evaluate a basic arithmetic expression like '52000 - 48000'.
    Use this for ANY arithmetic — never compute money math yourself."""
    if not re.fullmatch(r"[0-9\.\+\-\*\/\(\)\s]+", expression):
        return "Error: expression contains disallowed characters."
    try:
        result = eval(expression, {"__builtins__": {}}, {})
        return f"Result: {result}"
    except Exception as e:
        return f"Error evaluating expression: {e}"

test_expressions = ["52000 - 48000", "4000 * 0.18", "(52000 - 48000) / 48000 * 100"]
for expr in test_expressions:
    print(f"    calculator_tool(\"{expr}\") -> {calculator_tool(expr)}")
print("""
  The third example computes a PERCENTAGE discrepancy — exactly the
  kind of number you'd want in a customer-facing reply (D17_3's
  Reflection criteria required "specificity": a number/amount/ID).
  Wiring a calculator tool in means that number is GUARANTEED correct,
  not guessed by the model.
""")

# ── B4: Database/SQL tool ────────────────────────────────────────────
sep("B4. A Database/SQL Tool — Structured Queries, Not Free-Text Access", "-")
print("""  Never let an agent construct and execute ARBITRARY SQL against
  production data — that's a direct path to data leaks or destructive
  queries. The safe pattern: expose a SMALL set of pre-defined,
  parameterised query functions, and let the agent choose AMONG them.
""")

MOCK_TICKETS_DB = [
    {"ticket_id": "TKT-3001", "customer": "Priya Kumar", "status": "open", "category": "billing"},
    {"ticket_id": "TKT-3002", "customer": "Vikram Patel", "status": "resolved", "category": "technical"},
    {"ticket_id": "TKT-3003", "customer": "Priya Kumar", "status": "open", "category": "technical"},
]

def db_count_open_tickets_by_customer(customer_name: str) -> str:
    """Count OPEN tickets for a given customer name. Pre-defined,
    parameterised query — the agent supplies a name, never raw SQL."""
    count = sum(1 for t in MOCK_TICKETS_DB if t["customer"] == customer_name and t["status"] == "open")
    return f"{customer_name} has {count} open ticket(s)."

def db_list_tickets_by_category(category: str) -> str:
    """List ticket IDs for a given category (billing/technical/etc)."""
    ids = [t["ticket_id"] for t in MOCK_TICKETS_DB if t["category"] == category]
    return f"Tickets in category '{category}': {ids}"

print(f"  db_count_open_tickets_by_customer('Priya Kumar') -> "
      f"{db_count_open_tickets_by_customer('Priya Kumar')}")
print(f"  db_list_tickets_by_category('technical') -> "
      f"{db_list_tickets_by_category('technical')}")
print("""
  Compare to a tool like `run_raw_sql(query: str)` — that would let
  the model construct ANYTHING, including DROP TABLE. The pre-
  defined-function pattern above is narrower by design: the agent
  picks WHICH allowed query to run and supplies safe parameters, but
  cannot invent new queries.
""")

# ── B5: Tool selection failure modes ──────────────────────────────────
sep("B5. Tool Selection Failure Modes", "-")
print("""  Two distinct failure modes, and they need different fixes:

    FAILURE MODE 1 — Wrong tool chosen entirely
      Symptom: agent calls search_billing_system for a question about
      a bug report. Fix: improve tool DESCRIPTIONS (the docstrings
      from D18_1's @tool) — vague descriptions cause this constantly.

    FAILURE MODE 2 — Right tool, wrong/malformed arguments
      Symptom: agent calls db_count_open_tickets_by_customer("priya")
      (lowercase) when the data has "Priya Kumar" (proper case).
      Fix: this is a DATA/validation problem, not a selection problem
      — normalise inputs inside the tool function itself, the same
      defensive habit from D17_4's error-handling section.
""")

def db_count_open_tickets_by_customer_robust(customer_name: str) -> str:
    """Robust version: normalises case before matching."""
    target = customer_name.strip().lower()
    count = sum(1 for t in MOCK_TICKETS_DB
                if t["customer"].lower() == target and t["status"] == "open")
    return f"{customer_name} has {count} open ticket(s)."

print("  Fragile version with lowercase input:")
print(f"    db_count_open_tickets_by_customer('priya kumar') -> "
      f"{db_count_open_tickets_by_customer('priya kumar')}  <-- WRONG, case-sensitive miss")
print("  Robust version with the same lowercase input:")
print(f"    db_count_open_tickets_by_customer_robust('priya kumar') -> "
      f"{db_count_open_tickets_by_customer_robust('priya kumar')}  <-- CORRECT")

# ── B6: Tool-selection accuracy mini-benchmark ────────────────────────
sep("B6. Tool-Selection Accuracy Mini-Benchmark", "-")
print("""  A simple but genuinely useful eval: for a batch of sample
  queries, does a simulated router pick the EXPECTED tool? This is
  a miniature version of what you'd build into a real eval pipeline
  (extending D13's RAGAS/DeepEval work to agent tool selection).
""")

def simulated_tool_router(query: str) -> str:
    q = query.lower()
    if any(w in q for w in ["repo rate", "current price", "latest news", "stock"]):
        return "web_search"
    if any(w in q for w in ["calculate", "discrepancy amount", "percentage", "total"]):
        return "calculator"
    if any(w in q for w in ["open tickets", "how many tickets", "list tickets", "list all tickets", "tickets in"]):
        return "database"
    return "none_matched"

benchmark_cases = [
    ("What's the current RBI repo rate?", "web_search"),
    ("Calculate the percentage discrepancy between Rs.52000 and Rs.48000", "calculator"),
    ("How many open tickets does Priya Kumar have?", "database"),
    ("List all tickets in the technical category", "database"),
    ("What's the latest news on Neo4j pricing?", "web_search"),
    ("What is the total of 4000 plus 1200?", "calculator"),
    ("Summarise our WFH policy", "none_matched"),
    ("How many open tickets are in category billing?", "database"),
]

correct = 0
print("  Query                                                      Expected     Got          Match")
print("  " + "-" * 95)
for query, expected in benchmark_cases:
    got = simulated_tool_router(query)
    match = got == expected
    correct += match
    print(f"  {query[:55]:<58} {expected:<12} {got:<12} {'YES' if match else 'NO'}")

accuracy = correct / len(benchmark_cases)
print(f"\n  TOOL-SELECTION ACCURACY: {correct}/{len(benchmark_cases)} = {accuracy:.0%}")
print("""
  In a real evaluation pipeline this benchmark would run against your
  ACTUAL agent (calling the real LLM's tool choice), not this
  simulated router — but the shape is identical: a labelled query
  set, a routing decision, and an accuracy score you track over time
  as you tune tool descriptions.
""")

sep("D18_2 COMPLETE")
print("""  Key takeaways:
  1. Tool selection is harder than tool execution — it gets harder
     as the tool count grows, reinforcing D17_1's multi-agent point.
  2. Each real-world tool solves a SPECIFIC LLM weakness: web search
     for knowledge-cutoff gaps, calculator for unreliable arithmetic,
     database tools for access to live company data.
  3. Never expose raw SQL to an agent — pre-defined, parameterised
     query functions are the safe pattern.
  4. Two distinct failure modes: wrong tool (fix descriptions) vs
     right tool/wrong arguments (fix input validation in the tool).
  5. A tool-selection accuracy benchmark, even a small one, turns
     "I think the agent picks the right tool" into a measured number.

  Next file: D18_3 — LangGraph fundamentals: stateful workflows with
  graph nodes, edges, and TypedDict state.
""")
