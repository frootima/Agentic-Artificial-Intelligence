"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 8 · FILE 1 of 5                                            ║
║  Topic: LCEL — LangChain Expression Language                                ║
║  Time:  0:00 to 0:12 (12 minutes)                                          ║
║  Run:   python D8_1_lcel_basics.py                                         ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - The pipe | operator to compose chains                                    ║
║  - chain.invoke()  — single call                                           ║
║  - chain.stream()  — tokens appear live (how ChatGPT works)                ║
║  - chain.batch()   — parallel calls (10x faster than loop)                 ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp support team manually reads 15 tickets every morning              ║
║  and decides which team handles each one.                                   ║
║  This file automates that classification in under 10 seconds.              ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv                                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, time
from pathlib import Path
from dotenv import load_dotenv

# ── Load API key from .env ─────────────────────────────────────────────────
for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# ── One LLM instance — reused across all demos ────────────────────────────
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: The pipe | operator
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — The | Pipe Operator")

print("""  Before LangChain:
    prompt_text = f"Classify: {ticket}"
    response    = openai.chat(messages=[...])
    result      = response.choices[0].message.content
    # Fragile. Hardcoded. No streaming. No batching.

  After LCEL:
    chain  = prompt | llm | parser
    result = chain.invoke({"ticket": ticket})
    # Composable. Typed. Streamable. Batchable. Testable.

  The | operator connects three things:
    prompt  →  fills variables into a message template
    llm     →  sends to OpenAI and gets a response
    parser  →  extracts the text from the response object
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: invoke() — single call
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — chain.invoke() — Single Call")

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a support ticket classifier at TechCorp India. "
     "Reply with ONE word only: Login / Billing / Performance / Integration / Other"),
    ("human", "{ticket}")
])

chain = prompt | llm | StrOutputParser()

tickets = [
    "Cannot login to the portal after password reset yesterday.",
    "Invoice #INV-2025-0234 shows Rs.52,000 but contract says Rs.48,000.",
    "Dashboard takes 30 seconds to load since your last deployment.",
]

print("  Classifying 3 tickets one by one:\n")
for ticket in tickets:
    start  = time.time()
    result = chain.invoke({"ticket": ticket})
    elapsed = time.time() - start
    print(f"  [{elapsed:.1f}s] {ticket[:55]}...")
    print(f"         → Category: {result}\n")

print("  ✓ invoke() — use for single inputs")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: stream() — tokens appear live
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — chain.stream() — Live Token Output")

print("  This is how ChatGPT, Claude, and every chat UI works.")
print("  Tokens stream as they are generated — no waiting for full response.\n")

stream_prompt = ChatPromptTemplate.from_messages([
    ("system", "You are a helpful HR assistant at TechCorp India."),
    ("human",  "In 2 sentences, what should an employee do if they want to claim travel expenses?")
])

stream_chain = stream_prompt | llm | StrOutputParser()

print("  HR Assistant: ", end="", flush=True)
for chunk in stream_chain.stream({}):
    print(chunk, end="", flush=True)
print("\n")
print("  ✓ stream() — use when user is watching in real time (chatbots, UIs)")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: batch() — parallel calls
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — chain.batch() — Parallel Calls")

print("  PROBLEM: 15 tickets. Sequential = 45 seconds. batch() = 8 seconds.\n")

all_tickets = [
    "Cannot login to portal after password reset.",
    "Invoice shows wrong amount — Rs.52,000 instead of Rs.48,000.",
    "Dashboard loading time is 30 seconds.",
    "Salesforce sync failing with error 401.",
    "30 customer records deleted accidentally.",
    "SSO not working for new employees added this week.",
    "Auto-renewal charged twice for annual subscription.",
    "Mobile app crashes when uploading files above 10MB.",
    "Request for dark mode in web application.",
    "Custom dashboard widgets disappeared after system update.",
    "Webhook notifications not triggering for payment events.",
    "Occasional login timeout — not consistently reproducible.",
    "Entire team locked out due to billing system error.",
    "API response time degraded 400% after latest deployment.",
    "Request for bulk export of reports in Excel format.",
]

batch_inputs = [{"ticket": t} for t in all_tickets]

# Sequential timing for comparison
print("  Sequential (first 3 only for comparison):")
start_seq = time.time()
for inp in batch_inputs[:3]:
    chain.invoke(inp)
seq_time = time.time() - start_seq
print(f"  3 tickets sequential: {seq_time:.1f}s → extrapolated 15 tickets: ~{seq_time*5:.0f}s\n")

# Batch timing
print("  Batch (all 15 simultaneously):")
start_batch = time.time()
results = chain.batch(
    batch_inputs,
    config={"max_concurrency": 5}   # 5 parallel requests at once
)
batch_time = time.time() - start_batch

print(f"  15 tickets batch: {batch_time:.1f}s\n")
print(f"  {'Ticket':<55} Category")
print("  " + "─"*70)
for ticket, result in zip(all_tickets, results):
    print(f"  {ticket[:53]:<55} {result}")

print(f"\n  ✓ batch() — ALWAYS use for multiple inputs. Never loop with invoke().")
print(f"  Speedup: ~{seq_time*5/batch_time:.1f}x faster with max_concurrency=5")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — When to Use Which")

print("""  chain.invoke(input)
    → Single item. Wait for complete response.
    → Use for: one-off queries, testing, API endpoints.

  chain.stream(input)
    → Single item. Tokens appear as generated.
    → Use for: chatbots, web UIs, anywhere user is watching.

  chain.batch([i1, i2, i3], config={"max_concurrency": N})
    → Multiple items. Parallel execution.
    → Use for: bulk processing, ETL jobs, classifying many records.
    → Rule: any time you have more than 3 items — use batch.

  Next file: D8_2_pydantic_output.py
  → How to get structured JSON from LLMs instead of raw text
""")
