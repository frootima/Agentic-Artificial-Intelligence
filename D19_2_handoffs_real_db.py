"""
D19_2_handoffs_real_db.py — Module 3 · Day 19 · File 2 of 5
Handoffs: Routing Between Specialised Agents + Real SQLite DB Tool
TechCorp India | Skillvane | Agentic AI Engineering

THIS FILE REQUIRES:
  pip install openai-agents python-dotenv
  OPENAI_API_KEY in .env
  sqlite3 is built-in Python — no install needed

WHAT THIS FILE DEMONSTRATES:
  B1. Why handoffs exist — the specialist vs generalist problem
  B2. A real SQLite database seeded with TechCorp ticket data
  B3. Specialist agents: BillingAgent, TechSupportAgent, EscalationAgent
  B4. The Triage (orchestrator) agent with handoff declarations
  B5. A live multi-turn conversation routed across agents
  B6. Reading a handoff trace — which agent handled what and why

RUN: python D19_2_handoffs_real_db.py
"""
import os, sys, json, sqlite3, asyncio
from pathlib import Path
from datetime import datetime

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
    fail("OPENAI_API_KEY not found.\n  Add to .env: OPENAI_API_KEY=sk-...")

try:
    from agents import Agent, Runner, function_tool, handoff
except ImportError as e:
    fail(f"openai-agents not installed: {e}\n  Run: pip install openai-agents")

sep("D19 — HANDOFFS + REAL SQLITE DATABASE")

# ── B2: Real SQLite database ──────────────────────────────────────────────
sep("B2. Setting Up a Real SQLite Database (Built-in Python — No Install)", "-")

DB_PATH = Path(__file__).parent / "techcorp_tickets.db"

def seed_database():
    conn = sqlite3.connect(DB_PATH)
    cur  = conn.cursor()
    cur.executescript("""
    CREATE TABLE IF NOT EXISTS tickets (
        ticket_id   TEXT PRIMARY KEY,
        customer    TEXT,
        category    TEXT,
        status      TEXT,
        description TEXT,
        created_at  TEXT
    );
    CREATE TABLE IF NOT EXISTS contracts (
        contract_id TEXT PRIMARY KEY,
        customer    TEXT,
        amount_inr  INTEGER,
        start_date  TEXT
    );
    CREATE TABLE IF NOT EXISTS invoices (
        invoice_id  TEXT PRIMARY KEY,
        contract_id TEXT,
        amount_inr  INTEGER,
        status      TEXT
    );
    CREATE TABLE IF NOT EXISTS system_incidents (
        incident_id TEXT PRIMARY KEY,
        service     TEXT,
        severity    TEXT,
        status      TEXT,
        description TEXT
    );
    DELETE FROM tickets;
    DELETE FROM contracts;
    DELETE FROM invoices;
    DELETE FROM system_incidents;
    """)
    cur.executemany("INSERT INTO tickets VALUES (?,?,?,?,?,?)", [
        ("TKT-001", "Priya Kumar",   "billing",   "open",     "Invoice INV-4521 shows Rs.52,000 but contract says Rs.48,000", "2024-01-15"),
        ("TKT-002", "Vikram Patel",  "technical", "open",     "Cannot upload files to the portal — getting 500 error",         "2024-01-15"),
        ("TKT-003", "Anita Sharma",  "billing",   "resolved", "Double charge on January invoice",                               "2024-01-14"),
        ("TKT-004", "Ravi Menon",    "technical", "open",     "Login fails intermittently on mobile app",                       "2024-01-15"),
        ("TKT-005", "Suresh Iyer",   "billing",   "open",     "Need invoice for GST filing — not received yet",                 "2024-01-15"),
    ])
    cur.executemany("INSERT INTO contracts VALUES (?,?,?,?)", [
        ("CT-2024-117", "Priya Kumar",  48000, "2024-01-01"),
        ("CT-2024-118", "Vikram Patel", 75000, "2024-01-01"),
        ("CT-2024-119", "Anita Sharma", 32000, "2024-01-01"),
    ])
    cur.executemany("INSERT INTO invoices VALUES (?,?,?,?)", [
        ("INV-4521", "CT-2024-117", 52000, "unpaid"),
        ("INV-4522", "CT-2024-118", 75000, "paid"),
        ("INV-4523", "CT-2024-119", 32000, "paid"),
    ])
    cur.executemany("INSERT INTO system_incidents VALUES (?,?,?,?,?)", [
        ("INC-001", "File Upload Service", "HIGH",   "open",     "Upload endpoint returning 500 since 14:00 IST"),
        ("INC-002", "Auth Service",        "MEDIUM", "resolved", "Intermittent JWT validation failures — patched"),
    ])
    conn.commit()
    conn.close()
    print(f"  Database seeded: {DB_PATH}")

seed_database()

# ── B2: DB tool functions ─────────────────────────────────────────────────
@function_tool
def query_ticket(ticket_id: str) -> str:
    """Look up a support ticket by its ID from the database."""
    conn = sqlite3.connect(DB_PATH)
    row  = conn.execute("SELECT * FROM tickets WHERE ticket_id=?", (ticket_id,)).fetchone()
    conn.close()
    if not row: return f"Ticket {ticket_id} not found."
    return json.dumps({"ticket_id":row[0],"customer":row[1],"category":row[2],
                        "status":row[3],"description":row[4],"created":row[5]})

@function_tool
def query_contract(customer_name: str) -> str:
    """Look up contract details for a given customer name."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute("SELECT * FROM contracts WHERE customer LIKE ?",
                         (f"%{customer_name}%",)).fetchall()
    conn.close()
    if not rows: return f"No contract found for {customer_name}."
    return json.dumps([{"contract_id":r[0],"amount_inr":r[2],"start":r[3]} for r in rows])

@function_tool
def query_invoice(invoice_id: str) -> str:
    """Look up invoice details and compare with the linked contract amount."""
    conn = sqlite3.connect(DB_PATH)
    inv = conn.execute("SELECT * FROM invoices WHERE invoice_id=?", (invoice_id,)).fetchone()
    if not inv:
        conn.close()
        return f"Invoice {invoice_id} not found."
    con = conn.execute("SELECT * FROM contracts WHERE contract_id=?", (inv[1],)).fetchone()
    conn.close()
    discrepancy = inv[2] - con[2] if con else 0
    return json.dumps({
        "invoice_id": inv[0], "invoiced_amount": inv[2], "status": inv[3],
        "contract_id": inv[1], "contract_amount": con[2] if con else None,
        "discrepancy_inr": discrepancy,
        "action_needed": "refund" if discrepancy > 0 else "none"
    })

@function_tool
def check_system_status(service: str) -> str:
    """Check if there's a known system incident for the given service name."""
    conn  = sqlite3.connect(DB_PATH)
    rows  = conn.execute("SELECT * FROM system_incidents WHERE service LIKE ? AND status='open'",
                          (f"%{service}%",)).fetchall()
    conn.close()
    if not rows: return f"No active incidents found for '{service}'."
    return json.dumps([{"id":r[0],"service":r[1],"severity":r[2],"desc":r[4]} for r in rows])

@function_tool
def update_ticket_status(ticket_id: str, new_status: str, resolution: str) -> str:
    """Update a ticket's status (open/resolved/escalated) and add a resolution note."""
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE tickets SET status=? WHERE ticket_id=?", (new_status, ticket_id))
    conn.commit()
    conn.close()
    return f"Ticket {ticket_id} updated to '{new_status}'. Resolution: {resolution}"

print(f"  DB tools registered: query_ticket, query_contract, query_invoice, "
      f"check_system_status, update_ticket_status")

# ── B3: Specialist agents ─────────────────────────────────────────────────
sep("B3. Three Specialist Agents", "-")

billing_specialist = Agent(
    name="BillingSpecialist",
    model="gpt-4o-mini",
    instructions="""You are TechCorp's billing specialist. You handle ALL billing issues.
    Steps: 1) Query the invoice 2) Compare with contract 3) Explain discrepancy clearly
    4) Update ticket status. Always give exact Rs. amounts. Be professional and empathetic.""",
    tools=[query_invoice, query_contract, update_ticket_status],
)

tech_specialist = Agent(
    name="TechSupportSpecialist",
    model="gpt-4o-mini",
    instructions="""You are TechCorp's technical support specialist. You handle system issues.
    Steps: 1) Check system status for the relevant service 2) Confirm if it's a known incident
    3) Give the customer an estimated resolution time 4) Update ticket status.
    Always check system incidents before asking the customer to do anything.""",
    tools=[check_system_status, query_ticket, update_ticket_status],
)

escalation_agent = Agent(
    name="EscalationAgent",
    model="gpt-4o-mini",
    instructions="""You are TechCorp's senior escalation manager. You handle complex cases
    that billing or tech couldn't resolve. Gather all context, acknowledge the customer's
    frustration, and commit to a specific resolution timeline. Always update the ticket.""",
    tools=[query_ticket, query_invoice, update_ticket_status],
)

print(f"  Created 3 specialist agents: {billing_specialist.name}, "
      f"{tech_specialist.name}, {escalation_agent.name}")

# ── B4: Triage agent with handoffs ────────────────────────────────────────
sep("B4. Triage Agent with Handoff Declarations", "-")
print("""  The Triage agent reads every incoming message and decides which
  specialist to HAND OFF to. Once handed off, the specialist agent
  takes full control for the rest of that conversation — it can call
  its own tools, reason independently, and return a final answer.

  Handoffs are declared UPFRONT in the agent definition — the LLM
  sees them as special "transfer_to_X" tools it can call.
""")

triage_agent = Agent(
    name="TriageAgent",
    model="gpt-4o-mini",
    instructions="""You are TechCorp India's first-line support triage agent.
    Your ONLY job is to understand the customer's issue and route it to the right specialist:
    - Billing issues (invoice amounts, contracts, payment disputes) → BillingSpecialist
    - Technical issues (errors, system failures, login problems) → TechSupportSpecialist
    - Complex or escalated issues (repeated failures, both billing + tech) → EscalationAgent
    Do NOT try to resolve the issue yourself. Confirm what you've understood and hand off.""",
    handoffs=[billing_specialist, tech_specialist, escalation_agent],
)
print(f"  Triage agent created with {len(triage_agent.handoffs)} handoffs")

# ── B5: Live multi-turn conversations ────────────────────────────────────
sep("B5. Live Multi-Turn Conversations Routed Across Agents", "-")

async def run_handoff_demo(customer_message: str, label: str):
    print(f"\n  --- {label} ---")
    print(f"  Customer: \"{customer_message}\"\n")
    result = await Runner.run(triage_agent, customer_message, max_turns=8)
    print(f"  Final answer from {result.last_agent.name}:")
    print(f"  {result.final_output}")
    print(f"\n  Agents involved: {' → '.join(a.name for a in result.agents_used)}"
          if hasattr(result, 'agents_used') else "")

async def run_all_demos():
    await run_handoff_demo(
        "My invoice INV-4521 shows Rs.52,000 but I signed a contract for Rs.48,000. "
        "This is regarding ticket TKT-001. Please resolve this immediately.",
        "Case 1: Billing discrepancy → should route to BillingSpecialist"
    )
    await run_handoff_demo(
        "I'm trying to upload files to the portal and keep getting a 500 server error. "
        "This is urgent — I have a deadline today. Ticket TKT-002.",
        "Case 2: Technical error → should route to TechSupportSpecialist"
    )

asyncio.run(run_all_demos())

# ── B6: Reading a handoff trace ───────────────────────────────────────────
sep("B6. Reading a Handoff Trace — What to Look For", "-")
print("""  After running a handoff conversation, read the result like this:

  1. result.last_agent.name   → which specialist ultimately answered
  2. result.final_output       → the final customer-facing response
  3. In the SDK trace (D19_3): you'll see transfer_to_BillingSpecialist
     appearing as a tool call before the specialist's first message
  4. Each agent's tool calls are scoped to its OWN tool list — the
     BillingSpecialist cannot accidentally call check_system_status
     (a TechSupportSpecialist tool) because handoffs enforce tool
     isolation, which is the same security principle from AdvRAG_3's
     access-controlled retrieval: each agent only sees what it's
     authorised to access.

  This is the architectural pattern D17_1 described as "hierarchical
  multi-agent" — now implemented with real framework primitives, not
  a conceptual diagram.
""")

# Clean up DB for subsequent runs (optional)
sep("D19_2 COMPLETE — real handoffs, real SQLite DB, real agent routing")
print("""  Key takeaways:
  1. Handoffs let a triage agent route to specialists without knowing
     how to solve each problem itself — the same division-of-labour
     principle from D17_1's hierarchical architecture diagram.
  2. A real SQLite DB as a tool — built-in Python, no install needed,
     works in production for moderate-scale internal tools.
  3. Each specialist agent has its OWN tools — a billing agent cannot
     call system status tools, enforcing tool isolation by design.
  4. The Triage agent sees handoffs as "transfer_to_X" tools — the
     LLM's tool-selection logic (D18_2) applies here too.
  5. The same DB that stores tickets can be updated by agents —
     update_ticket_status makes agent actions DURABLE, not just text.

  Next: D19_3 — Guardrails + Tracing: input/output safety + production
  observability with LangSmith side-by-side.
""")
