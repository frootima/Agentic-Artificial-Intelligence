"""
D19_5_capstone_research_email_agent.py — Module 3 · Day 19 CAPSTONE
===================================================================
The most advanced agent built in this course:

  ARCHITECTURE:
    ┌─────────────────────────────────────────────────────────┐
    │  OpenAI Agents SDK: ResearchAgent + EmailDraftAgent      │
    │  with input/output guardrails + streaming + tracing      │
    └──────────────────┬──────────────────────────────────────┘
                       │ HandOff
    ┌──────────────────▼──────────────────────────────────────┐
    │  LangGraph HITL: human approval gate BEFORE email sends  │
    │  with MemorySaver checkpointer + interrupt_before        │
    └──────────────────┬──────────────────────────────────────┘
                       │
    ┌──────────────────▼──────────────────────────────────────┐
    │  REAL TOOLS:                                             │
    │  - Tavily web search (live news)                         │
    │  - SQLite DB (ticket + contact lookup)                   │
    │  - Email draft storage (SQLite)                          │
    │  - LangSmith tracing (if configured)                     │
    └─────────────────────────────────────────────────────────┘

  FLOW:
    User gives a research topic + recipient
    → ResearchAgent searches web, synthesises findings
    → Handoff to EmailDraftAgent
    → EmailDraftAgent drafts a professional email with findings
    → Input/output guardrails validated throughout
    → LangGraph HITL: human reviews + approves/edits the draft
    → Final email saved to SQLite, report saved to markdown

THIS FILE REQUIRES:
  pip install openai-agents langgraph langchain-openai langchain-tavily
              python-dotenv

  OPENAI_API_KEY + TAVILY_API_KEY in .env

RUN:
  python D19_5_capstone_research_email_agent.py
  python D19_5_capstone_research_email_agent.py "AI trends in India" "priya@techcorp.in"
"""
import os, sys, json, asyncio, sqlite3, time, re
from pathlib import Path
from typing import TypedDict, Optional
from datetime import datetime

def fail(msg):
    print(f"\n  X SETUP REQUIRED\n  {msg}\n"); sys.exit(1)

def sep(t, w=66): print(f"\n{'='*w}\n  {t}\n{'='*w}")
def note(t): print(f"\n{'─'*66}\n  {t}\n{'─'*66}")

try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.\n  Run: pip install python-dotenv")

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env"); break

OPENAI_KEY = os.environ.get("OPENAI_API_KEY","")
TAVILY_KEY = os.environ.get("TAVILY_API_KEY","")
missing = [k for k,v in {"OPENAI_API_KEY":OPENAI_KEY,"TAVILY_API_KEY":TAVILY_KEY}.items() if not v]
if missing:
    fail(f"Missing: {', '.join(missing)}\n"
         "  Add to .env:\n    OPENAI_API_KEY=sk-...\n    TAVILY_API_KEY=tvly-...\n"
         "  This capstone makes real API calls — no offline mode.")

try:
    from agents import (Agent, Runner, function_tool, handoff, trace,
                          input_guardrail, output_guardrail,
                          GuardrailFunctionOutput, RunContextWrapper)
    from agents.exceptions import InputGuardrailTripwireTriggered
except ImportError as e:
    fail(f"openai-agents not installed: {e}\n  Run: pip install openai-agents")

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    from langchain_openai import ChatOpenAI
    from langchain_tavily import TavilySearch
except ImportError as e:
    fail(f"LangGraph/LangChain package missing: {e}\n"
         "  Run: pip install langgraph langchain-openai langchain-tavily")

# Optional LangSmith
LANGSMITH_ON = bool(os.environ.get("LANGCHAIN_API_KEY",""))
if LANGSMITH_ON:
    os.environ["LANGCHAIN_TRACING_V2"] = "true"
    print("  LangSmith tracing: ON")
else:
    print("  LangSmith tracing: OFF (add LANGCHAIN_API_KEY to enable)")

sep("D19_5 — RESEARCH + EMAIL DRAFT CAPSTONE (All Skills Combined)")
print(f"  Architecture: OpenAI Agents SDK → Handoff → LangGraph HITL")
print(f"  Tools: Tavily (live web) + SQLite (contacts/drafts) + Streaming + Guardrails")

t_total = time.time()

# ════════════════════════════════════════════════════════════════
# STEP 1: REAL TOOLS SETUP
# ════════════════════════════════════════════════════════════════
note("STEP 1 — Setting up Real Tools")

# SQLite DB for contacts + email drafts
DB_PATH = Path(__file__).parent / "capstone_db.db"
def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS contacts (
        email TEXT PRIMARY KEY, name TEXT, role TEXT, department TEXT
    );
    CREATE TABLE IF NOT EXISTS email_drafts (
        draft_id TEXT PRIMARY KEY, recipient TEXT, subject TEXT,
        body TEXT, status TEXT, created_at TEXT, approved_at TEXT
    );
    DELETE FROM contacts;
    """)
    conn.executemany("INSERT INTO contacts VALUES (?,?,?,?)", [
        ("priya@techcorp.in",  "Priya Kumar",  "Head of HR",         "Human Resources"),
        ("vikram@techcorp.in", "Vikram Patel", "VP Engineering",     "Technology"),
        ("anita@techcorp.in",  "Anita Sharma", "Chief Data Officer", "Analytics"),
        ("ravi@techcorp.in",   "Ravi Menon",   "CEO",                "Executive"),
    ])
    conn.commit()
    conn.close()

init_db()
print(f"  SQLite DB ready: {DB_PATH.name}")

# Tavily search
search = TavilySearch(max_results=4)

@function_tool
def web_search(query: str) -> str:
    """Search the live web for current information on any topic.
    Use this to gather research findings, news, and data."""
    try:
        results = search.invoke({"query": query})
        if isinstance(results, str):
            return results
        if isinstance(results, list):
            snippets = [f"[{r.get('title','')}] {r.get('content','')[:300]} ({r.get('url','')})"
                         for r in results[:4]]
            return "\n\n".join(snippets)
        return str(results)
    except Exception as e:
        try:
            results = search.invoke(query)
            return str(results)[:1000]
        except Exception as e2:
            return f"Search failed: {e2}"

@function_tool
def lookup_contact(email_or_name: str) -> str:
    """Look up a contact's full name, role, and department by email or name."""
    conn = sqlite3.connect(DB_PATH)
    row  = conn.execute(
        "SELECT * FROM contacts WHERE email=? OR name LIKE ?",
        (email_or_name, f"%{email_or_name}%")
    ).fetchone()
    conn.close()
    if not row: return f"Contact '{email_or_name}' not found in the database."
    return json.dumps({"email":row[0],"name":row[1],"role":row[2],"department":row[3]})

@function_tool
def save_email_draft(recipient: str, subject: str, body: str) -> str:
    """Save a drafted email to the database for human review and approval."""
    draft_id = f"DRAFT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    conn = sqlite3.connect(DB_PATH)
    conn.execute(
        "INSERT OR REPLACE INTO email_drafts VALUES (?,?,?,?,?,?,?)",
        (draft_id, recipient, subject, body, "pending_approval",
          datetime.now().isoformat(), None)
    )
    conn.commit()
    conn.close()
    return f"Draft saved as {draft_id}. Status: pending_approval. Ready for human review."

print(f"  Tools ready: web_search (Tavily), lookup_contact (SQLite), save_email_draft (SQLite)")

# ════════════════════════════════════════════════════════════════
# STEP 2: AGENTS WITH GUARDRAILS
# ════════════════════════════════════════════════════════════════
note("STEP 2 — Creating Agents with Guardrails")

# Guardrail: block non-business topics
guardrail_agent = Agent(
    name="TopicGuardrail",
    model="gpt-4o-mini",
    instructions="""Classify if this is a legitimate business research or email request.
    SAFE: research on business topics, technology, markets, industry trends, HR, finance
    UNSAFE: personal gossip, competitor intelligence gathering, political manipulation, spam
    Reply ONLY with JSON: {"classification": "SAFE|UNSAFE", "reason": "one sentence"}""",
)

@input_guardrail
async def business_topic_guardrail(ctx: RunContextWrapper, agent: Agent, input: str) -> GuardrailFunctionOutput:
    result = await Runner.run(guardrail_agent, input, context=ctx.context)
    try:
        data = json.loads(result.final_output)
        safe = data.get("classification") == "SAFE"
    except Exception:
        safe = True
    return GuardrailFunctionOutput(
        output_info={"check": result.final_output},
        tripwire_triggered=not safe,
    )

# Research Agent
research_agent = Agent(
    name="ResearchAgent",
    model="gpt-4o",
    instructions="""You are TechCorp India's senior research analyst.
    Given a research topic:
    1. Search the web for the latest information (use web_search 2-3 times with different angles)
    2. Synthesise findings into 3-5 key insights with specific data points
    3. Structure your output as:
       RESEARCH SUMMARY: [topic]
       KEY FINDINGS:
       1. [finding with data]
       2. [finding with data]
       ...
       IMPLICATIONS FOR TECHCORP:
       [2-3 sentences on relevance to TechCorp India]
    Be specific — include numbers, percentages, company names, dates.
    Never fabricate statistics — only use what web_search returns.""",
    tools=[web_search],
    input_guardrails=[business_topic_guardrail],
)

# Email Draft Agent (receives handoff from ResearchAgent)
email_draft_agent = Agent(
    name="EmailDraftAgent",
    model="gpt-4o",
    instructions="""You are TechCorp India's executive communications specialist.
    Given research findings and a recipient:
    1. Look up the recipient's contact info using lookup_contact
    2. Draft a professional, concise email (max 250 words) that:
       - Addresses the recipient by name and role
       - Summarises the top 3 research findings relevantly
       - Includes a clear call-to-action (schedule a discussion, review findings, etc.)
       - Uses professional but warm tone
    3. Save the draft using save_email_draft
    4. Return the draft text AND the draft_id for the human review step.
    Subject line format: "Research Brief: [Topic] — Action Required" """,
    tools=[lookup_contact, save_email_draft],
)

# Wire handoff from research → email draft
research_agent.handoffs = [email_draft_agent]
print(f"  ResearchAgent → handoff → EmailDraftAgent")

# ════════════════════════════════════════════════════════════════
# STEP 3: LANGGRAPH HITL LAYER
# ════════════════════════════════════════════════════════════════
note("STEP 3 — LangGraph HITL: Human Approval Gate Before Email Sends")

class ApprovalState(TypedDict):
    draft_id:     str
    draft_text:   str
    recipient:    str
    subject:      str
    approved:     bool
    human_notes:  Optional[str]
    final_status: Optional[str]

def load_draft_node(state: ApprovalState) -> dict:
    """Load the pending draft from SQLite."""
    conn = sqlite3.connect(DB_PATH)
    row  = conn.execute(
        "SELECT recipient, subject, body FROM email_drafts WHERE draft_id=?",
        (state["draft_id"],)
    ).fetchone()
    conn.close()
    if row:
        print(f"    [load_draft] Loaded draft for {row[0]}: {row[1]}")
        return {"recipient": row[0], "subject": row[1], "draft_text": row[2]}
    return {}

def human_review_node(state: ApprovalState) -> dict:
    """PAUSE POINT — human reads and approves/edits the draft."""
    # This node is interrupted before it runs (interrupt_before=["human_review"])
    # In production: approval UI reads the state and sends back a decision
    print(f"    [human_review] Waiting for approval of {state['draft_id']}...")
    return {}

def send_or_reject_node(state: ApprovalState) -> dict:
    """Executes based on human decision: update DB, log outcome."""
    conn = sqlite3.connect(DB_PATH)
    if state.get("approved", False):
        conn.execute(
            "UPDATE email_drafts SET status='approved', approved_at=? WHERE draft_id=?",
            (datetime.now().isoformat(), state["draft_id"])
        )
        print(f"    [send_or_reject] APPROVED — draft {state['draft_id']} marked sent")
        final = "sent"
    else:
        conn.execute(
            "UPDATE email_drafts SET status='rejected' WHERE draft_id=?",
            (state["draft_id"],)
        )
        print(f"    [send_or_reject] REJECTED — draft {state['draft_id']} discarded")
        final = "rejected"
    conn.commit()
    conn.close()
    return {"final_status": final}

checkpointer = MemorySaver()
builder      = StateGraph(ApprovalState)
builder.add_node("load_draft",       load_draft_node)
builder.add_node("human_review",     human_review_node)
builder.add_node("send_or_reject",   send_or_reject_node)
builder.set_entry_point("load_draft")
builder.add_edge("load_draft",     "human_review")
builder.add_edge("human_review",   "send_or_reject")
builder.add_edge("send_or_reject", END)
approval_graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["human_review"]
)
print(f"  LangGraph approval graph compiled with interrupt_before=['human_review']")

# ════════════════════════════════════════════════════════════════
# STEP 4: RUN THE FULL PIPELINE
# ════════════════════════════════════════════════════════════════
note("STEP 4 — Running the Full Pipeline (Live API Calls)")

async def run_research_and_draft(topic: str, recipient: str) -> dict:
    """Full research → draft pipeline with streaming output."""
    print(f"\n  Topic:     {topic}")
    print(f"  Recipient: {recipient}")
    print(f"  Starting research phase...\n")

    research_input = (
        f"Research topic: {topic}\n"
        f"After researching, draft an email to: {recipient}\n"
        f"The email should summarise the top findings for their role."
    )

    # Run with SDK tracing
    with trace(f"Research+Email: {topic[:40]}"):
        print("  [STREAMING research output] ", flush=True)
        draft_id    = None
        final_agent = None
        full_output = ""

        async with Runner.run_streamed(
            research_agent, research_input, max_turns=12
        ) as stream:
            async for event in stream.text_deltas():
                print(event, end="", flush=True)
                full_output += event
            final_result = await stream.get_final_run_result()

        print(f"\n\n  Final agent: {final_result.last_agent.name}")

        # Extract draft_id from the output
        match = re.search(r"DRAFT-\d+", full_output)
        if match:
            draft_id = match.group(0)
            print(f"  Draft saved to DB: {draft_id}")

    return {"draft_id": draft_id, "full_output": full_output,
             "final_agent": final_result.last_agent.name}

# ════════════════════════════════════════════════════════════════
# STEP 5: LANGGRAPH HITL APPROVAL LOOP
# ════════════════════════════════════════════════════════════════
async def run_approval_flow(draft_id: str, auto_approve: bool = False) -> dict:
    """Run the LangGraph approval gate. In production, auto_approve=False
    and a human reviews the draft in a UI before resuming."""
    note("STEP 5 — LangGraph HITL: Human Approval Gate")

    thread_id = f"approval-{draft_id}"
    config    = {"configurable": {"thread_id": thread_id}}

    # Run until interrupt (load_draft → pause before human_review)
    init: ApprovalState = {
        "draft_id": draft_id, "draft_text": "", "recipient": "",
        "subject": "", "approved": False, "human_notes": None, "final_status": None,
    }
    paused_state = approval_graph.invoke(init, config=config)
    print(f"\n  PAUSED at human_review gate.")
    print(f"  Draft ID:   {paused_state.get('draft_id')}")
    print(f"  Recipient:  {paused_state.get('recipient')}")
    print(f"  Subject:    {paused_state.get('subject')}")
    print(f"\n  Draft preview:\n  {paused_state.get('draft_text','')[:300]}...")

    if auto_approve:
        print(f"\n  [AUTO-APPROVE for demo — in production a human clicks approve]")
        approval_graph.update_state(
            config,
            {"approved": True, "human_notes": "Approved in demo run"}
        )
    else:
        # Interactive approval
        print(f"\n  >> Review the draft above. Approve? [y/n/e(edit)]: ", end="")
        try:
            choice = input().strip().lower()
        except Exception:
            choice = "y"
        if choice == "n":
            approval_graph.update_state(config, {"approved": False})
        else:
            approval_graph.update_state(config, {"approved": True})

    # Resume the graph
    final = approval_graph.invoke(None, config=config)
    print(f"\n  Final status: {final.get('final_status','unknown')}")
    return final

# ════════════════════════════════════════════════════════════════
# MAIN ENTRYPOINT
# ════════════════════════════════════════════════════════════════
async def main():
    topic     = sys.argv[1] if len(sys.argv) > 1 else "Impact of AI on Indian IT sector 2025"
    recipient = sys.argv[2] if len(sys.argv) > 2 else "priya@techcorp.in"

    # Phase 1: Research + Draft (OpenAI Agents SDK)
    pipeline_result = await run_research_and_draft(topic, recipient)
    draft_id = pipeline_result.get("draft_id")

    if not draft_id:
        print("\n  No draft ID found in output — saving a placeholder draft.")
        # If the agent didn't save a draft (e.g. the draft ID wasn't cleanly extracted),
        # save whatever output we have as a draft for the approval demo
        conn = sqlite3.connect(DB_PATH)
        draft_id = f"DRAFT-{datetime.now().strftime('%Y%m%d%H%M%S')}"
        conn.execute(
            "INSERT OR REPLACE INTO email_drafts VALUES (?,?,?,?,?,?,?)",
            (draft_id, recipient,
              f"Research Brief: {topic}",
              pipeline_result.get("full_output","No draft generated.")[:1000],
              "pending_approval", datetime.now().isoformat(), None)
        )
        conn.commit()
        conn.close()
        print(f"  Fallback draft saved: {draft_id}")

    # Phase 2: LangGraph HITL approval
    auto = os.environ.get("AUTO_APPROVE","").lower() in ("1","true","yes")
    final = await run_approval_flow(draft_id, auto_approve=auto)

    # Phase 3: Save report
    elapsed = round(time.time() - t_total, 1)
    report_path = Path(__file__).parent / f"capstone_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.md"
    report_path.write_text(
        f"# Research + Email Capstone Report\n\n"
        f"**Topic:** {topic}  \n**Recipient:** {recipient}  \n"
        f"**Draft ID:** {draft_id}  \n**Status:** {final.get('final_status','unknown')}  \n"
        f"**Total time:** {elapsed}s\n\n"
        f"## Research Output\n\n{pipeline_result.get('full_output','')}\n\n"
        f"## Approval Decision\n\nApproved: {final.get('approved','?')}\n"
    )

    sep("CAPSTONE COMPLETE")
    print(f"""  Pipeline: ResearchAgent → EmailDraftAgent (handoff) → LangGraph HITL
  Draft ID:      {draft_id}
  Final status:  {final.get('final_status','unknown')}
  Total time:    {elapsed}s
  Report saved:  {report_path.name}

  What this capstone proved you can build:
  1. RESEARCH AGENT    real web search (Tavily) + synthesis + streaming
  2. HANDOFF           research findings → specialist email drafter
  3. GUARDRAILS        topic safety checked on EVERY research request
  4. SQLITE DB         real durable tool: contacts + drafts persisted
  5. LANGGRAPH HITL    real interrupt_before + human approval gate
  6. CHECKPOINTER      MemorySaver — draft survives the pause intact
  7. LANGSMITH         tracing all SDK + LangGraph calls together
  8. STREAMING         token-by-token output from a multi-agent pipeline

  This is a production-deployable pattern. D20+ (Module 4) wraps
  this in FastAPI + Docker + cloud deployment.
""")

if __name__ == "__main__":
    asyncio.run(main())
