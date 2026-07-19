"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 9 · FILE 4 of 5                                            ║
║  Topic: Agent Cognitive Architecture + Pydantic Contracts                  ║
║  Time:  0:37 to 0:50 (13 minutes)                                          ║
║  Run:   python D9_4_cognitive_architecture.py                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - The 4 cognitive layers: Perception → Memory → Decision → Action        ║
║  - Pydantic models as typed contracts between layers                      ║
║  - Python logging: DEBUG / INFO / WARNING / ERROR / CRITICAL              ║
║  - How each layer talks to the next using structured data                  ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp builds a ticket routing agent.                                  ║
║  Without structured contracts between layers:                             ║
║  Layer 1 returns "Priority: HIGH" (string) →                             ║
║  Layer 2 does result.split(":")[1].strip() → crashes in production.      ║
║  With Pydantic: every layer receives and returns validated typed data.    ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv pydantic                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, logging, sys, time
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Optional, List

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

# ── Production logging setup ───────────────────────────────────────────────
logging.basicConfig(
    level   = logging.DEBUG,
    format  = "%(asctime)s | %(levelname)-8s | %(name)-20s | %(message)s",
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("cognitive_agent.log", mode="w"),
    ]
)

# Each cognitive layer has its own named logger
perception_log = logging.getLogger("Perception")
memory_log     = logging.getLogger("Memory")
decision_log   = logging.getLogger("Decision")
action_log     = logging.getLogger("Action")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: 4 Cognitive Layers
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Agent Cognitive Architecture")

print("""
  PERCEPTION LAYER
  ────────────────
  Takes raw input (text, ticket, email)
  Extracts structured information
  Output: PerceptionOutput (Pydantic model)
        ↓
  MEMORY LAYER
  ────────────
  Receives PerceptionOutput
  Queries past context (conversation history, vector DB)
  Adds relevant past context to the current situation
  Output: MemoryOutput (Pydantic model)
        ↓
  DECISION LAYER
  ──────────────
  Receives MemoryOutput (perception + context)
  Decides what action to take
  Plans the sequence of steps
  Output: DecisionOutput (Pydantic model)
        ↓
  ACTION LAYER
  ────────────
  Receives DecisionOutput
  Executes the decision (call API, update DB, send email)
  Returns ActionResult (Pydantic model)

  WHY THIS MATTERS:
  Each layer is independently testable.
  Each layer has typed input and output.
  Each layer can be swapped without breaking others.
  This is the architecture behind every production agent.
""")


# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Define Pydantic contracts for each layer
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 1 — Pydantic Contracts Between Layers")

# ── Layer 1 output ────────────────────────────────────────────────────────
class PerceptionOutput(BaseModel):
    """What the Perception layer extracts from raw input."""
    ticket_id:    str  = Field(description="Ticket identifier")
    customer:     str  = Field(description="Customer name")
    issue_type:   str  = Field(description="Login / Billing / Performance / Integration / Data / Feature / Other")
    urgency:      str  = Field(description="CRITICAL / HIGH / MEDIUM / LOW")
    key_entities: List[str] = Field(description="Key entities mentioned: names, IDs, amounts, dates")
    sentiment:    str  = Field(description="Frustrated / Neutral / Satisfied")
    is_repeat:    bool = Field(description="True if customer mentions this is a repeated issue")

# ── Layer 2 output ────────────────────────────────────────────────────────
class MemoryOutput(BaseModel):
    """What the Memory layer adds to the perception."""
    perception:         PerceptionOutput
    past_interactions:  int    = Field(description="Number of past tickets from this customer")
    customer_tier:      str    = Field(description="Tier based on history: Platinum / Gold / Silver / New")
    previous_issues:    List[str] = Field(description="Recent issue types from this customer")
    escalation_history: bool   = Field(description="True if this customer was escalated before")
    context_summary:    str    = Field(description="One sentence summary of customer history")

# ── Layer 3 output ────────────────────────────────────────────────────────
class DecisionOutput(BaseModel):
    """What the Decision layer plans."""
    memory:          MemoryOutput
    action:          str  = Field(description="immediate_resolve / escalate / schedule_callback / auto_reply")
    assign_to:       str  = Field(description="Level-1 / Level-2 / Engineering / Finance / IT-Ops")
    sla_hours:       int  = Field(description="Resolution deadline in hours from now")
    response_tone:   str  = Field(description="Empathetic / Professional / Urgent / Standard")
    draft_reply:     str  = Field(description="Draft reply to send the customer")
    reasoning:       str  = Field(description="One sentence explaining why this decision was made")

# ── Layer 4 output ────────────────────────────────────────────────────────
class ActionResult(BaseModel):
    """What the Action layer executed."""
    decision:        DecisionOutput
    actions_taken:   List[str] = Field(description="List of actions executed")
    ticket_updated:  bool  = Field(description="Whether ticket system was updated")
    notification_sent: bool = Field(description="Whether team was notified")
    timestamp:       str   = Field(description="When actions were completed")

print("  4 Pydantic models defined:")
for model in [PerceptionOutput, MemoryOutput, DecisionOutput, ActionResult]:
    fields = list(model.model_fields.keys())
    print(f"  {model.__name__:<22} → {', '.join(fields)}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2: Implement each cognitive layer
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 2 — Implement the 4 Layers")

# ── LAYER 1: Perception ───────────────────────────────────────────────────
def perception_layer(raw_ticket: str, ticket_id: str) -> PerceptionOutput:
    perception_log.info(f"Processing ticket {ticket_id}")
    perception_log.debug(f"Raw input: {raw_ticket[:100]}")

    parser = JsonOutputParser(pydantic_object=PerceptionOutput)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are the Perception module of TechCorp's support AI.\n"
         "Extract structured information from the raw ticket.\n\n"
         "{format_instructions}"),
        ("human", "Ticket ID: {ticket_id}\nRaw ticket: {ticket}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain  = prompt | llm | parser
    result = chain.invoke({"ticket_id": ticket_id, "ticket": raw_ticket})
    output = PerceptionOutput(**result)

    perception_log.info(
        f"Perceived: type={output.issue_type} urgency={output.urgency} "
        f"repeat={output.is_repeat} sentiment={output.sentiment}"
    )
    return output


# ── LAYER 2: Memory ───────────────────────────────────────────────────────
def memory_layer(perception: PerceptionOutput) -> MemoryOutput:
    memory_log.info(f"Looking up history for {perception.customer}")

    # In production: query your CRM/ticketing DB here
    # For demo: simulate with realistic TechCorp data
    customer_history = {
        "Priya Sharma":   {"past": 3, "tier": "Gold",     "issues": ["Login", "Performance"], "escalated": True},
        "Sanjay Gupta":   {"past": 8, "tier": "Platinum", "issues": ["Billing", "Billing", "Integration"], "escalated": True},
        "Arun Kumar":     {"past": 1, "tier": "Silver",   "issues": ["Feature"], "escalated": False},
        "Meena Krishnan": {"past": 5, "tier": "Gold",     "issues": ["Data", "Performance", "Login"], "escalated": True},
    }

    history = customer_history.get(
        perception.customer,
        {"past": 0, "tier": "New", "issues": [], "escalated": False}
    )

    output = MemoryOutput(
        perception         = perception,
        past_interactions  = history["past"],
        customer_tier      = history["tier"],
        previous_issues    = history["issues"],
        escalation_history = history["escalated"],
        context_summary    = (
            f"{perception.customer} is a {history['tier']} customer with "
            f"{history['past']} past tickets. "
            f"{'Previously escalated.' if history['escalated'] else 'No escalations.'}"
        )
    )

    memory_log.info(
        f"Memory: tier={output.customer_tier} past={output.past_interactions} "
        f"escalated={output.escalation_history}"
    )
    return output


# ── LAYER 3: Decision ─────────────────────────────────────────────────────
def decision_layer(memory: MemoryOutput) -> DecisionOutput:
    decision_log.info("Making routing decision")

    parser = JsonOutputParser(pydantic_object=DecisionOutput)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are the Decision module of TechCorp's support AI.\n"
         "Make a routing and response decision based on the context.\n\n"
         "Customer context:\n"
         "- Tier: {tier}\n"
         "- Past tickets: {past}\n"
         "- Escalation history: {escalated}\n"
         "- Current issue: {issue_type} ({urgency})\n"
         "- Is repeat issue: {is_repeat}\n"
         "- Context: {context}\n\n"
         "{format_instructions}"),
        ("human", "Make the decision for ticket {ticket_id}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain  = prompt | llm | parser
    result = chain.invoke({
        "tier":      memory.customer_tier,
        "past":      memory.past_interactions,
        "escalated": memory.escalation_history,
        "issue_type":memory.perception.issue_type,
        "urgency":   memory.perception.urgency,
        "is_repeat": memory.perception.is_repeat,
        "context":   memory.context_summary,
        "ticket_id": memory.perception.ticket_id,
    })

    output = DecisionOutput(memory=memory, **result)
    decision_log.info(
        f"Decision: action={output.action} assign={output.assign_to} "
        f"sla={output.sla_hours}h tone={output.response_tone}"
    )
    return output


# ── LAYER 4: Action ───────────────────────────────────────────────────────
def action_layer(decision: DecisionOutput) -> ActionResult:
    action_log.info(f"Executing: {decision.action}")

    actions_taken = []

    # Simulate actions (in production: call real APIs)
    action_log.debug("Updating ticket in CRM...")
    actions_taken.append(f"Ticket {decision.memory.perception.ticket_id} assigned to {decision.assign_to}")
    action_log.debug(f"Set SLA: {decision.sla_hours} hours")
    actions_taken.append(f"SLA set: {decision.sla_hours} hours")

    if decision.action in ("escalate", "immediate_resolve"):
        action_log.warning(f"ESCALATION triggered for {decision.memory.perception.ticket_id}")
        actions_taken.append(f"Escalation notification sent to {decision.assign_to}")

    actions_taken.append(f"Reply drafted with tone: {decision.response_tone}")

    output = ActionResult(
        decision           = decision,
        actions_taken      = actions_taken,
        ticket_updated     = True,
        notification_sent  = decision.action in ("escalate", "immediate_resolve"),
        timestamp          = time.strftime("%Y-%m-%d %H:%M:%S"),
    )

    action_log.info(f"Actions completed: {len(actions_taken)} steps")
    return output


# ══════════════════════════════════════════════════════════════════════════
# STEP 3: Run the full pipeline
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 3 — Run Full Cognitive Pipeline")

test_tickets = [
    ("TKT-001", "Priya Sharma",
     "URGENT: Cannot login after SSO change. Client demo in 2 hours. "
     "This happened before last month too — same issue!"),

    ("TKT-014", "Sanjay Gupta",
     "EMERGENCY: Our entire team of 12 is locked out. Cannot work at all. "
     "Billing system error has suspended our account. Third time this quarter!"),
]

for ticket_id, customer, description in test_tickets:
    print(f"\n  {'─'*55}")
    print(f"  Processing: {ticket_id} — {customer}")
    print(f"  {'─'*55}\n")

    full_ticket = f"From: {customer}\n\n{description}"

    # Run all 4 layers
    perception = perception_layer(full_ticket, ticket_id)
    memory     = memory_layer(perception)
    decision   = decision_layer(memory)
    result     = action_layer(decision)

    # Display result
    print(f"\n  PIPELINE RESULT:")
    print(f"  Issue type:    {perception.issue_type}")
    print(f"  Urgency:       {perception.urgency}")
    print(f"  Customer tier: {memory.customer_tier}")
    print(f"  Decision:      {decision.action}")
    print(f"  Assign to:     {decision.assign_to}")
    print(f"  SLA:           {decision.sla_hours} hours")
    print(f"  Tone:          {decision.response_tone}")
    print(f"  Reasoning:     {decision.reasoning}")
    print(f"\n  Draft Reply:")
    print("  " + "\n  ".join(decision.draft_reply.split("\n")))
    print(f"\n  Actions taken: {len(result.actions_taken)}")
    for action in result.actions_taken:
        print(f"    ✓ {action}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 4: Show the log file
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 4 — Inspect Production Log")

print("  cognitive_agent.log contains:\n")
with open("cognitive_agent.log") as f:
    lines = f.readlines()

for line in lines[:20]:
    print(f"  {line.rstrip()}")

if len(lines) > 20:
    print(f"  ... ({len(lines) - 20} more lines)")

print(f"\n  Total log entries: {len(lines)}")
print("  In production: this log ships to CloudWatch/Datadog/ELK for monitoring\n")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — Cognitive Architecture Pattern")

print("""  4-LAYER PATTERN (use for every production agent):

  raw_input → Perception → PerceptionOutput (Pydantic)
                     ↓
              Memory → MemoryOutput (Pydantic)
                     ↓
              Decision → DecisionOutput (Pydantic)
                     ↓
              Action → ActionResult (Pydantic)

  BENEFITS:
  ✓ Each layer independently testable
  ✓ Typed contracts — no silent failures
  ✓ Named loggers — trace exactly where errors occur
  ✓ Swap any layer without breaking others
  ✓ Production logs for every step

  LOGGING LEVELS:
  DEBUG    → verbose detail for development
  INFO     → normal operation events
  WARNING  → unexpected but handled (escalation triggers)
  ERROR    → something failed but system continues
  CRITICAL → system cannot continue

  Next: D9_5_full_agent_pipeline.py
  → Combine memory + cognitive layers → Full TechCorp support agent
""")
