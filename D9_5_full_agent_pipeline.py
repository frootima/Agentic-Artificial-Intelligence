"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 9 · FILE 5 of 5                                            ║
║  Topic: Full TechCorp Support Agent — Memory + Cognition Combined          ║
║  Time:  0:50 to 1:00 (10 minutes)                                          ║
║  Run:   python D9_5_full_agent_pipeline.py                                 ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Combining ConversationMemory with Cognitive Architecture                ║
║  - A complete support agent that remembers AND reasons                    ║
║  - Sequential multi-turn conversation with full state                     ║
║  - Production artifact: conversation log saved to JSON                   ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp's support agent needs to:                                        ║
║  1. Remember the full conversation with the customer                       ║
║  2. Classify and route intelligently on every message                     ║
║  3. Draft appropriate replies matching customer tier and history           ║
║  4. Log everything for audit trail                                         ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv pydantic                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, json, time, logging, sys
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import List, Dict, Any

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)-8s | %(name)-15s | %(message)s",
    handlers = [
        logging.FileHandler("support_agent.log", mode="w"),
    ]
)
log = logging.getLogger("SupportAgent")

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser, StrOutputParser
from langchain_core.messages import HumanMessage, AIMessage

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.3)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# Full Agent Class — Memory + Cognitive Architecture
# ══════════════════════════════════════════════════════════════════════════

class TechCorpSupportAgent:
    """
    Production TechCorp Support Agent.
    Combines ConversationBufferMemory + 4-layer cognitive architecture.
    Every interaction is logged and saved.
    """

    class TurnDecision(BaseModel):
        response:      str = Field(description="Agent reply to the customer")
        next_action:   str = Field(description="continue / escalate / resolve / transfer")
        assign_team:   str = Field(description="Level-1 / Level-2 / Engineering / Finance / None")
        sentiment:     str = Field(description="Current customer sentiment: Frustrated/Neutral/Improving/Satisfied")
        resolution:    str = Field(description="Brief description of what was done or next step")

    def __init__(self, customer_name: str, ticket_id: str, customer_tier: str = "Silver"):
        self.customer_name  = customer_name
        self.ticket_id      = ticket_id
        self.customer_tier  = customer_tier
        self.conversation   = []   # full history as dicts
        self.lc_messages    = []   # LangChain message objects
        self.turn_number    = 0
        self.status         = "open"
        self.assigned_team  = "Level-1"

        self.parser = JsonOutputParser(pydantic_object=self.TurnDecision)
        log.info(f"Agent started: {ticket_id} | Customer: {customer_name} | Tier: {customer_tier}")

    def respond(self, customer_message: str) -> str:
        self.turn_number += 1
        log.info(f"Turn {self.turn_number}: Customer says: {customer_message[:80]}")

        # Build conversation history for context
        history_text = ""
        for turn in self.conversation:
            history_text += f"Customer: {turn['customer']}\nAgent: {turn['agent']}\n\n"

        prompt = ChatPromptTemplate.from_messages([
            ("system",
             f"You are a TechCorp India support agent.\n"
             f"Ticket ID: {self.ticket_id}\n"
             f"Customer: {self.customer_name} (Tier: {self.customer_tier})\n"
             f"Current status: {self.status}\n"
             f"Assigned team: {self.assigned_team}\n"
             f"Turn number: {self.turn_number}\n\n"
             f"CONVERSATION HISTORY:\n{history_text if history_text else 'New conversation.'}\n\n"
             f"GUIDELINES:\n"
             f"- Platinum/Gold customers: more empathetic, faster SLA commitments\n"
             f"- Silver/New customers: standard professional tone\n"
             f"- If issue repeats (turn > 2 and same topic): escalate\n"
             f"- Always acknowledge what customer said before responding\n\n"
             f"{self.parser.get_format_instructions()}"),
            ("human", f"Customer message: {customer_message}")
        ])

        chain  = prompt | llm | self.parser
        result = chain.invoke({})

        decision = self.TurnDecision(**result)

        # Update state
        self.assigned_team = decision.assign_team if decision.assign_team != "None" else self.assigned_team
        if decision.next_action == "resolve":
            self.status = "resolved"
        elif decision.next_action == "escalate":
            self.status = "escalated"

        # Save to history
        self.conversation.append({
            "turn":            self.turn_number,
            "customer":        customer_message,
            "agent":           decision.response,
            "next_action":     decision.next_action,
            "assign_team":     decision.assign_team,
            "sentiment":       decision.sentiment,
            "resolution":      decision.resolution,
        })

        log.info(
            f"Turn {self.turn_number} complete: "
            f"action={decision.next_action} team={decision.assign_team} "
            f"sentiment={decision.sentiment}"
        )
        return decision.response

    def save_transcript(self, filepath: str = None):
        """Save full conversation to JSON."""
        if not filepath:
            filepath = f"transcript_{self.ticket_id}.json"
        transcript = {
            "ticket_id":     self.ticket_id,
            "customer":      self.customer_name,
            "tier":          self.customer_tier,
            "status":        self.status,
            "total_turns":   self.turn_number,
            "assigned_team": self.assigned_team,
            "conversation":  self.conversation,
            "saved_at":      time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with open(filepath, "w") as f:
            json.dump(transcript, f, indent=2)
        log.info(f"Transcript saved: {filepath}")
        return filepath

    def summary(self):
        """Print conversation summary."""
        print(f"\n  TICKET SUMMARY: {self.ticket_id}")
        print(f"  Customer:    {self.customer_name} ({self.customer_tier})")
        print(f"  Status:      {self.status}")
        print(f"  Turns:       {self.turn_number}")
        print(f"  Final team:  {self.assigned_team}")
        if self.conversation:
            print(f"  Final sentiment: {self.conversation[-1].get('sentiment')}")


# ══════════════════════════════════════════════════════════════════════════
# DEMO: Full multi-turn support conversation
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO — Full Support Conversation: Priya Sharma (Gold)")

agent = TechCorpSupportAgent(
    customer_name  = "Priya Sharma",
    ticket_id      = "TKT-2025-0847",
    customer_tier  = "Gold"
)

# Simulate realistic multi-turn support conversation
conversation_script = [
    "Hi, I cannot login to the TechCorp portal. I reset my password but it still doesn't work.",
    "I tried both Chrome and Firefox. Same error: 'Invalid credentials' even with the new password.",
    "I also tried from my mobile phone. Same issue. My employee ID is EMP-4521.",
    "This is very urgent — I have a presentation to the CEO in 45 minutes and my slides are in the portal.",
    "Thank you for escalating. Can you also tell me how long the resolution will take?",
]

print(f"  Ticket: {agent.ticket_id}")
print(f"  Customer: {agent.customer_name} ({agent.customer_tier} tier)\n")
print("  " + "─"*55)

for i, message in enumerate(conversation_script, 1):
    print(f"\n  [Turn {i}] Priya: {message}")
    response = agent.respond(message)
    print(f"  [Turn {i}] Agent: {response}")
    print()
    time.sleep(0.3)  # brief pause between turns for readability

# Save transcript
transcript_file = agent.save_transcript()
agent.summary()

print(f"\n  ✓ Transcript saved: {transcript_file}")
print(f"  ✓ Log saved: support_agent.log\n")


# ══════════════════════════════════════════════════════════════════════════
# SECOND DEMO: Different customer, different outcome
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — Arun Kumar (Silver) — Feature Request")

agent2 = TechCorpSupportAgent(
    customer_name  = "Arun Kumar",
    ticket_id      = "TKT-2025-0849",
    customer_tier  = "Silver"
)

feature_conversation = [
    "Hi, I wanted to suggest adding a dark mode to the web portal.",
    "I work late nights and the bright white screen is tiring. Many colleagues want this too.",
    "Any timeline when this might be available?",
]

print(f"  Ticket: {agent2.ticket_id}")
print(f"  Customer: {agent2.customer_name} ({agent2.customer_tier} tier)\n")
print("  " + "─"*55)

for i, message in enumerate(feature_conversation, 1):
    print(f"\n  [Turn {i}] Arun: {message}")
    response = agent2.respond(message)
    print(f"  [Turn {i}] Agent: {response}")
    print()

agent2.summary()


# ══════════════════════════════════════════════════════════════════════════
# Show what was saved
# ══════════════════════════════════════════════════════════════════════════
sep("Production Artifacts Created")

print(f"  {transcript_file}  — Full conversation transcript (JSON)")
print(f"  support_agent.log  — Every decision logged\n")

# Show first few lines of transcript
with open(transcript_file) as f:
    data = json.load(f)

print(f"  Transcript preview:")
print(f"  Ticket:   {data['ticket_id']}")
print(f"  Status:   {data['status']}")
print(f"  Turns:    {data['total_turns']}")
print(f"  Team:     {data['assigned_team']}")
print(f"  Turns breakdown:")
for turn in data['conversation']:
    print(f"    Turn {turn['turn']}: sentiment={turn['sentiment']} action={turn['next_action']}")


# ══════════════════════════════════════════════════════════════════════════
# DAY 9 COMPLETE
# ══════════════════════════════════════════════════════════════════════════
sep("DAY 9 COMPLETE — What You Built")

print("""  File 1 (D9_1): ConversationBufferMemory — stores everything
  File 2 (D9_2): SummaryMemory + WindowMemory — smart context management
  File 3 (D9_3): VectorStoreRetrieverMemory — semantic past retrieval
  File 4 (D9_4): Cognitive architecture — Perception → Memory → Decision → Action
  File 5 (D9_5): Full production agent — memory + cognition combined

  Artifacts:
  → transcript_TKT-2025-0847.json  (full conversation log)
  → support_agent.log               (production audit trail)
  → cognitive_agent.log             (D9_4 logs)

  Day 10 preview (Section 2.2 complete):
  → Naive RAG end-to-end — load HR policy, chunk, embed, store, retrieve, answer
  → RetrievalQA chain — the full production pattern
  → Source citations — show exactly which document chunk answered the question
  → Hallucination test — prove RAG is grounded, no hallucinations
""")
