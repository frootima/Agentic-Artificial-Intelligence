"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 8 · FILE 2 of 5                                            ║
║  Topic: Pydantic Structured Output                                          ║
║  Time:  0:12 to 0:25 (13 minutes)                                          ║
║  Run:   python D8_2_pydantic_output.py                                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - Why raw text output breaks production systems                            ║
║  - Pydantic BaseModel — typed data contracts                               ║
║  - JsonOutputParser — converts LLM text to Python dict                    ║
║  - Field() — tells LLM exactly what each field means                       ║
║  - Save structured output to JSON file                                     ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp's ticket dashboard needs priority, category, and SLA             ║
║  as separate fields — not a paragraph of text.                             ║
║  Without Pydantic: result.split(",")[2] crashes when LLM changes format.  ║
║  With Pydantic: guaranteed dict structure every single time.               ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv pydantic                                            ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, json
from pathlib import Path
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from typing import Literal

# ── Load API key ───────────────────────────────────────────────────────────
for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: Why raw text breaks production
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Why Raw Text Breaks Production")

print("""  WITHOUT Pydantic (fragile):
    result   = chain.invoke({"ticket": "..."})
    # result = "Category: Login, Priority: HIGH, SLA: 4 hours"
    category = result.split(",")[0].split(":")[1].strip()
    # Works today. Breaks tomorrow when LLM says "The category is Login"

  WITH Pydantic (production-grade):
    result = chain.invoke({"ticket": "..."})
    # result = {"category": "Login", "priority": "HIGH", "sla_hours": 4}
    category = result["category"]
    # Always works. Validated. Typed. Guaranteed.
""")


# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Define the Pydantic model (data contract)
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 1 — Define the Data Contract (Pydantic Model)")

print("  This is the schema that the LLM MUST follow.\n")

class TicketAnalysis(BaseModel):
    """
    Structured analysis of a TechCorp support ticket.
    Every field has a description — this becomes the LLM's instruction.
    """
    category: str = Field(
        description="Ticket category. Must be one of: Login / Billing / Performance / Integration / Data / Feature / Other"
    )
    priority: str = Field(
        description="Priority level. Must be one of: CRITICAL / HIGH / MEDIUM / LOW"
    )
    sentiment: str = Field(
        description="Customer sentiment based on tone. One of: Frustrated / Neutral / Satisfied"
    )
    sla_hours: int = Field(
        description="Maximum resolution time in hours. Use: CRITICAL=2, HIGH=4, MEDIUM=8, LOW=24"
    )
    needs_escalation: bool = Field(
        description="True if this requires engineering team involvement. False if Level 1 support can handle."
    )
    one_line_summary: str = Field(
        description="One clear sentence describing the core issue and its business impact."
    )
    recommended_team: str = Field(
        description="Team to assign this to. One of: Level-1-Support / Engineering / Finance / IT-Ops"
    )

print("  TicketAnalysis fields:")
for name, field in TicketAnalysis.model_fields.items():
    print(f"    {name:<22} → {field.description[:55]}...")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2: Build the chain with JsonOutputParser
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 2 — Build the Chain")

parser = JsonOutputParser(pydantic_object=TicketAnalysis)

# format_instructions tells LLM exactly what JSON structure to return
format_instructions = parser.get_format_instructions()
print("  format_instructions (injected into system prompt):")
print(f"  {format_instructions[:200]}...\n")

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior support analyst at TechCorp India.\n"
     "Analyse the support ticket and return structured JSON.\n"
     "Be precise — the output feeds directly into our ticketing dashboard.\n\n"
     "{format_instructions}"),
    ("human",
     "Analyse this ticket:\n\n"
     "Ticket ID: {ticket_id}\n"
     "Description: {description}\n"
     "Customer: {customer}")
]).partial(format_instructions=format_instructions)

chain = prompt | llm | parser
print("  Chain ready: prompt | llm | JsonOutputParser\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 3: Run on real TechCorp tickets
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 3 — Classify Real TechCorp Tickets")

real_tickets = [
    {
        "ticket_id":   "TKT-001",
        "customer":    "Priya Sharma",
        "description": "Cannot login to the portal after password reset yesterday. "
                       "I have tried 3 times. Very urgent — I have a client demo in 2 hours."
    },
    {
        "ticket_id":   "TKT-005",
        "customer":    "Meena Krishnan",
        "description": "30 customer records were deleted accidentally during a batch update operation "
                       "this morning. We need immediate data restoration. This is affecting live customers."
    },
    {
        "ticket_id":   "TKT-014",
        "customer":    "Sanjay Gupta",
        "description": "Our entire team of 12 people is locked out of the account due to a "
                       "billing system error. We cannot work at all. This is a business emergency."
    },
    {
        "ticket_id":   "TKT-010",
        "customer":    "Arun Kumar",
        "description": "It would be nice to have a dark mode option in the web application. "
                       "Not urgent at all, just a suggestion for the product team."
    },
]

all_results = []

for ticket_data in real_tickets:
    result = chain.invoke(ticket_data)
    all_results.append({**ticket_data, **result})

    print(f"  ── {ticket_data['ticket_id']} — {ticket_data['customer']} ──")
    print(f"  Category:         {result.get('category')}")
    print(f"  Priority:         {result.get('priority')}")
    print(f"  Sentiment:        {result.get('sentiment')}")
    print(f"  SLA (hours):      {result.get('sla_hours')}")
    print(f"  Escalate:         {result.get('needs_escalation')}")
    print(f"  Assign to:        {result.get('recommended_team')}")
    print(f"  Summary:          {result.get('one_line_summary')}")
    print()


# ══════════════════════════════════════════════════════════════════════════
# STEP 4: Save to JSON (production artifact)
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 4 — Save to JSON File")

output_file = Path("ticket_classifications.json")
with open(output_file, "w") as f:
    json.dump(all_results, f, indent=2)

print(f"  ✓ Saved to: {output_file}")
print(f"  Open the file — this is what your ticketing dashboard reads.\n")

# Analysis
critical = [r for r in all_results if r.get("priority") == "CRITICAL"]
escalate = [r for r in all_results if r.get("needs_escalation")]

print(f"  Analysis of {len(all_results)} tickets:")
print(f"    CRITICAL:         {len(critical)}")
print(f"    Needs escalation: {len(escalate)}")
print(f"    Teams involved:   {set(r.get('recommended_team') for r in all_results)}")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY — Pydantic Pattern to Remember")

print("""  PATTERN (copy this for every project):

  from pydantic import BaseModel, Field
  from langchain_core.output_parsers import JsonOutputParser

  class MyOutput(BaseModel):
      field1: str  = Field(description="...")
      field2: int  = Field(description="...")
      field3: bool = Field(description="...")

  parser = JsonOutputParser(pydantic_object=MyOutput)
  prompt = ChatPromptTemplate.from_messages([
      ("system", "Instructions...\\n{format_instructions}"),
      ("human",  "{input}")
  ]).partial(format_instructions=parser.get_format_instructions())

  chain  = prompt | llm | parser
  result = chain.invoke({"input": "..."})
  # result is a validated Python dict — always

  Next file: D8_3_prompt_templates.py
  → Production system prompt patterns — HR advisor with boundary enforcement
""")
