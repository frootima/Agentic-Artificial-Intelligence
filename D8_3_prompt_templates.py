"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 8 · FILE 3 of 5                                            ║
║  Topic: Prompt Templates — Typed, Reusable, Production-Grade               ║
║  Time:  0:25 to 0:35 (10 minutes)                                          ║
║  Run:   python D8_3_prompt_templates.py                                    ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - ChatPromptTemplate — typed variables, shared across team                ║
║  - System prompt design — role + boundary + format + tone                  ║
║  - .partial() — pre-fill some variables, leave others open                 ║
║  - SequentialChain — output of step 1 feeds into step 2                   ║
║  - RunnablePassthrough — pass original input to next step                  ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  TechCorp needs two things for every support ticket:                        ║
║  1. Classify the ticket (priority, category)                               ║
║  2. Auto-draft a professional reply to the customer                        ║
║  Without sequential chains — two separate API calls with no connection.    ║
║  With LCEL sequential chain — one pipeline, output feeds the next step.   ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-core openai     ║
║           python-dotenv                                                     ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os
from pathlib import Path
from datetime import date
from dotenv import load_dotenv

for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        break

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough, RunnableLambda

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════
# CONCEPT: Prompt Template vs hardcoded string
# ══════════════════════════════════════════════════════════════════════════
sep("CONCEPT — Template vs Hardcoded String")

print("""  HARDCODED (bad in production):
    prompt = f"You are a TechCorp HR advisor. Answer: {question}"
    # Cannot test without calling LLM
    # Cannot version control easily
    # Variables not validated — typo causes silent failure

  PROMPT TEMPLATE (production standard):
    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a TechCorp HR advisor..."),
        ("human",  "{question}")
    ])
    # Variables validated at template level
    # Testable independently from LLM
    # Team shares the same template object
    # Version controlled as code
""")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 1: HR Policy Advisor — boundary enforcement
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 1 — HR Policy Advisor with Strict Boundaries")

hr_advisor_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are the official HR policy advisor for TechCorp India.\n\n"
     "STRICT RULES:\n"
     "1. ONLY answer questions that are explicitly covered in TechCorp policy.\n"
     "2. If a question is NOT covered, say exactly: "
     "'This topic is not covered in the current HR policy. Please contact hr@techcorp.in'\n"
     "3. Always cite the relevant section number (e.g., Section 1.2).\n"
     "4. Maximum 3 sentences. Be concise.\n"
     "5. Never speculate or add information not in official policy.\n\n"
     "Today's date: {today}"),
    ("human", "{question}")
])

hr_chain = hr_advisor_prompt | llm | StrOutputParser()

questions = [
    ("In policy",     "How many sick days do I get per year?"),
    ("In policy",     "Can I work from home every day?"),
    ("In policy",     "How many days notice do I need to give when resigning?"),
    ("NOT in policy", "What is the stock option vesting schedule?"),
    ("NOT in policy", "Can I take a sabbatical for 3 months?"),
]

print("  Testing boundary enforcement:\n")
for tag, question in questions:
    answer = hr_chain.invoke({
        "today":    date.today().isoformat(),
        "question": question
    })
    print(f"  [{tag}] Q: {question}")
    print(f"         A: {answer[:120]}")
    print()

print("  KEY OBSERVATION:")
print("  Questions in policy → cited with section number")
print("  Questions NOT in policy → exact boundary message")
print("  The system prompt ENFORCES this — no code needed\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 2: .partial() — pre-fill some variables
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 2 — .partial() to Pre-fill Variables")

print("""  Use case: today's date never changes within a session.
  Pre-fill it once so every invoke() only needs the question.\n""")

# Pre-fill today's date — only question remains as variable
hr_chain_partial = (
    hr_advisor_prompt.partial(today=date.today().isoformat())
    | llm
    | StrOutputParser()
)

answer = hr_chain_partial.invoke({"question": "What is the notice period for resignation?"})
print(f"  Q: What is the notice period for resignation?")
print(f"  A: {answer}\n")
print("  ✓ Only {question} was passed — {today} was pre-filled\n")


# ══════════════════════════════════════════════════════════════════════════
# DEMO 3: Sequential Chain — classify THEN draft reply
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 3 — Sequential Chain: Classify → Draft Reply")

print("""  Real workflow at TechCorp:
  Step 1: Classify the ticket (priority, category, SLA)
  Step 2: Use classification to draft an appropriate customer reply
  The output of Step 1 feeds directly into Step 2.\n""")

# Step 1: Classify the ticket
classify_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a TechCorp support analyst. "
     "Classify the ticket. "
     "Output format: Category: X | Priority: Y | SLA: Z hours"),
    ("human", "Ticket: {ticket}")
])
classify_chain = classify_prompt | llm | StrOutputParser()

# Step 2: Draft a reply using the classification
reply_prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior TechCorp support engineer writing customer replies.\n"
     "Write a professional, empathetic reply.\n"
     "The ticket has been classified as: {classification}\n"
     "Use this to set the right tone and timeline in your reply.\n"
     "Sign off as: TechCorp Support Team"),
    ("human",
     "Customer: {customer}\n"
     "Original ticket: {ticket}\n\n"
     "Write the reply now.")
])
reply_chain = reply_prompt | llm | StrOutputParser()

# Sequential chain: classification output used in reply chain
def run_sequential(inputs):
    ticket       = inputs["ticket"]
    customer     = inputs["customer"]

    # Step 1 — classify
    classification = classify_chain.invoke({"ticket": ticket})
    print(f"  Step 1 — Classification: {classification}")

    # Step 2 — draft reply using classification
    reply = reply_chain.invoke({
        "ticket":         ticket,
        "customer":       customer,
        "classification": classification,
    })
    return {
        "classification": classification,
        "reply":          reply,
    }

test_case = {
    "customer": "Priya Sharma",
    "ticket":   "Cannot login to portal after password reset. I have a client demo in 2 hours. Very urgent!"
}

print("\n  Running sequential pipeline...\n")
result = run_sequential(test_case)

print(f"\n  Step 2 — Drafted Reply:\n")
print("  " + "\n  ".join(result["reply"].split("\n")))


# ══════════════════════════════════════════════════════════════════════════
# DEMO 4: Router pattern — different chains for different inputs
# ══════════════════════════════════════════════════════════════════════════
sep("DEMO 4 — Router: Different Chain for Different Input")

print("""  TechCorp has specialist chains:
  - HR questions   → HR policy advisor chain
  - IT questions   → IT support chain
  - Billing questions → Finance chain
  Router detects the topic and sends to the right chain.\n""")

hr_chain_router = (
    ChatPromptTemplate.from_messages([
        ("system", "You are the TechCorp HR advisor. Answer HR policy questions only. Cite section numbers."),
        ("human",  "{query}")
    ]) | llm | StrOutputParser()
)

it_chain_router = (
    ChatPromptTemplate.from_messages([
        ("system", "You are the TechCorp IT helpdesk. Answer IT and technical questions only."),
        ("human",  "{query}")
    ]) | llm | StrOutputParser()
)

billing_chain_router = (
    ChatPromptTemplate.from_messages([
        ("system", "You are the TechCorp Finance team. Answer billing and invoice questions only."),
        ("human",  "{query}")
    ]) | llm | StrOutputParser()
)

# Router: detect topic first
router_prompt = ChatPromptTemplate.from_messages([
    ("system", "Classify this query into one word: HR / IT / Billing / Other"),
    ("human",  "{query}")
])
router_chain = router_prompt | llm | StrOutputParser()

def route_and_answer(query: str) -> str:
    """Route query to appropriate specialist chain."""
    topic = router_chain.invoke({"query": query}).strip().upper()
    print(f"  Router detected topic: {topic}")

    if "HR" in topic:
        return hr_chain_router.invoke({"query": query})
    elif "IT" in topic or "TECH" in topic:
        return it_chain_router.invoke({"query": query})
    elif "BILLING" in topic or "FINANC" in topic:
        return billing_chain_router.invoke({"query": query})
    else:
        return "Please contact support@techcorp.in for assistance."

test_queries = [
    "How many annual leave days do I get?",
    "My laptop screen is broken. How do I get a replacement?",
    "I was charged twice on my last invoice.",
]

for query in test_queries:
    print(f"\n  Query: {query}")
    answer = route_and_answer(query)
    print(f"  Answer: {answer[:120]}")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("SUMMARY")

print("""  PROMPT TEMPLATE RULES:
  1. Always use ChatPromptTemplate — never f-strings for production prompts
  2. System prompt = role + boundary + format + tone (all four)
  3. Use .partial() to pre-fill variables that don't change per call
  4. Sequential chains: output of step N feeds input of step N+1
  5. Router pattern: classify first, then route to specialist chain

  Next file: D8_4_document_loaders.py
  → Load real TechCorp HR policy PDF and support tickets CSV
  → Chunk intelligently for RAG
""")
