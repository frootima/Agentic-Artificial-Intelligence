"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 8 — LangChain Architecture & LCEL                          ║
║  Agentic AI Engineering | Skillvane | Trainer: Vasanth                     ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  REAL-WORLD CONTEXT:                                                        ║
║  TechCorp India has 15 unclassified support tickets in a CSV.               ║
║  Their HR policy is a 8,500-char text document.                             ║
║  Goal: build a production LangChain pipeline that:                          ║
║    1. Classifies all 15 tickets with Pydantic structured output             ║
║    2. Loads and chunks the HR policy document                               ║
║    3. Answers HR questions from the policy using an LCEL chain              ║
║    4. Reports token usage and cost after every operation                    ║
║                                                                              ║
║  FILES NEEDED (in same folder):                                             ║
║    techcorp_hr_policy_2025.txt    -- HR policy document                     ║
║    techcorp_support_tickets.csv   -- 15 support tickets                     ║
║                                                                              ║
║  RUN_SECTION = 0  all sections                                              ║
║  RUN_SECTION = 1  LCEL basics -- first chain                               ║
║  RUN_SECTION = 2  Pydantic structured output -- ticket classifier          ║
║  RUN_SECTION = 3  Prompt templates -- typed, reusable                      ║
║  RUN_SECTION = 4  Document loaders -- HR policy + tickets CSV              ║
║  RUN_SECTION = 5  Full pipeline -- batch classify + cost report            ║
║                                                                              ║
║  INSTALL:                                                                   ║
║  pip install langchain langchain-openai langchain-community                ║
║              langchain-core openai tiktoken python-dotenv pydantic         ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, sys, json, time, logging
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv

# ── Logging setup (production standard) ───────────────────────────────────
logging.basicConfig(
    level  = logging.INFO,
    format = "%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("m2_d8_langchain.log", mode="a"),
    ]
)
log = logging.getLogger("M2_D8")

# ── Load .env robustly ─────────────────────────────────────────────────────
_here = Path(__file__).resolve().parent
for _candidate in [_here, _here.parent, _here.parent.parent]:
    _env = _candidate / ".env"
    if _env.exists():
        load_dotenv(dotenv_path=_env, override=True)
        log.info(f"Loaded .env from: {_env}")
        break

# ── Core imports ───────────────────────────────────────────────────────────
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate
from langchain_core.output_parsers import StrOutputParser, JsonOutputParser
from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

# ── Cost tracker (production requirement) ─────────────────────────────────
class CostTracker:
    """Track token usage and cost across all LLM calls."""
    GPT4O_MINI_INPUT  = 0.00000015   # $0.15 per 1M tokens
    GPT4O_MINI_OUTPUT = 0.00000060   # $0.60 per 1M tokens
    USD_TO_INR        = 83.0

    def __init__(self):
        self.calls           = 0
        self.input_tokens    = 0
        self.output_tokens   = 0

    def add(self, input_tok: int, output_tok: int):
        self.calls        += 1
        self.input_tokens  += input_tok
        self.output_tokens += output_tok

    def cost_usd(self) -> float:
        return (self.input_tokens  * self.GPT4O_MINI_INPUT +
                self.output_tokens * self.GPT4O_MINI_OUTPUT)

    def report(self) -> str:
        return (f"API calls: {self.calls} | "
                f"Tokens: {self.input_tokens:,} in + {self.output_tokens:,} out | "
                f"Cost: ${self.cost_usd():.4f} USD = Rs.{self.cost_usd()*self.USD_TO_INR:.2f}")

tracker = CostTracker()

# ── LLM setup ─────────────────────────────────────────────────────────────
api_key = os.environ.get("OPENAI_API_KEY","").strip()
if not api_key:
    log.error("OPENAI_API_KEY not found. Set it in .env")
    sys.exit(1)

llm = ChatOpenAI(
    model       = "gpt-4o-mini",
    temperature = 0,
    api_key     = api_key,
)
log.info("LLM initialised: gpt-4o-mini")

RUN_SECTION = 0

def sep(title: str):
    print(f"\n{'='*65}\n  {title}\n{'='*65}\n")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 1 — LCEL BASICS: First Chain
# ══════════════════════════════════════════════════════════════════════════
def section_1():
    sep("SECTION 1 — LCEL: Your First Production Chain")

    print("""  LCEL = LangChain Expression Language
  The pipe | operator composes components:
  prompt | llm | parser

  Every component is a Runnable.
  A chain is a RunnableSequence.
  You get: .invoke(), .stream(), .batch(), .ainvoke() for free.\n""")

    # ── Demo A: Simplest possible chain ───────────────────────────────
    print("── Demo A: Basic LCEL chain ────────────────────────────────")

    prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a senior support analyst at TechCorp India. "
                   "Be concise and professional."),
        ("human",  "Classify this support ticket in one word (Login/Billing/Performance/Integration/Other):\n\n{ticket}")
    ])

    chain = prompt | llm | StrOutputParser()

    test_tickets = [
        "Cannot login to the dashboard after the password reset yesterday.",
        "Invoice #INV-2025-0234 shows Rs.52,000 but our contract says Rs.48,000.",
        "API response time went from 200ms to 4 seconds after your latest deployment.",
    ]

    print("  Classifying 3 tickets:\n")
    for ticket in test_tickets:
        start = time.time()
        result = chain.invoke({"ticket": ticket})
        elapsed = time.time() - start
        print(f"  [{elapsed:.1f}s] {ticket[:55]}...")
        print(f"         → {result}\n")

    # ── Demo B: Streaming (how production chatbots work) ──────────────
    print("── Demo B: Streaming response (tokens appear live) ─────────")
    stream_prompt = ChatPromptTemplate.from_messages([
        ("system", "You are a helpful HR assistant at TechCorp India."),
        ("human",  "Explain our leave policy in 3 bullet points.")
    ])
    stream_chain = stream_prompt | llm | StrOutputParser()

    print("  HR Assistant (streaming): ", end="", flush=True)
    for chunk in stream_chain.stream({}):
        print(chunk, end="", flush=True)
    print("\n")

    # ── Demo C: Batch processing ──────────────────────────────────────
    print("── Demo C: Batch all 3 tickets simultaneously ───────────────")
    batch_inputs = [{"ticket": t} for t in test_tickets]

    start = time.time()
    results = chain.batch(batch_inputs, config={"max_concurrency": 3})
    elapsed = time.time() - start

    for ticket, result in zip(test_tickets, results):
        print(f"  {ticket[:50]}... → {result}")
    print(f"\n  Batch time: {elapsed:.1f}s (vs ~{len(test_tickets)*1.5:.1f}s sequential)")
    print("  Key: max_concurrency=3 sends all 3 requests in parallel\n")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 2 — PYDANTIC STRUCTURED OUTPUT
# ══════════════════════════════════════════════════════════════════════════
def section_2():
    sep("SECTION 2 — Pydantic Structured Output: No More String Parsing")

    print("""  Production systems need structured data, not raw text.
  Without Pydantic: response.content.split(",")[2] breaks when LLM
                    changes its output format.
  With Pydantic: validated, typed, guaranteed structure every time.\n""")

    # ── Define production Pydantic model ──────────────────────────────
    class TicketAnalysis(BaseModel):
        ticket_id:    str = Field(description="The ticket ID as provided")
        category:     str = Field(description="One of: Login/Billing/Performance/Integration/Data/Other")
        priority:     str = Field(description="One of: CRITICAL/HIGH/MEDIUM/LOW")
        sentiment:    str = Field(description="Customer sentiment: Frustrated/Neutral/Satisfied")
        summary:      str = Field(description="One sentence describing the core issue")
        sla_hours:    int = Field(description="Recommended resolution time in hours: CRITICAL=2, HIGH=4, MEDIUM=8, LOW=24")
        needs_escalation: bool = Field(description="True if this needs engineering team involvement")

    parser = JsonOutputParser(pydantic_object=TicketAnalysis)

    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a senior support analyst at TechCorp India.\n"
         "Analyse the support ticket and return structured JSON.\n"
         "{format_instructions}"),
        ("human",
         "Analyse this ticket:\n\nID: {ticket_id}\nDescription: {description}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser

    # ── Test on 3 real tickets ─────────────────────────────────────────
    real_tickets = [
        {"ticket_id": "TKT-001", "description": "Cannot login to portal after password reset. Tried 3 times. Very urgent — client demo in 2 hours."},
        {"ticket_id": "TKT-005", "description": "30 customer records deleted accidentally during batch update. Need immediate data restore."},
        {"ticket_id": "TKT-010", "description": "Request for dark mode in the web application. Not urgent, just a nice-to-have feature."},
    ]

    print("── Classifying 3 tickets with Pydantic validation ────────────")
    all_results = []

    for ticket_data in real_tickets:
        result = chain.invoke(ticket_data)
        all_results.append(result)

        print(f"\n  Ticket: {ticket_data['ticket_id']}")
        print(f"  Category:         {result.get('category')}")
        print(f"  Priority:         {result.get('priority')}")
        print(f"  Sentiment:        {result.get('sentiment')}")
        print(f"  SLA (hours):      {result.get('sla_hours')}")
        print(f"  Needs escalation: {result.get('needs_escalation')}")
        print(f"  Summary:          {result.get('summary')}")

    # Save to JSON (production artifact)
    output_path = Path("ticket_analysis_results.json")
    with open(output_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\n  ✓ Results saved to: {output_path}")

    # Summary statistics
    priorities = [r.get("priority") for r in all_results]
    escalations = sum(1 for r in all_results if r.get("needs_escalation"))
    print(f"\n  Summary: {len(all_results)} tickets | {escalations} need escalation")
    print(f"  Priority breakdown: {dict((p, priorities.count(p)) for p in set(priorities))}\n")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 3 — PROMPT TEMPLATES: Typed, Reusable, Testable
# ══════════════════════════════════════════════════════════════════════════
def section_3():
    sep("SECTION 3 — Prompt Templates: Production Best Practices")

    print("""  Hardcoded prompt strings are a maintenance nightmare.
  Prompt Templates are:
    - Versioned (like code)
    - Tested independently
    - Shared across the team
    - Type-checked at runtime\n""")

    # ── Template 1: HR policy advisor ─────────────────────────────────
    print("── Template 1: HR Policy Advisor ────────────────────────────")

    hr_advisor_prompt = ChatPromptTemplate.from_messages([
        ("system",
         """You are the official HR policy advisor for TechCorp India.
You only answer questions based on the company policy provided.
If a question is not covered in the policy, say exactly:
"This topic is not covered in the current HR policy. Please contact hr@techcorp.in"

Always cite the relevant section number (e.g., Section 1.1).
Keep answers concise — maximum 3 sentences.
Today's date: {current_date}"""),
        ("human", "{employee_question}")
    ])

    from datetime import date
    hr_chain = hr_advisor_prompt | llm | StrOutputParser()

    test_questions = [
        "How many sick days do I get per year?",
        "Can I work from home every day of the week?",
        "What is the stock option vesting schedule?",  # Not in policy
    ]

    for question in test_questions:
        answer = hr_chain.invoke({
            "current_date":       date.today().isoformat(),
            "employee_question":  question
        })
        print(f"  Q: {question}")
        print(f"  A: {answer[:120]}...")
        print()

    # ── Template 2: Support reply drafter ────────────────────────────
    print("── Template 2: Auto-draft support reply ─────────────────────")

    reply_prompt = ChatPromptTemplate.from_messages([
        ("system",
         """You are a senior customer support engineer at TechCorp India.
Draft professional, empathetic replies to support tickets.
Always:
- Acknowledge the impact on the customer
- Provide clear next steps
- Give a realistic resolution timeline based on priority: {priority}
- Sign off as "TechCorp Support Team" """),
        ("human",
         "Customer: {customer_name}\nIssue: {issue_description}\n\nDraft a reply.")
    ])

    reply_chain = reply_prompt | llm | StrOutputParser()

    reply = reply_chain.invoke({
        "priority":          "HIGH",
        "customer_name":     "Priya Sharma",
        "issue_description": "Cannot login to portal after password reset. Has a client demo in 2 hours."
    })
    print(f"  Drafted reply:\n\n{reply}\n")


# ══════════════════════════════════════════════════════════════════════════
# SECTION 4 — DOCUMENT LOADERS: Real Files, Real Data
# ══════════════════════════════════════════════════════════════════════════
def section_4():
    sep("SECTION 4 — Document Loaders: Load Real TechCorp Documents")

    # ── Check files exist ─────────────────────────────────────────────
    hr_path      = Path("techcorp_hr_policy_2025.txt")
    tickets_path = Path("techcorp_support_tickets.csv")

    for path in [hr_path, tickets_path]:
        if not path.exists():
            log.error(f"File not found: {path}. Run this from the module2 folder.")
            return

    from langchain_community.document_loaders import TextLoader
    from langchain_community.document_loaders.csv_loader import CSVLoader
    from langchain.text_splitter import RecursiveCharacterTextSplitter

    # ── Load HR Policy ─────────────────────────────────────────────────
    print("── Loading HR Policy Document ───────────────────────────────")
    hr_loader = TextLoader(str(hr_path), encoding="utf-8")
    hr_docs   = hr_loader.load()

    print(f"  File: {hr_path}")
    print(f"  Size: {hr_path.stat().st_size:,} bytes")
    print(f"  Content length: {len(hr_docs[0].page_content):,} characters")
    print(f"  Estimated tokens: ~{len(hr_docs[0].page_content)//4:,}\n")

    # ── Chunk the document ─────────────────────────────────────────────
    print("── Chunking with RecursiveCharacterTextSplitter ─────────────")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size    = 500,
        chunk_overlap = 50,
        separators    = ["\n\n", "\n", ". ", " ", ""]
    )
    chunks = splitter.split_documents(hr_docs)

    sizes = [len(c.page_content) for c in chunks]
    print(f"  Total chunks:    {len(chunks)}")
    print(f"  Avg chunk size:  {sum(sizes)//len(sizes)} chars")
    print(f"  Min chunk size:  {min(sizes)} chars")
    print(f"  Max chunk size:  {max(sizes)} chars")
    print(f"\n  First 3 chunks:\n")
    for i, chunk in enumerate(chunks[:3]):
        print(f"  Chunk {i}: [{len(chunk.page_content)} chars]")
        print(f"  {chunk.page_content[:100]}...")
        print()

    # ── Load Support Tickets CSV ──────────────────────────────────────
    print("── Loading Support Tickets CSV ──────────────────────────────")
    csv_loader = CSVLoader(
        file_path         = str(tickets_path),
        encoding          = "utf-8",
        csv_args          = {"delimiter": ","},
    )
    ticket_docs = csv_loader.load()

    print(f"  Loaded {len(ticket_docs)} ticket documents")
    print(f"\n  First ticket document:")
    print(f"  Content: {ticket_docs[0].page_content[:200]}")
    print(f"  Metadata: {ticket_docs[0].metadata}\n")

    # ── Load a web page ───────────────────────────────────────────────
    print("── Loading a live web page ───────────────────────────────────")
    try:
        from langchain_community.document_loaders import WebBaseLoader
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            web_loader = WebBaseLoader("https://docs.langchain.com/docs/")
            web_docs   = web_loader.load()
        print(f"  LangChain docs page: {len(web_docs[0].page_content):,} chars loaded")
        print(f"  Title: {web_docs[0].metadata.get('title','N/A')}\n")
    except Exception as e:
        print(f"  Web load skipped (network): {e}\n")

    # Return chunks for use in section 5
    return chunks, ticket_docs


# ══════════════════════════════════════════════════════════════════════════
# SECTION 5 — FULL PRODUCTION PIPELINE
# ══════════════════════════════════════════════════════════════════════════
def section_5():
    sep("SECTION 5 — Full Production Pipeline: Load, Classify, Report")

    tickets_path = Path("techcorp_support_tickets.csv")
    if not tickets_path.exists():
        log.error("techcorp_support_tickets.csv not found.")
        return

    from langchain_community.document_loaders.csv_loader import CSVLoader

    print("── Step 1: Load all 15 support tickets from CSV ─────────────")
    csv_loader  = CSVLoader(file_path=str(tickets_path), encoding="utf-8")
    ticket_docs = csv_loader.load()
    print(f"  Loaded {len(ticket_docs)} tickets\n")

    # ── Build structured classifier chain ────────────────────────────
    print("── Step 2: Build production classifier chain ─────────────────")

    class TicketClassification(BaseModel):
        category:         str  = Field(description="Login/Billing/Performance/Integration/Data/Feature/Other")
        priority:         str  = Field(description="CRITICAL/HIGH/MEDIUM/LOW")
        sentiment:        str  = Field(description="Frustrated/Neutral/Satisfied")
        sla_hours:        int  = Field(description="Resolution time: CRITICAL=2,HIGH=4,MEDIUM=8,LOW=24")
        needs_escalation: bool = Field(description="Needs engineering team: true/false")
        one_line_summary: str  = Field(description="One sentence summary of the issue")

    parser = JsonOutputParser(pydantic_object=TicketClassification)
    prompt = ChatPromptTemplate.from_messages([
        ("system",
         "You are a senior TechCorp support analyst.\n"
         "Classify tickets accurately based on description.\n"
         "{format_instructions}"),
        ("human", "Classify:\n{ticket_content}")
    ]).partial(format_instructions=parser.get_format_instructions())

    chain = prompt | llm | parser
    print(f"  Chain: {prompt.__class__.__name__} | {llm.model_name} | {parser.__class__.__name__}\n")

    # ── Batch classify all tickets ────────────────────────────────────
    print("── Step 3: Batch classify all tickets ────────────────────────")
    batch_inputs = [{"ticket_content": doc.page_content} for doc in ticket_docs]

    start    = time.time()
    results  = chain.batch(batch_inputs, config={"max_concurrency": 3})
    elapsed  = time.time() - start

    print(f"  Classified {len(results)} tickets in {elapsed:.1f}s\n")

    # ── Display results table ─────────────────────────────────────────
    print("── Step 4: Results ───────────────────────────────────────────")
    print(f"  {'Ticket':<12} {'Category':<15} {'Priority':<10} {'SLA(h)':<8} {'Escalate':<10} Summary")
    print("  " + "─"*90)

    for i, (doc, result) in enumerate(zip(ticket_docs, results), 1):
        # Extract ticket_id from content
        content   = doc.page_content
        ticket_id = f"TKT-{i:03d}"
        for line in content.split('\n'):
            if 'ticket_id' in line.lower():
                ticket_id = line.split(':')[-1].strip()
                break

        cat     = result.get('category', 'N/A')[:12]
        pri     = result.get('priority', 'N/A')[:8]
        sla     = result.get('sla_hours', 0)
        esc     = "YES ⚠️" if result.get('needs_escalation') else "no"
        summary = result.get('one_line_summary', '')[:40]
        print(f"  {ticket_id:<12} {cat:<15} {pri:<10} {sla:<8} {esc:<10} {summary}")

    # ── Statistics ────────────────────────────────────────────────────
    print("\n── Step 5: Analysis ──────────────────────────────────────────")
    from collections import Counter
    priority_counts  = Counter(r.get('priority','?') for r in results)
    category_counts  = Counter(r.get('category','?') for r in results)
    escalations      = sum(1 for r in results if r.get('needs_escalation'))
    critical_tickets = [r for r in results if r.get('priority') == 'CRITICAL']

    print(f"  Total tickets:      {len(results)}")
    print(f"  Need escalation:    {escalations}")
    print(f"  CRITICAL tickets:   {len(critical_tickets)}")
    print(f"\n  Priority breakdown: {dict(priority_counts)}")
    print(f"  Category breakdown: {dict(category_counts)}")

    # ── Save full report ──────────────────────────────────────────────
    print("\n── Step 6: Save production report ───────────────────────────")
    report = {
        "run_timestamp":    time.strftime("%Y-%m-%d %H:%M:%S"),
        "total_tickets":    len(results),
        "escalations":      escalations,
        "priority_summary": dict(priority_counts),
        "category_summary": dict(category_counts),
        "classifications":  results,
    }
    output_path = Path("techcorp_ticket_report.json")
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  ✓ Report saved: {output_path}")

    # ── Cost summary ──────────────────────────────────────────────────
    print("\n── Cost Summary ──────────────────────────────────────────────")
    # Estimate: ~300 tokens per ticket (prompt + output)
    est_tokens = len(results) * 300
    est_cost   = est_tokens * 0.00000015
    print(f"  Estimated tokens:  ~{est_tokens:,}")
    print(f"  Estimated cost:    ${est_cost:.4f} USD = Rs.{est_cost*83:.2f}")
    print(f"  Cost per ticket:   Rs.{est_cost*83/len(results):.3f}")
    print(f"\n  ✅ Classified {len(results)} production tickets for under Rs.1.00\n")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════
def main():
    print("""
╔════════════════════════════════════════════════════════════════╗
║  Module 2 · Day 8 — LangChain Architecture & LCEL             ║
║  TechCorp India: 15 support tickets + HR policy document      ║
╚════════════════════════════════════════════════════════════════╝
""")

    if RUN_SECTION in (0, 1): section_1()
    if RUN_SECTION in (0, 2): section_2()
    if RUN_SECTION in (0, 3): section_3()
    if RUN_SECTION in (0, 4): section_4()
    if RUN_SECTION in (0, 5): section_5()

    print("="*65)
    print("✅  Day 8 Complete!")
    print("="*65)
    print("""
  What you built today:
  ✓ LCEL chains with | operator (invoke, stream, batch)
  ✓ Pydantic structured output — typed, validated, reliable
  ✓ Prompt Templates — typed, reusable, versioned
  ✓ Document Loaders — HR policy text, tickets CSV, web page
  ✓ RecursiveCharacterTextSplitter — 28 smart chunks from HR policy
  ✓ Full pipeline — 15 tickets classified, JSON report saved

  Production artifacts created:
  → ticket_analysis_results.json   (Pydantic output)
  → techcorp_ticket_report.json    (full classification report)
  → m2_d8_langchain.log            (production log file)

  Day 9 preview:
  → SequentialChain: classify ticket THEN auto-draft reply
  → ConversationChain: HR chatbot that remembers conversation
  → Memory types: Buffer vs Summary vs Window vs VectorStore
  → Python logging: structured logs every production team needs
""")


if __name__ == "__main__":
    main()
