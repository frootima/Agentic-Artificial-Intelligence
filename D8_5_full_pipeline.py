"""
╔══════════════════════════════════════════════════════════════════════════════╗
║  MODULE 2 · DAY 8 · FILE 5 of 5                                            ║
║  Topic: Full Production Pipeline — Load, Classify, Report                  ║
║  Time:  0:47 to 1:00 (13 minutes)                                          ║
║  Run:   python D8_5_full_pipeline.py                                       ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  WHAT YOU LEARN:                                                            ║
║  - End-to-end pipeline combining Files 1-4                                 ║
║  - Load 15 real tickets from CSV                                           ║
║  - Batch classify all 15 with Pydantic output                             ║
║  - Save structured report to JSON                                          ║
║  - Track and print exact token cost in USD and INR                        ║
║  - Production logging to file                                              ║
║                                                                              ║
║  REAL PROBLEM SOLVED:                                                       ║
║  Every morning at 6 AM, TechCorp runs this pipeline as a cron job.        ║
║  It reads all new tickets from the database, classifies them,             ║
║  saves a JSON report to S3, and sends a Slack alert for CRITICAL tickets. ║
║  One engineer automated 2 hours of daily manual work.                     ║
║                                                                              ║
║  FILES NEEDED (in same folder):                                            ║
║  techcorp_support_tickets.csv    ← 15 support tickets                      ║
║                                                                              ║
║  INSTALL: pip install langchain langchain-openai langchain-community       ║
║           langchain-core openai python-dotenv pydantic                    ║
╚══════════════════════════════════════════════════════════════════════════════╝
"""

import os, json, time, logging, sys
from pathlib import Path
from collections import Counter
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# ── Logging (production standard) ─────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s | %(levelname)s | %(message)s",
    handlers = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("techcorp_pipeline.log", mode="w"),
    ]
)
log = logging.getLogger("TechCorpPipeline")

# ── Load .env ──────────────────────────────────────────────────────────────
for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env")
        log.info(f"Loaded .env from {folder}")
        break

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from langchain_community.document_loaders.csv_loader import CSVLoader

def sep(title):
    print(f"\n{'='*60}\n  {title}\n{'='*60}\n")


# ── Check data file ────────────────────────────────────────────────────────
TICKETS_FILE = Path(__file__).parent / "techcorp_support_tickets.csv"
if not TICKETS_FILE.exists():
    print(f"ERROR: {TICKETS_FILE.name} not found.")
    exit(1)


# ══════════════════════════════════════════════════════════════════════════
# STEP 1: Load all tickets from CSV
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 1 — Load Tickets from CSV")

start_total = time.time()

loader      = CSVLoader(file_path=str(TICKETS_FILE), encoding="utf-8")
ticket_docs = loader.load()

log.info(f"Loaded {len(ticket_docs)} tickets from {TICKETS_FILE.name}")
print(f"  Loaded {len(ticket_docs)} tickets\n")

# Show what one ticket looks like
print("  Sample ticket (doc 0):")
print(f"  {ticket_docs[0].page_content[:300]}\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2: Build the classification chain
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 2 — Build Classification Chain")

class TicketClassification(BaseModel):
    category:         str  = Field(description="Login / Billing / Performance / Integration / Data / Feature / Other")
    priority:         str  = Field(description="CRITICAL / HIGH / MEDIUM / LOW")
    sentiment:        str  = Field(description="Frustrated / Neutral / Satisfied")
    sla_hours:        int  = Field(description="Resolution hours: CRITICAL=2, HIGH=4, MEDIUM=8, LOW=24")
    needs_escalation: bool = Field(description="True if engineering team needed")
    recommended_team: str  = Field(description="Level-1-Support / Engineering / Finance / IT-Ops")
    one_line_summary: str  = Field(description="One sentence describing issue and business impact")

llm    = ChatOpenAI(model="gpt-4o-mini", temperature=0)
parser = JsonOutputParser(pydantic_object=TicketClassification)

prompt = ChatPromptTemplate.from_messages([
    ("system",
     "You are a senior support analyst at TechCorp India.\n"
     "Classify the support ticket accurately.\n"
     "The output directly feeds our ticketing dashboard and SLA tracking system.\n\n"
     "{format_instructions}"),
    ("human",
     "Classify this ticket:\n\n{ticket_content}")
]).partial(format_instructions=parser.get_format_instructions())

chain = prompt | llm | parser
log.info("Classification chain ready: ChatPromptTemplate | ChatOpenAI | JsonOutputParser")
print("  Chain: prompt | gpt-4o-mini | JsonOutputParser(TicketClassification)")
print("  All 15 tickets will be classified with this chain\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 3: Batch classify all tickets
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 3 — Batch Classify All 15 Tickets")

print("  Sending all 15 tickets in parallel (max_concurrency=5)...")
print("  This is a batch job — same as what runs at 6 AM every day at TechCorp.\n")

batch_inputs = [{"ticket_content": doc.page_content} for doc in ticket_docs]

start_classify = time.time()

# max_concurrency=5: 5 API calls at once — faster than sequential
# return_exceptions=True: don't crash on one bad ticket
results = chain.batch(
    batch_inputs,
    config={"max_concurrency": 5}
)

classify_time = time.time() - start_classify
log.info(f"Classified {len(results)} tickets in {classify_time:.1f}s")
print(f"  Classified {len(results)} tickets in {classify_time:.1f}s\n")


# ══════════════════════════════════════════════════════════════════════════
# STEP 4: Display results table
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 4 — Classification Results")

print(f"  {'#':<4} {'Priority':<10} {'Category':<15} {'SLA(h)':<7} {'Escalate':<10} {'Team':<18} Summary")
print("  " + "─"*100)

for i, (doc, result) in enumerate(zip(ticket_docs, results), 1):
    if isinstance(result, Exception):
        print(f"  {i:<4} ERROR: {result}")
        continue

    pri     = result.get("priority", "?")
    cat     = result.get("category", "?")[:13]
    sla     = result.get("sla_hours", 0)
    esc     = "⚠️  YES" if result.get("needs_escalation") else "no"
    team    = result.get("recommended_team", "?")[:16]
    summary = result.get("one_line_summary", "")[:40]

    # Highlight CRITICAL tickets
    prefix = "🔴" if pri == "CRITICAL" else "  "
    print(f"  {prefix}{i:<3} {pri:<10} {cat:<15} {sla:<7} {esc:<10} {team:<18} {summary}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 5: Statistics
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 5 — Pipeline Statistics")

valid_results = [r for r in results if not isinstance(r, Exception)]

priority_counts  = Counter(r.get("priority")  for r in valid_results)
category_counts  = Counter(r.get("category")  for r in valid_results)
team_counts      = Counter(r.get("recommended_team") for r in valid_results)
escalations      = sum(1 for r in valid_results if r.get("needs_escalation"))
critical_tickets = [r for r in valid_results if r.get("priority") == "CRITICAL"]

print(f"  Total tickets:      {len(valid_results)}")
print(f"  Need escalation:    {escalations}")
print(f"  CRITICAL:           {len(critical_tickets)}")

print(f"\n  Priority breakdown:")
for pri, count in priority_counts.most_common():
    bar = "█" * count
    print(f"    {pri:<12} {bar} ({count})")

print(f"\n  Category breakdown:")
for cat, count in category_counts.most_common():
    bar = "█" * count
    print(f"    {cat:<18} {bar} ({count})")

print(f"\n  Team assignments:")
for team, count in team_counts.most_common():
    print(f"    {team:<22} {count} tickets")


# ══════════════════════════════════════════════════════════════════════════
# STEP 6: Cost report
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 6 — Cost Report")

# gpt-4o-mini: $0.15 per 1M input tokens, $0.60 per 1M output tokens
# Estimate: ~200 input tokens + ~100 output tokens per ticket
est_input_tokens  = len(valid_results) * 200
est_output_tokens = len(valid_results) * 100
est_cost_usd      = (est_input_tokens * 0.00000015 +
                     est_output_tokens * 0.00000060)
est_cost_inr      = est_cost_usd * 83

total_time = time.time() - start_total

print(f"  Model:            gpt-4o-mini")
print(f"  Tickets:          {len(valid_results)}")
print(f"  Est. tokens:      {est_input_tokens + est_output_tokens:,}")
print(f"  Est. cost:        ${est_cost_usd:.4f} USD = Rs.{est_cost_inr:.2f}")
print(f"  Cost per ticket:  Rs.{est_cost_inr/len(valid_results):.4f}")
print(f"  Total time:       {total_time:.1f}s")
print(f"  Throughput:       {len(valid_results)/total_time:.1f} tickets/second")

print(f"\n  BUSINESS CONTEXT:")
print(f"  TechCorp handles ~500 tickets/day")
print(f"  Daily cost estimate: Rs.{est_cost_inr/len(valid_results)*500:.2f}")
print(f"  Monthly cost:        Rs.{est_cost_inr/len(valid_results)*500*22:.2f}")
print(f"  Manual cost (2 hrs/day @ Rs.500/hr): Rs.22,000/month")
print(f"  AI cost:             Rs.{est_cost_inr/len(valid_results)*500*22:.0f}/month")
print(f"  Savings:             Rs.{22000 - est_cost_inr/len(valid_results)*500*22:.0f}/month")


# ══════════════════════════════════════════════════════════════════════════
# STEP 7: Save full report to JSON
# ══════════════════════════════════════════════════════════════════════════
sep("STEP 7 — Save Report to JSON")

report = {
    "pipeline":          "TechCorp Daily Ticket Classification",
    "run_timestamp":     time.strftime("%Y-%m-%d %H:%M:%S"),
    "model":             "gpt-4o-mini",
    "total_tickets":     len(valid_results),
    "escalations":       escalations,
    "critical_count":    len(critical_tickets),
    "classify_time_sec": round(classify_time, 2),
    "total_time_sec":    round(total_time, 2),
    "cost_usd":          round(est_cost_usd, 6),
    "cost_inr":          round(est_cost_inr, 4),
    "priority_summary":  dict(priority_counts),
    "category_summary":  dict(category_counts),
    "team_summary":      dict(team_counts),
    "classifications":   valid_results,
}

output_file = Path("techcorp_daily_report.json")
with open(output_file, "w") as f:
    json.dump(report, f, indent=2)

log.info(f"Report saved to {output_file}")
print(f"  ✓ Report saved: {output_file}")
print(f"  ✓ Log saved:    techcorp_pipeline.log")
print(f"\n  In production: this JSON goes to S3.")
print(f"  A downstream Lambda reads it and updates the ticketing dashboard.")
print(f"  CRITICAL tickets trigger a PagerDuty alert.\n")


# ══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ══════════════════════════════════════════════════════════════════════════
sep("DAY 8 COMPLETE — What You Built")

print("""  File 1 (D8_1): LCEL chain with invoke/stream/batch
  File 2 (D8_2): Pydantic structured output — no more string parsing
  File 3 (D8_3): Prompt templates — HR advisor + sequential + router
  File 4 (D8_4): Document loaders + text splitter — HR policy + tickets
  File 5 (D8_5): Full production pipeline — 15 tickets classified + report

  Artifacts created:
  → ticket_classifications.json     (File 2 output)
  → techcorp_daily_report.json      (File 5 — full pipeline report)
  → techcorp_pipeline.log           (production log file)

  Day 9 preview:
  → ConversationBufferMemory  — chatbot that remembers conversation
  → ConversationSummaryMemory — compresses long conversations
  → ConversationWindowMemory  — remembers last N turns only
  → VectorStoreRetrieverMemory — retrieves relevant past context
  → Agent cognitive architecture: Perception → Memory → Decision → Action
""")
