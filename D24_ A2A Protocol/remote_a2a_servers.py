"""
remote_a2a_servers.py — D24: A2A Server Agents (SignalMonitor + BatchTracer)
=============================================================================
Module 4 · Day 24 · Google ADK 2.x + A2A Protocol

This file defines TWO specialist agents and exposes each as an independent
A2A server using ADK's to_a2a() utility. Each becomes a network service with
an auto-generated Agent Card at /.well-known/agent-card.json that the
orchestrator (in counterfeit_medicine_agent.py) discovers and calls.

WHY TWO SEPARATE SERVERS?
  Counterfeit-drug detection has two genuinely separate concerns:
    1. SignalMonitor — "are there safety signals for this drug/manufacturer?"
       (watches OpenFDA adverse events + CDSCO/WHO alerts)
    2. BatchTracer — "is THIS specific batch implicated in a recall?"
       (cross-references batch + manufacturer against enforcement data)
  In A2A, each runs as its own service. They could be written by different
  teams, in different frameworks, on different machines — A2A lets them
  interoperate. This is the real-world pattern A2A was designed for.

RUN (each in its OWN terminal — 3 terminals is the teaching point for A2A):
  Terminal 1:  uvicorn remote_a2a_servers:signal_app --host localhost --port 8001
  Terminal 2:  uvicorn remote_a2a_servers:batch_app  --host localhost --port 8002
  Terminal 3:  python counterfeit_medicine_agent.py

REQUIRES:
  pip install "google-adk[a2a]" uvicorn requests python-dotenv pandas agentops
  .env:  GOOGLE_API_KEY=...       (free: https://aistudio.google.com/apikey)
         GOOGLE_GENAI_USE_VERTEXAI=FALSE
         AGENTOPS_API_KEY=...     (optional, free: https://agentops.ai)

WHY GEMINI, NOT OPENAI?
  Google ADK runs on Gemini models. Unlike D21-D23 (OpenAI), D24 needs a
  GOOGLE_API_KEY from Google AI Studio — free, instant, no GCP/Vertex needed.
  Set GOOGLE_GENAI_USE_VERTEXAI=FALSE to use the simple keyed path.
"""
import os, sys, json, requests
from pathlib import Path
from datetime import datetime

# ── Environment ───────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent,
                   Path(__file__).parent.parent.parent]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env"); break
except ImportError:
    pass

def warn(msg): print(f"  ! {msg}")
def fail(msg): print(f"\n  ✗ SETUP REQUIRED\n  {msg}\n"); sys.exit(1)

# ── AgentOps: init BEFORE any ADK/google imports ──────────────────────────
# WHY: AgentOps instruments Gemini calls at init time. Importing google.adk
# first grabs the un-patched client — AgentOps sees zero LLM calls.
AGENTOPS_KEY = os.environ.get("AGENTOPS_API_KEY", "")
AGENTOPS_ON  = False
_ao = None
if AGENTOPS_KEY:
    try:
        import agentops as _ao
    except ImportError:
        print("  ⚠️  AgentOps: NOT INSTALLED")
        print("  ▶  Fix: pip install agentops  then re-run")
        _ao = None
    if _ao is not None:
        try:
            os.environ["AGENTOPS_API_KEY"] = AGENTOPS_KEY
            _ao.init(api_key=AGENTOPS_KEY,
                     tags=["counterfeit-medicine","d24","adk","a2a","signal-monitor"])
            AGENTOPS_ON = True
            print("  ✅ AgentOps: ON (server agents)")
        except Exception as e:
            print(f"  ⚠️  AgentOps init failed: {e}")
            print(f"  ▶  Fix: pip install agentops --upgrade")

# ── Vertex/Gemini path ────────────────────────────────────────────────────
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")
if not os.environ.get("GOOGLE_API_KEY"):
    fail("Missing GOOGLE_API_KEY\n"
         "  Get a free key (no GCP): https://aistudio.google.com/apikey\n"
         "  Add to .env:\n    GOOGLE_API_KEY=...\n    GOOGLE_GENAI_USE_VERTEXAI=FALSE")

# ── ADK imports (verified ADK 2.x API) ────────────────────────────────────
try:
    from google.adk.agents import Agent
except ImportError as e:
    fail(f"google-adk not installed: {e}\n"
         '  Run: pip install "google-adk[a2a]"')
try:
    from google.adk.a2a.utils.agent_to_a2a import to_a2a
except ImportError as e:
    fail(f"google-adk A2A support missing: {e}\n"
         '  Run: pip install "google-adk[a2a]"  (note the [a2a] extra)')

DATA_DIR   = Path(__file__).parent / "data"
ALERTS_CSV = DATA_DIR / "cdsco_who_alerts.csv"

if not ALERTS_CSV.exists():
    fail(f"CDSCO/WHO alerts dataset missing: {ALERTS_CSV}\n"
         "  Re-download the D24 package which includes data/cdsco_who_alerts.csv")

# DEG/EG: the contaminants behind real child deaths (Gambia 2022, Uzbekistan)
DEADLY = ["diethylene glycol", "ethylene glycol", "deg", "eg"]

# ══════════════════════════════════════════════════════════════════
# TOOLS — SignalMonitor
# ══════════════════════════════════════════════════════════════════
def check_openfda_adverse_events(drug_name: str) -> dict:
    """Query live OpenFDA adverse-event API. Keyless, 240 req/min.
    Args:
        drug_name: drug to check, e.g. 'paracetamol' or 'amoxicillin'
    Returns:
        dict with total_reaction_reports and top_reactions
    """
    try:
        r = requests.get(
            "https://api.fda.gov/drug/event.json",
            params={"search": f'patient.drug.medicinalproduct:"{drug_name}"',
                    "count": "patient.reaction.reactionmeddrapt.exact"},
            timeout=15)
        if r.status_code == 200:
            results = r.json().get("results", [])
            return {"source": "OpenFDA adverse events (live)",
                    "drug": drug_name,
                    "total_reaction_reports": sum(x["count"] for x in results),
                    "top_reactions": [{"reaction": x["term"], "count": x["count"]}
                                      for x in results[:5]]}
        return {"source": "OpenFDA", "drug": drug_name,
                "note": f"No data (HTTP {r.status_code})",
                "total_reaction_reports": 0, "top_reactions": []}
    except Exception as e:
        return {"source": "OpenFDA", "error": str(e),
                "drug": drug_name, "total_reaction_reports": 0}

def check_cdsco_who_alerts(drug_or_manufacturer: str) -> dict:
    """Search bundled CDSCO + WHO substandard/falsified medicine alerts.
    Args:
        drug_or_manufacturer: drug name OR manufacturer name to search
    Returns:
        dict with alert counts, CRITICAL count, WHO-flagged count
    """
    import csv
    q = drug_or_manufacturer.lower()
    matches = []
    with open(ALERTS_CSV) as f:
        for row in csv.DictReader(f):
            if q in row["drug_name"].lower() or q in row["manufacturer"].lower():
                matches.append(row)
    critical = sum(1 for m in matches if m["severity"] == "CRITICAL")
    who      = sum(1 for m in matches if m["who_flagged"] == "YES")
    deadly   = sum(1 for m in matches
                   if any(c in m["defect"].lower() for c in DEADLY))
    return {"source": "CDSCO + WHO alerts (bundled)",
            "query": drug_or_manufacturer,
            "total_alerts": len(matches),
            "critical_alerts": critical,
            "who_flagged": who,
            "deadly_contaminant_alerts": deadly,
            "sample": matches[:5]}

# ══════════════════════════════════════════════════════════════════
# TOOLS — BatchTracer
# ══════════════════════════════════════════════════════════════════
def check_openfda_enforcement(search_term: str) -> dict:
    """Query live OpenFDA drug enforcement/recall API. Keyless.
    Args:
        search_term: drug, manufacturer, or recall reason to search
    Returns:
        dict with total_recalls and sample recall records
    """
    try:
        r = requests.get(
            "https://api.fda.gov/drug/enforcement.json",
            params={"search": f'product_description:"{search_term}"', "limit": 5},
            timeout=15)
        if r.status_code == 200:
            results = r.json().get("results", [])
            meta    = r.json().get("meta", {}).get("results", {})
            return {"source": "OpenFDA enforcement (live)",
                    "search": search_term,
                    "total_recalls": meta.get("total", len(results)),
                    "recalls": [{"reason": x.get("reason_for_recall","")[:120],
                                  "classification": x.get("classification",""),
                                  "status": x.get("status",""),
                                  "firm": x.get("recalling_firm","")}
                                 for x in results]}
        return {"source": "OpenFDA enforcement", "search": search_term,
                "total_recalls": 0, "recalls": [],
                "note": f"HTTP {r.status_code}"}
    except Exception as e:
        return {"source": "OpenFDA enforcement", "error": str(e),
                "search": search_term, "total_recalls": 0}

def trace_batch_in_alerts(batch_number: str) -> dict:
    """Trace a specific batch/lot number against CDSCO/WHO alerts.
    Args:
        batch_number: lot number to trace, e.g. 'B1234A'
    Returns:
        dict with implicated=True/False and alert details if found
    """
    import csv
    q = batch_number.lower().strip()
    hits = []
    with open(ALERTS_CSV) as f:
        for row in csv.DictReader(f):
            if q == row["batch_number"].lower():
                hits.append(row)
    return {"source": "CDSCO/WHO batch trace",
            "batch_number": batch_number,
            "implicated": len(hits) > 0,
            "alert_details": hits}

# ══════════════════════════════════════════════════════════════════
# AGENT 1: SignalMonitor — A2A server on port 8001
# ══════════════════════════════════════════════════════════════════
signal_monitor = Agent(
    name="signal_monitor",
    model="gemini-2.5-flash",
    description="Monitors drug safety signals from OpenFDA adverse events and "
                "CDSCO/WHO substandard-medicine alerts.",
    instruction="""You are a pharmacovigilance signal-monitoring agent for CDSCO.
    When asked about a drug or manufacturer:
    1. Call check_openfda_adverse_events for the drug
    2. Call check_cdsco_who_alerts for the drug AND the manufacturer name
    3. Flag diethylene/ethylene glycol contamination prominently — this caused
       real child deaths (Gambia 2022, Uzbekistan 2022).
    4. Rate the safety signal: NONE / WEAK / STRONG with numbers to back it up.""",
    tools=[check_openfda_adverse_events, check_cdsco_who_alerts],
)

# ══════════════════════════════════════════════════════════════════
# AGENT 2: BatchTracer — A2A server on port 8002
# ══════════════════════════════════════════════════════════════════
batch_tracer = Agent(
    name="batch_tracer",
    model="gemini-2.5-flash",
    description="Traces a specific drug batch/manufacturer against OpenFDA "
                "recalls and CDSCO/WHO alerts.",
    instruction="""You are a batch-tracing agent.
    When given a batch number, drug, or manufacturer:
    1. Call check_openfda_enforcement to find recalls
    2. Call trace_batch_in_alerts for the specific batch number if one is given
    3. Report: is this batch/product implicated? Class I recall = most dangerous.
    Be specific about what you found and how serious it is.""",
    tools=[check_openfda_enforcement, trace_batch_in_alerts],
)

# ── Expose as A2A server apps (to_a2a auto-generates agent card) ──────────
# Agent card served at /.well-known/agent-card.json  (AGENT_CARD_WELL_KNOWN_PATH)
# NOTE: that constant changed from /.well-known/agent.json in a2a-sdk v0.3.0
# Always use the constant, never hardcode the path.
signal_app = to_a2a(signal_monitor, port=8001)
batch_app  = to_a2a(batch_tracer,   port=8002)

# Aliases so both short and long names work
signal_monitor_app = signal_app
batch_tracer_app   = batch_app

if __name__ == "__main__":
    print("Run each in its own terminal:")
    print("  uvicorn remote_a2a_servers:signal_app --host localhost --port 8001")
    print("  uvicorn remote_a2a_servers:batch_app  --host localhost --port 8002")
