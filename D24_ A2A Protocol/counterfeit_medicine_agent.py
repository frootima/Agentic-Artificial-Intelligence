"""
counterfeit_medicine_agent.py — D24: Counterfeit Medicine Supply Chain Guardian
================================================================================
Module 4 · Day 24 · Google ADK 2.x + A2A Protocol + OpenFDA live

THE PROBLEM (Real, deadly, India-relevant):
  Since 2022, WHO has issued repeated alerts for contaminated Indian-made
  medicines — diethylene glycol in cough syrups killed 66+ children in The
  Gambia and more in Uzbekistan. CDSCO processes drug-quality complaints
  largely manually. No system cross-references adverse-event signals, batch
  recalls, and manufacturer history into a single risk-ranked alert.
  This system does — using the A2A protocol.

ARCHITECTURE (A2A — genuinely different from D21-D23):
  D21 CrewAI / D22-D23 AutoGen ran ALL agents IN ONE PROCESS.
  D24 runs agents as SEPARATE NETWORK SERVICES that talk over A2A.
  This is how agents built by different teams/orgs interoperate.
  A2A = agent↔agent.  MCP = agent↔tools.  They are complementary.

  ┌──────────────────────────────┐
  │  ORCHESTRATOR (this file)    │  ADK root agent + A2A CLIENT
  └───────────┬──────────────────┘
              │  A2A protocol (JSON-RPC over HTTP + agent cards)
       ┌──────┴───────┐
       ▼              ▼
  ┌─────────┐   ┌─────────────┐
  │ Signal  │   │ Batch       │   ← INDEPENDENT A2A SERVERS
  │ Monitor │   │ Tracer      │     (remote_a2a_servers.py)
  │ :8001   │   │ :8002       │
  └─────────┘   └─────────────┘

SETUP (3 terminals — inherent to A2A, and the core teaching point):

  pip install "google-adk[a2a]" uvicorn requests python-dotenv pandas streamlit agentops

  .env (same file as D21-D23, just add these two lines):
    GOOGLE_API_KEY=...              (FREE: https://aistudio.google.com/apikey)
    GOOGLE_GENAI_USE_VERTEXAI=FALSE

  Terminal 1: uvicorn remote_a2a_servers:signal_app --host localhost --port 8001
  Terminal 2: uvicorn remote_a2a_servers:batch_app  --host localhost --port 8002
  Terminal 3: python counterfeit_medicine_agent.py
         OR:  streamlit run counterfeit_medicine_app.py

  ⏱  EXPECTED TIME: 30-60 seconds per query (Gemini + A2A round-trips)
  WHY SLOW? Each query goes: Orchestrator → A2A → SignalMonitor (Gemini call)
             → back via A2A → Orchestrator → A2A → BatchTracer (Gemini call)
             → back via A2A → Orchestrator synthesises brief (Gemini call)
             = 3 Gemini calls across 2 network hops per query.
"""
import os, sys, json, asyncio, uuid, time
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
def sep(t, w=72): print(f"\n{'═'*w}\n  {t}\n{'═'*w}")

# ── AgentOps: BEFORE any ADK/google imports ───────────────────────────────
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
                     tags=["counterfeit-medicine","d24","adk","a2a","gemini"])
            AGENTOPS_ON = True
            print("  ✅ AgentOps: ON — https://app.agentops.ai → Traces tab")
        except Exception as e:
            print(f"  ⚠️  AgentOps init failed: {e}")
            print(f"  ▶  Fix: pip install agentops --upgrade")

# ── Session tracking ──────────────────────────────────────────────────────
SESSION_ID = str(uuid.uuid4())[:12]

# ── Gemini / ADK setup ────────────────────────────────────────────────────
os.environ.setdefault("GOOGLE_GENAI_USE_VERTEXAI", "FALSE")

if not os.environ.get("GOOGLE_API_KEY"):
    fail("Missing GOOGLE_API_KEY\n"
         "  Get a free key (no GCP): https://aistudio.google.com/apikey\n"
         "  Add to .env:\n    GOOGLE_API_KEY=...\n    GOOGLE_GENAI_USE_VERTEXAI=FALSE")

# ── ADK imports ───────────────────────────────────────────────────────────
try:
    from google.adk.agents import Agent
except ImportError as e:
    fail(f"google-adk not installed: {e}\n"
         '  Run: pip install "google-adk[a2a]"')
try:
    from google.adk.agents.remote_a2a_agent import (
        RemoteA2aAgent, AGENT_CARD_WELL_KNOWN_PATH)
except ImportError as e:
    fail(f"RemoteA2aAgent not found: {e}\n"
         '  Run: pip install "google-adk[a2a]" --upgrade')
try:
    from google.adk.runners import InMemoryRunner
    from google.genai import types
except ImportError as e:
    fail(f"google-adk runner/types missing: {e}\n"
         '  Run: pip install "google-adk[a2a]" --upgrade')

SIGNAL_PORT = 8001
BATCH_PORT  = 8002
DATA_DIR    = Path(__file__).parent / "data"
TRACE_PATH  = DATA_DIR / "d24_traces.json"

# ══════════════════════════════════════════════════════════════════
# PRE-FLIGHT CHECK — verify A2A servers are reachable
# ══════════════════════════════════════════════════════════════════
def check_servers_running() -> bool:
    """Check ports 8001 and 8002 are reachable before starting."""
    import socket
    missing = []
    for port, name in [(SIGNAL_PORT, "SignalMonitor"), (BATCH_PORT, "BatchTracer")]:
        try:
            with socket.create_connection(("localhost", port), timeout=2):
                pass
        except (ConnectionRefusedError, OSError):
            missing.append((port, name))
    if missing:
        print("\n  ✗ A2A SERVERS NOT RUNNING\n")
        for port, name in missing:
            print(f"    Port {port} ({name}) is not responding.")
        print("\n  Start them FIRST in separate terminals:")
        print(f"    Terminal 1: uvicorn remote_a2a_servers:signal_app --host localhost --port {SIGNAL_PORT}")
        print(f"    Terminal 2: uvicorn remote_a2a_servers:batch_app  --host localhost --port {BATCH_PORT}")
        print("  Then re-run this script in Terminal 3.\n")
        return False
    print(f"  ✓ SignalMonitor (:{SIGNAL_PORT}) — reachable")
    print(f"  ✓ BatchTracer   (:{BATCH_PORT}) — reachable")
    return True

# ══════════════════════════════════════════════════════════════════
# A2A CLIENT AGENTS — connect to remote servers via agent cards
# ══════════════════════════════════════════════════════════════════
# RemoteA2aAgent discovers what the remote agent can do by fetching
# its Agent Card from /.well-known/agent-card.json (auto-generated
# by to_a2a() in remote_a2a_servers.py).
# use_legacy=False = new ADK-A2A integration (a2a-sdk >= 0.3.0)
signal_monitor_remote = RemoteA2aAgent(
    name="signal_monitor",
    description="Checks OpenFDA adverse events and CDSCO/WHO alerts for drug "
                "safety signals. Returns NONE/WEAK/STRONG rating with numbers.",
    agent_card=f"http://localhost:{SIGNAL_PORT}/{AGENT_CARD_WELL_KNOWN_PATH}",
    use_legacy=False,
)

batch_tracer_remote = RemoteA2aAgent(
    name="batch_tracer",
    description="Traces a batch/manufacturer against OpenFDA recalls and "
                "CDSCO/WHO alerts. Reports Class I/II/III recall status.",
    agent_card=f"http://localhost:{BATCH_PORT}/{AGENT_CARD_WELL_KNOWN_PATH}",
    use_legacy=False,
)

# ══════════════════════════════════════════════════════════════════
# ROOT ORCHESTRATOR — delegates via A2A, synthesises inspector brief
# ══════════════════════════════════════════════════════════════════
root_agent = Agent(
    name="counterfeit_medicine_guardian",
    model="gemini-2.5-flash",
    description="Counterfeit & substandard medicine supply-chain guardian. "
                "Assesses drug safety by coordinating remote specialist agents "
                "via A2A and produces a risk-ranked inspector brief.",
    instruction="""You are the Counterfeit Medicine Supply Chain Guardian for
    India's drug inspectorate (CDSCO). You coordinate two specialist remote
    agents via the A2A protocol.

    For any drug / manufacturer / batch query:
    1. Delegate to signal_monitor → adverse-event signals + CDSCO/WHO alerts
    2. Delegate to batch_tracer → OpenFDA recalls + batch trace
    3. Synthesise BOTH findings into a structured INSPECTOR BRIEF:

       COUNTERFEIT/SUBSTANDARD MEDICINE — INSPECTOR BRIEF
       ===================================================
       PRODUCT    : [drug name / manufacturer / batch]
       RISK LEVEL : CRITICAL / HIGH / MODERATE / LOW
       SIGNAL     : [what signal_monitor found, with numbers]
       RECALL     : [what batch_tracer found, Class I/II/III]
       KEY CONCERN: [one sentence — flag DEG/EG contamination prominently]
       ACTION     :
         • Immediate (CRITICAL): seize batch, alert state drug controller
         • Investigation steps
       CONFIDENCE : [how strong is the combined evidence?]
       DISCLAIMER : Decision support only — human inspector confirms before action.

    CRITICAL RULE: If EITHER remote agent flags diethylene glycol or ethylene
    glycol contamination, RISK LEVEL must be CRITICAL regardless of other factors.
    This contamination killed 66+ children in The Gambia in 2022.""",
    sub_agents=[signal_monitor_remote, batch_tracer_remote],
)

# ══════════════════════════════════════════════════════════════════
# CLI RUNNER
# ══════════════════════════════════════════════════════════════════
async def _run_query(query: str) -> str:
    runner  = InMemoryRunner(agent=root_agent, app_name="d24_guardian")
    session = await runner.session_service.create_session(
        app_name="d24_guardian", user_id="inspector")
    content = types.Content(role="user", parts=[types.Part(text=query)])
    output  = []
    async for event in runner.run_async(user_id="inspector",
                                         session_id=session.id,
                                         new_message=content):
        if event.content and event.content.parts:
            for part in event.content.parts:
                if part.text:
                    print(part.text, end="", flush=True)
                    output.append(part.text)
    return "".join(output)

def run_demo(query: str):
    sep("D24 — COUNTERFEIT MEDICINE SUPPLY CHAIN GUARDIAN")
    print("  Google ADK 2.x + A2A Protocol · OpenFDA live + CDSCO/WHO bundled")
    print(f"  Session ID: {SESSION_ID}")
    print(f"  AgentOps:   {'ON → app.agentops.ai/Traces' if AGENTOPS_ON else 'OFF (add AGENTOPS_API_KEY to .env)'}")
    print("\n  ⚠️  Decision support only — human inspector confirms enforcement.\n")
    print(f"  ⏱  Expected: 30-60s (3 Gemini calls across 2 A2A hops per query)")
    print(f"\n  QUERY: {query}\n  {'─'*68}\n")

    # Pre-flight: abort early with clear message if servers not running
    if not check_servers_running():
        sys.exit(1)
    print()

    t0 = time.time()
    brief = ""
    try:
        brief = asyncio.run(_run_query(query))
    except ConnectionRefusedError:
        print("\n  ✗ Connection refused — are both A2A servers still running?")
        print(f"    Terminal 1: uvicorn remote_a2a_servers:signal_app --port {SIGNAL_PORT}")
        print(f"    Terminal 2: uvicorn remote_a2a_servers:batch_app  --port {BATCH_PORT}")
    except Exception as e:
        print(f"\n  Error during A2A query: {e}")

    elapsed = round(time.time() - t0, 1)

    # Save trace
    DATA_DIR.mkdir(exist_ok=True)
    trace = {
        "session_id": SESSION_ID,
        "query": query,
        "elapsed_s": elapsed,
        "agentops_on": AGENTOPS_ON,
        "brief": brief,
        "generated_at": datetime.now().isoformat(),
    }
    existing = json.loads(TRACE_PATH.read_text()) if TRACE_PATH.exists() else []
    existing.append(trace)
    TRACE_PATH.write_text(json.dumps(existing, indent=2, default=str))

    # Close AgentOps session
    if AGENTOPS_ON and _ao:
        try:
            _ao.end_trace()
        except Exception:
            pass

    sep("ASSESSMENT COMPLETE")
    print(f"\n  Session:  {SESSION_ID}")
    print(f"  Elapsed:  {elapsed}s")
    print(f"  Trace:    {TRACE_PATH.name}")
    if AGENTOPS_ON:
        print(f"  AgentOps: https://app.agentops.ai → Traces tab")
    print(f"\n  ⚠️  REMINDER: Decision support only. Human inspector confirms.\n")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="D24 Counterfeit Medicine Guardian")
    p.add_argument("--query", type=str, default=None,
                   help="Drug / manufacturer / batch to assess")
    args = p.parse_args()

    DEMO_QUERIES = [
        "Assess the safety of Cough Syrup from Marion Biotech",
        "Is batch B1234A from Maiden Pharmaceuticals dangerous?",
        "Check Paracetamol IP 500mg from Maiden Pharmaceuticals",
    ]
    query = args.query or DEMO_QUERIES[0]
    if not args.query:
        print(f"\n  [DEMO] Using: {query}")
        print(f"  Other examples:")
        for q in DEMO_QUERIES[1:]:
            print(f"    python counterfeit_medicine_agent.py --query \"{q}\"")
    run_demo(query)
