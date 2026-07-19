"""
groundwater_agent.py — D22: India Groundwater Contamination Intelligence
=========================================================================
Module 4 · Day 22 · AutoGen Multi-Agent System with LIVE CODE EXECUTION

THE PROBLEM (Real, Unsolved, India-Specific):
  200+ million Indians drink groundwater exceeding safe chemical limits
  (CGWB Annual Report 2024). Fluoride, arsenic, nitrate, uranium.
  Data exists across 15,259 monitoring stations but is fragmented.
  No agent system ingests this data, predicts which districts breach
  next quarter, traces the contamination source, and writes a policy
  brief a district collector can act on.

  This agent does exactly that — and writes + RUNS Python analysis code
  live to do it (AutoGen's signature capability).

ARCHITECTURE — AutoGen GroupChat (Module 4 · 4.2):
  ┌──────────────────────────────────────────────────────────────┐
  │  GROUPCHAT MANAGER (orchestrates the conversation)           │
  │  ┌────────────────┬──────────────────┬───────────────────┐  │
  │  │ DataIngestion  │ AnomalyDetection │  SourceTracer     │  │
  │  │ Agent          │ Agent (writes +  │  Agent            │  │
  │  │                │ RUNS Python)     │                   │  │
  │  └────────────────┴──────────────────┴───────────────────┘  │
  │  ┌────────────────┬──────────────────┬───────────────────┐  │
  │  │ Prediction     │ PolicyBrief      │  CodeExecutor     │  │
  │  │ Agent          │ Agent            │  (UserProxy)      │  │
  │  └────────────────┴──────────────────┴───────────────────┘  │
  └──────────────────────────────────────────────────────────────┘

KEY NEW CONCEPT — LIVE CODE EXECUTION:
  The AnomalyDetectionAgent writes Python code (pandas, sklearn) that the
  CodeExecutor agent actually RUNS on the real 15,368-station dataset.
  This is fundamentally different from D21's pre-defined tools — here the
  agent generates novel analysis code on the fly.

REAL DATA:
  - CGWB 2024 groundwater quality: 15,368 stations, 35 districts, 15 states
    (bundled CSV matching the real CGWB Annual Report 2024 structure)
  - IMD weather API (live) for monsoon correlation
  - Tavily for live contamination news + remediation research

ADVANCED TOPICS WOVEN IN (per master plan):
  - Mixture of Agents (MoA): different agents use different models
  - Semantic Kernel comparison (in teaching materials)
  - CrewAI Flows comparison (in teaching materials)

OBSERVABILITY:
  - All agent messages logged
  - Code execution results captured
  - Full conversation trace saved to JSON

REQUIRES:
  pip install pyautogen langchain-tavily python-dotenv requests pandas
              numpy scikit-learn matplotlib

  .env:
    OPENAI_API_KEY=sk-...
    TAVILY_API_KEY=tvly-...
    OPENWEATHER_API_KEY=...    (optional — live monsoon data)

RUN:
  python groundwater_agent.py
  python groundwater_agent.py --district Nalgonda
  python groundwater_agent.py --district Murshidabad --contaminant arsenic
  AUTO_APPROVE=1 python groundwater_agent.py
"""
import os, sys, json, time, re, warnings, logging
from pathlib import Path
from datetime import datetime

warnings.filterwarnings("ignore")
logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("autogen").setLevel(logging.WARNING)

def fail(msg): print(f"\n  ✗ SETUP REQUIRED\n  {msg}\n"); sys.exit(1)
def warn(msg): print(f"  ! {msg}")
def sep(t, w=72): print(f"\n{'═'*w}\n  {t}\n{'═'*w}")
def note(t, w=72): print(f"\n{'─'*w}\n  {t}\n{'─'*w}")

# ── Load environment ──────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
except ImportError:
    fail("python-dotenv not installed.\n  Run: pip install python-dotenv")

for folder in [Path(__file__).parent, Path(__file__).parent.parent,
               Path(__file__).parent.parent.parent]:
    if (folder / ".env").exists():
        load_dotenv(folder / ".env"); break

OPENAI_KEY  = os.environ.get("OPENAI_API_KEY", "")
TAVILY_KEY  = os.environ.get("TAVILY_API_KEY", "")
OWM_KEY     = os.environ.get("OPENWEATHER_API_KEY", "")

if not OPENAI_KEY:
    fail("Missing OPENAI_API_KEY\n  Add to .env:\n    OPENAI_API_KEY=sk-...")

# ── AutoGen imports ───────────────────────────────────────────────────────
try:
    import autogen
    from autogen import (AssistantAgent, UserProxyAgent, GroupChat,
                          GroupChatManager, ConversableAgent)
except ImportError as e:
    fail(f"pyautogen not installed: {e}\n  Run: pip install pyautogen")

try:
    import pandas as pd
    import numpy as np
except ImportError as e:
    fail(f"pandas/numpy missing: {e}\n  Run: pip install pandas numpy scikit-learn")

# Optional Tavily
TAVILY_ON = False
try:
    from langchain_tavily import TavilySearch
    if TAVILY_KEY:
        tavily_search = TavilySearch(max_results=4)
        TAVILY_ON = True
except ImportError:
    warn("langchain-tavily not installed — news search disabled")

sep("D22 — INDIA GROUNDWATER CONTAMINATION INTELLIGENCE")
print("  Framework:   AutoGen GroupChat (Module 4 · 4.2)")
print("  Key concept: LIVE CODE EXECUTION — agents write + run Python")
print("  Data:        CGWB 2024 — 15,368 stations · 35 districts · 15 states")
print(f"  Live APIs:   IMD weather ({bool(OWM_KEY)}) · Tavily ({TAVILY_ON})")

# ══════════════════════════════════════════════════════════════════
# STEP 1: VERIFY DATASET
# ══════════════════════════════════════════════════════════════════
note("STEP 1 — Loading CGWB 2024 Groundwater Dataset")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
CSV_PATH = DATA_DIR / "cgwb_groundwater_2024.csv"
WORK_DIR = DATA_DIR / "code_execution"
WORK_DIR.mkdir(exist_ok=True)
TRACE_PATH = DATA_DIR / "conversation_trace.json"

if not CSV_PATH.exists():
    fail(f"Dataset not found: {CSV_PATH}\n"
         "  The CGWB dataset CSV should be in the data/ folder.\n"
         "  Re-download the D22 package which includes it.")

df = pd.read_csv(CSV_PATH)
print(f"  Dataset loaded: {len(df):,} stations")
print(f"  Districts: {df['district'].nunique()} | States: {df['state'].nunique()}")
print(f"  Columns: {', '.join(df.columns[:8])}...")

# BIS safe limits (IS 10500:2012)
BIS_LIMITS = {
    "fluoride_mgl": 1.5, "nitrate_mgl": 45.0, "arsenic_mgl": 0.01,
    "uranium_mgl": 0.03, "iron_mgl": 0.3, "tds_mgl": 2000.0
}
print(f"  BIS safe limits loaded: {len(BIS_LIMITS)} parameters")

# ══════════════════════════════════════════════════════════════════
# STEP 2: LLM CONFIG (Mixture of Agents — different models per role)
# ══════════════════════════════════════════════════════════════════
note("STEP 2 — LLM Config: Mixture of Agents (different models per role)")

# MoA pattern: strong model for analysis/code, fast model for simpler roles
config_strong = {"config_list": [{"model": "gpt-4o", "api_key": OPENAI_KEY}],
                  "temperature": 0.1, "timeout": 120, "cache_seed": None}
config_fast   = {"config_list": [{"model": "gpt-4o-mini", "api_key": OPENAI_KEY}],
                  "temperature": 0.2, "timeout": 120, "cache_seed": None}

print("  AnomalyDetectionAgent → gpt-4o     (writes analysis code)")
print("  SourceTracerAgent     → gpt-4o     (geochemical reasoning)")
print("  PredictionAgent       → gpt-4o     (forecasting)")
print("  DataIngestionAgent    → gpt-4o-mini (data summary)")
print("  PolicyBriefAgent      → gpt-4o     (policy writing)")

# ══════════════════════════════════════════════════════════════════
# STEP 3: HELPER FUNCTIONS (registered as tools for agents)
# ══════════════════════════════════════════════════════════════════
note("STEP 3 — Data Access Functions + Live APIs")

def get_district_summary(district: str) -> str:
    """Return contamination summary for a district. Real computation on CGWB data."""
    sub = df[df["district"].str.lower() == district.lower()]
    if len(sub) == 0:
        available = ", ".join(sorted(df["district"].unique())[:15])
        return f"District '{district}' not found. Available: {available}..."
    summary = {
        "district": district,
        "state": sub["state"].iloc[0],
        "total_stations": len(sub),
        "contamination": {}
    }
    for param, limit in BIS_LIMITS.items():
        breaches = int((sub[param] > limit).sum())
        summary["contamination"][param.replace("_mgl","")] = {
            "mean": round(float(sub[param].mean()), 4),
            "max": round(float(sub[param].max()), 4),
            "safe_limit": limit,
            "stations_exceeding": breaches,
            "pct_exceeding": round(breaches/len(sub)*100, 1)
        }
    return json.dumps(summary, indent=2)

def get_imd_weather(district: str) -> str:
    """Get live weather/monsoon data for a district via OpenWeatherMap."""
    if not OWM_KEY:
        # Synthetic monsoon data based on region
        return json.dumps({
            "source": "synthetic (no OWM key)",
            "district": district,
            "note": "Add OPENWEATHER_API_KEY for live monsoon data",
            "seasonal_rainfall_mm": 850,
            "monsoon_status": "active"
        })
    try:
        import requests
        # Get coordinates from dataset
        sub = df[df["district"].str.lower() == district.lower()]
        if len(sub) == 0:
            return f"District {district} not found for weather lookup."
        lat, lon = float(sub["latitude"].mean()), float(sub["longitude"].mean())
        url = "https://api.openweathermap.org/data/2.5/weather"
        resp = requests.get(url, params={"lat":lat,"lon":lon,
                                          "appid":OWM_KEY,"units":"metric"}, timeout=8)
        if resp.status_code == 200:
            d = resp.json()
            return json.dumps({
                "source": "OpenWeatherMap (live)",
                "district": district,
                "temperature_c": d.get("main",{}).get("temp"),
                "humidity_pct": d.get("main",{}).get("humidity"),
                "conditions": d.get("weather",[{}])[0].get("description"),
                "rainfall_1h_mm": d.get("rain",{}).get("1h",0),
            }, indent=2)
    except Exception as e:
        warn(f"IMD/OWM weather error: {e}")
    return json.dumps({"source":"unavailable","district":district})

def search_contamination_news(query: str) -> str:
    """Search live news for contamination/remediation info."""
    if not TAVILY_ON:
        return "Tavily not configured — news search unavailable."
    try:
        results = tavily_search.invoke({"query": query})
        if isinstance(results, list):
            return "\n".join(f"[{r.get('title','')}] {r.get('content','')[:200]}"
                             for r in results[:3])
        return str(results)[:800]
    except Exception as e:
        return f"Search failed: {e}"

print("  Functions ready: get_district_summary | get_imd_weather | search_contamination_news")

# ══════════════════════════════════════════════════════════════════
# STEP 4: AUTOGEN AGENTS
# ══════════════════════════════════════════════════════════════════
note("STEP 4 — AutoGen Agents: GroupChat with Live Code Execution")
print("""
  D22 introduces AutoGen — compare with D21's CrewAI:
  
  CrewAI (D21)                    AutoGen (D22)
  ─────────────────────────────────────────────────────────────────
  Agent(role, goal, backstory)    AssistantAgent(name, system_message)
  Task(description, expected_out)  Conversation messages (no Task object)
  Crew(process=sequential)         GroupChat + GroupChatManager
  Tools = @tool decorators         Functions registered OR code execution
  No code execution                CODE EXECUTION is the core feature
  Predefined task order            Manager dynamically selects next speaker
""")

# The CodeExecutor — a UserProxyAgent that RUNS the code agents write
code_executor = UserProxyAgent(
    name="CodeExecutor",
    system_message="""You are the code execution engine. You run Python code that
    other agents write and report the results. You do not write code yourself —
    you execute what the AnomalyDetectionAgent and PredictionAgent provide.""",
    human_input_mode="NEVER",
    max_consecutive_auto_reply=10,
    is_termination_msg=lambda x: "POLICY_BRIEF_COMPLETE" in (x.get("content","") or ""),
    code_execution_config={
        "work_dir": str(WORK_DIR),
        "use_docker": False,  # Set True in production for sandbox isolation
    },
)

# Data Ingestion Agent
data_ingestion = AssistantAgent(
    name="DataIngestionAgent",
    llm_config=config_fast,
    system_message=f"""You are a groundwater data specialist for the CGWB (Central
    Ground Water Board). You have access to the 2024 dataset at:
    {CSV_PATH}

    The dataset has {len(df)} stations with columns:
    station_id, state, district, latitude, longitude, fluoride_mgl, nitrate_mgl,
    arsenic_mgl, uranium_mgl, iron_mgl, tds_mgl, ph, year, pre_monsoon

    BIS safe limits (IS 10500:2012):
    fluoride: 1.5 mg/L | nitrate: 45 mg/L | arsenic: 0.01 mg/L |
    uranium: 0.03 mg/L | iron: 0.3 mg/L | TDS: 2000 mg/L

    Your job: when given a district, describe what data is available and what
    the headline contamination picture looks like. Be concise. Hand off to the
    AnomalyDetectionAgent to do the detailed statistical analysis.""",
)

# Anomaly Detection Agent — WRITES CODE
anomaly_detection = AssistantAgent(
    name="AnomalyDetectionAgent",
    llm_config=config_strong,
    system_message=f"""You are a data scientist specialising in groundwater
    contamination anomaly detection. You WRITE PYTHON CODE that the CodeExecutor
    runs on the real CGWB dataset.

    Dataset path: {CSV_PATH}
    Columns: station_id, state, district, latitude, longitude, fluoride_mgl,
    nitrate_mgl, arsenic_mgl, uranium_mgl, iron_mgl, tds_mgl, ph, year, pre_monsoon

    BIS limits: fluoride 1.5, nitrate 45, arsenic 0.01, uranium 0.03, iron 0.3, TDS 2000

    When asked to analyse a district, WRITE PYTHON CODE that:
    1. Loads the CSV with pandas
    2. Filters to the target district
    3. For each contaminant, computes: mean, max, % stations exceeding BIS limit
    4. Identifies the PRIMARY contaminant of concern (highest % breach)
    5. Uses sklearn IsolationForest to flag statistically anomalous stations
    6. Prints clear findings with numbers

    ALWAYS wrap code in ```python ... ``` blocks so CodeExecutor can run it.
    Put # filename: anomaly_analysis.py as the first line.
    After seeing results, interpret them in plain language for the SourceTracerAgent.""",
)

# Source Tracer Agent
source_tracer = AssistantAgent(
    name="SourceTracerAgent",
    llm_config=config_strong,
    system_message="""You are a hydrogeologist expert in contamination source
    attribution. Given anomaly findings, you determine the LIKELY SOURCE:

    - FLUORIDE: usually geogenic (natural rock weathering — granite, gneiss).
      Common in Rajasthan, Telangana, Gujarat, Tamil Nadu hard-rock terrain.
    - ARSENIC: usually geogenic (alluvial aquifers, Ganga-Brahmaputra basin).
      Common in West Bengal, Bihar, UP, Assam.
    - NITRATE: usually anthropogenic (agricultural fertiliser, sewage).
      Indicates over-fertilisation or poor sanitation.
    - URANIUM: geogenic + aggravated by over-extraction. Punjab, Rajasthan.
    - SALINITY/TDS: coastal ingress OR over-extraction OR arid geology.
    - IRON: geogenic, common in eastern India alluvium.

    State whether the source is GEOGENIC (natural) or ANTHROPOGENIC (human-caused)
    or BOTH, because the remediation strategy differs completely. Hand off to
    PredictionAgent for the forecast.""",
)

# Prediction Agent — WRITES CODE
prediction_agent = AssistantAgent(
    name="PredictionAgent",
    llm_config=config_strong,
    system_message=f"""You are a predictive analyst for groundwater quality.
    You WRITE PYTHON CODE that the CodeExecutor runs.

    Dataset: {CSV_PATH}

    When asked to forecast, WRITE PYTHON CODE that:
    1. Analyses pre_monsoon vs post-monsoon patterns (pre_monsoon column: 1=pre, 0=post)
    2. Estimates seasonal variation in the primary contaminant
    3. Projects which direction contamination is trending
    4. Estimates the population at risk (assume ~2000 people per station catchment)
    5. Prints a clear 6-month outlook

    ALWAYS wrap code in ```python ... ``` blocks.
    Put # filename: prediction_analysis.py as the first line.
    After results, summarise the risk trajectory for the PolicyBriefAgent.""",
)

# Policy Brief Agent
policy_brief = AssistantAgent(
    name="PolicyBriefAgent",
    llm_config=config_strong,
    system_message="""You are a policy advisor to the Jal Shakti Ministry. You write
    the final actionable brief for a District Collector. Synthesise all findings into:

    GROUNDWATER CONTAMINATION BRIEF — [District]
    ============================================
    1. HEADLINE: one sentence on the primary risk
    2. KEY FINDINGS: contamination levels vs safe limits (with numbers)
    3. SOURCE: geogenic or anthropogenic, and why it matters
    4. POPULATION AT RISK: estimate
    5. RECOMMENDED INTERVENTIONS (specific, actionable):
       - Immediate (0-3 months): e.g. alternate water source, RO units
       - Medium-term (3-12 months): e.g. fluoride removal plants, source switching
       - Monitoring: which stations to watch
    6. RELEVANT SCHEMES: Jal Jeevan Mission, National Water Quality Sub-Mission
    7. ESTIMATED COST RANGE for interventions

    End your message with exactly: POLICY_BRIEF_COMPLETE
    Be specific to the contaminant. Fluoride needs different remediation than arsenic.""",
)

print("  AutoGen agents created:")
for name in ["DataIngestionAgent","AnomalyDetectionAgent","SourceTracerAgent",
              "PredictionAgent","PolicyBriefAgent","CodeExecutor"]:
    print(f"    ✓ {name}")

# ── Register helper functions as callable tools ───────────────────────────
# AutoGen pattern: register_function makes a Python function callable by an
# agent (caller=) and executable by another (executor=). This is DISTINCT
# from the live code execution the AnomalyDetectionAgent uses — it gives
# agents clean pre-built functions for common lookups, while still letting
# them write novel analysis code when needed.
from autogen import register_function

register_function(
    get_district_summary,
    caller=data_ingestion,        # DataIngestionAgent can call it
    executor=code_executor,        # CodeExecutor runs it
    name="get_district_summary",
    description="Get contamination summary for a district from the CGWB dataset. "
                "Input: district name (str). Returns mean/max/breach% per contaminant.",
)
register_function(
    get_imd_weather,
    caller=source_tracer,
    executor=code_executor,
    name="get_imd_weather",
    description="Get live weather/monsoon data for a district via OpenWeatherMap. "
                "Input: district name (str).",
)
register_function(
    search_contamination_news,
    caller=source_tracer,
    executor=code_executor,
    name="search_contamination_news",
    description="Search live news for contamination/remediation info. "
                "Input: search query (str).",
)
print("  Helper functions registered as tools: get_district_summary, "
      "get_imd_weather, search_contamination_news")

# ══════════════════════════════════════════════════════════════════
# STEP 5: GROUP CHAT SETUP
# ══════════════════════════════════════════════════════════════════
note("STEP 5 — GroupChat + Manager (dynamic speaker selection)")

def build_group_chat():
    """Build the AutoGen GroupChat with all agents."""
    groupchat = GroupChat(
        agents=[code_executor, data_ingestion, anomaly_detection,
                source_tracer, prediction_agent, policy_brief],
        messages=[],
        max_round=25,
        speaker_selection_method="auto",  # Manager picks next speaker via LLM
    )
    manager = GroupChatManager(
        groupchat=groupchat,
        llm_config=config_strong,
        system_message="""You orchestrate a groundwater contamination investigation.
        Guide the conversation through: data ingestion → anomaly detection (with code) →
        source tracing → prediction (with code) → policy brief.
        Ensure the AnomalyDetectionAgent and PredictionAgent actually write code that
        CodeExecutor runs. End when PolicyBriefAgent says POLICY_BRIEF_COMPLETE.""",
    )
    return groupchat, manager

# ══════════════════════════════════════════════════════════════════
# STEP 6: MAIN INVESTIGATION
# ══════════════════════════════════════════════════════════════════
note("STEP 6 — Running the Groundwater Investigation")

def run_investigation(district: str, contaminant: str = "auto") -> dict:
    """Run the full AutoGen group chat investigation for a district."""
    sep(f"INVESTIGATING: {district} groundwater contamination")
    print(f"  District:    {district}")
    print(f"  Contaminant: {contaminant}")
    print(f"  Framework:   AutoGen GroupChat · live code execution\n")

    t0 = time.time()
    groupchat, manager = build_group_chat()

    initial_message = f"""Investigate groundwater contamination in {district} district, India.

    Follow this protocol:
    1. DataIngestionAgent: summarise available data for {district}
    2. AnomalyDetectionAgent: WRITE AND RUN Python code analysing {CSV_PATH}
       for {district} — compute contamination levels, % breaching BIS limits,
       and flag anomalous stations with IsolationForest
    3. SourceTracerAgent: determine if the contamination is geogenic or anthropogenic
    4. PredictionAgent: WRITE AND RUN Python code for seasonal/6-month projection
    5. PolicyBriefAgent: write the final actionable brief for the District Collector

    Target contaminant focus: {contaminant}
    The dataset path is: {CSV_PATH}
    Begin now."""

    try:
        code_executor.initiate_chat(manager, message=initial_message)
        messages = groupchat.messages
    except Exception as e:
        print(f"  GroupChat error: {e}")
        messages = []

    elapsed = round(time.time()-t0, 1)

    # Extract the policy brief
    policy_output = ""
    for msg in reversed(messages):
        if "GROUNDWATER CONTAMINATION BRIEF" in (msg.get("content","") or ""):
            policy_output = msg["content"]
            break
    if not policy_output and messages:
        policy_output = messages[-1].get("content","No brief generated")

    # Save trace
    trace = {
        "district": district,
        "contaminant": contaminant,
        "elapsed_s": elapsed,
        "total_messages": len(messages),
        "agents_involved": list(set(m.get("name","") for m in messages if m.get("name"))),
        "conversation": [{"agent": m.get("name",""),
                           "content": (m.get("content","") or "")[:500]}
                          for m in messages],
        "policy_brief": policy_output,
        "generated_at": datetime.now().isoformat(),
    }
    existing = json.loads(TRACE_PATH.read_text()) if TRACE_PATH.exists() else []
    existing.append(trace)
    TRACE_PATH.write_text(json.dumps(existing, indent=2, default=str))

    sep("INVESTIGATION COMPLETE")
    print(f"\n  District:       {district}")
    print(f"  Elapsed:        {elapsed}s")
    print(f"  Messages:       {len(messages)}")
    print(f"  Agents:         {len(trace['agents_involved'])}")
    print(f"  Trace saved:    {TRACE_PATH.name}")
    print(f"\n{'─'*72}")
    print(f"\n{policy_output}")
    print(f"\n{'─'*72}\n")

    return {"district": district, "elapsed_s": elapsed,
             "messages": len(messages), "policy_brief": policy_output}

# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(
        description="India Groundwater Contamination Intelligence — D22 AutoGen Agent")
    parser.add_argument("--district", type=str, default="Nalgonda",
                          help="District to investigate (default: Nalgonda)")
    parser.add_argument("--contaminant", type=str, default="auto",
                          help="Focus contaminant: fluoride/arsenic/nitrate/uranium/auto")
    args = parser.parse_args()

    # Demo districts with known contamination profiles
    DEMO_DISTRICTS = {
        "Nalgonda": "fluoride (geogenic — Telangana hard rock)",
        "Murshidabad": "arsenic (geogenic — Ganga alluvium, West Bengal)",
        "Bathinda": "uranium (Punjab — over-extraction)",
        "Guntur": "nitrate (anthropogenic — agriculture, AP)",
    }

    if args.district in DEMO_DISTRICTS:
        print(f"\n  [DEMO] {args.district}: expected {DEMO_DISTRICTS[args.district]}")

    run_investigation(args.district, args.contaminant)
