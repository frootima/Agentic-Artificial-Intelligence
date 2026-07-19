"""
crop_agent_server.py — D25: Crop Failure & Food Security Alert System
======================================================================
Module 4 · Day 25 · LangGraph StateGraph + FastAPI + n8n

THE PROBLEM (Real, India-Specific):
  India loses ₹50,000+ crore annually to crop failures that were
  predictable 4-6 weeks in advance. District Collectors receive satellite
  data (NDVI), weather data (IMD), and mandi price data (Agmarknet) as
  SEPARATE reports from SEPARATE departments. No system cross-references
  all three into a single food security risk alert.

  This system does — using LangGraph's state machine to pass signals
  through dedicated reasoning nodes, served via FastAPI so n8n can
  trigger it on a schedule and route CRITICAL alerts automatically.

KEY TEACHING CONTRAST with D21-D24:
  D21 CrewAI     → role-based agents, declarative tasks
  D22-D23 AutoGen → code-executing agents, GroupChat dynamics
  D24 ADK + A2A  → distributed services, network protocol
  D25 LangGraph  → EXPLICIT STATE MACHINE with typed state
                   You define NODES + EDGES + STATE explicitly.
                   The graph structure IS the agent logic.
                   FastAPI exposes it as an HTTP service.
                   n8n orchestrates it visually.

LANGGRAPH STATE MACHINE (4 nodes):
  ┌─────────────────────────────────────────────────────┐
  │              FoodSecurityState (TypedDict)           │
  │  district · ndvi · rainfall · mandi · risk_level    │
  │  ndvi_assessment · climate_assessment · alert        │
  └─────────────────────────────────────────────────────┘
       │
       ▼
  [fetch_signals] → [assess_ndvi] → [assess_climate] → [synthesise_alert]
       │                  │                │                    │
   Load NDVI         Score NDVI       Check rainfall      Combine all 3
   + mandi CSV       stress           deficit vs           signals → risk
   + call           → CRITICAL/        historical           level + action
   OpenMeteo        STRESS/OK          → HIGH/MOD/OK        brief

SETUP (2 terminals + browser):
  pip install langgraph langchain-openai fastapi uvicorn requests pandas
              python-dotenv agentops

  Terminal 1: npx n8n          (if Node.js installed — workflow at :5678)
              OR just use Streamlit: streamlit run crop_agent_app.py

  Terminal 2: uvicorn crop_agent_server:app --host localhost --port 8000

  Then: POST http://localhost:8000/assess  {"district":"Marathwada"}
  OR:   Import n8n_workflow.json into n8n → trigger it

REAL APIs:
  OpenMeteo (live, keyless): open-meteo.com — weather + rainfall
  NDVI: bundled synthetic data (real MODIS range, clearly labelled)
        Production swap: NASA Earthdata API + earthaccess Python package
  Mandi: bundled Agmarknet-structured data
         Production swap: data.gov.in/resource/current-daily-price-list

REQUIRES .env:
  OPENAI_API_KEY=sk-...
  AGENTOPS_API_KEY=...   (optional)
"""
import os, sys, json, time, uuid, requests
from pathlib import Path
from datetime import datetime, date
from typing import TypedDict, Optional
import pandas as pd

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
def fail(msg): print(f"\n  ✗ {msg}\n"); sys.exit(1)

# ── AgentOps: BEFORE LangGraph/OpenAI imports ─────────────────────────────
AGENTOPS_KEY = os.environ.get("AGENTOPS_API_KEY", "")
AGENTOPS_ON  = False
_ao = None
if AGENTOPS_KEY:
    try:
        import agentops as _ao
    except ImportError:
        print("  ⚠️  AgentOps: NOT INSTALLED — pip install agentops")
        _ao = None
    if _ao:
        try:
            os.environ["AGENTOPS_API_KEY"] = AGENTOPS_KEY
            _ao.init(api_key=AGENTOPS_KEY,
                     tags=["crop-failure","d25","langgraph","fastapi","food-security"])
            AGENTOPS_ON = True
            print("  ✅ AgentOps: ON — https://app.agentops.ai → Traces tab")
        except Exception as e:
            print(f"  ⚠️  AgentOps init failed: {e}")
            print(f"  ▶  pip install agentops --upgrade")

OPENAI_KEY = os.environ.get("OPENAI_API_KEY", "")
if not OPENAI_KEY:
    fail("Missing OPENAI_API_KEY\n  Add to .env:\n    OPENAI_API_KEY=sk-...")

# ── LangGraph + LangChain imports ─────────────────────────────────────────
try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import MemorySaver
except ImportError as e:
    fail(f"langgraph not installed: {e}\n  Run: pip install langgraph")
try:
    from langchain_openai import ChatOpenAI
    from langchain_core.messages import HumanMessage, SystemMessage
except ImportError as e:
    fail(f"langchain-openai not installed: {e}\n  Run: pip install langchain-openai")

# ── FastAPI ───────────────────────────────────────────────────────────────
try:
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
    import uvicorn
except ImportError as e:
    fail(f"fastapi not installed: {e}\n  Run: pip install fastapi uvicorn")

# ── Data paths ────────────────────────────────────────────────────────────
DATA_DIR   = Path(__file__).parent / "data"
NDVI_CSV   = DATA_DIR / "ndvi_india_2024.csv"
MANDI_CSV  = DATA_DIR / "mandi_prices_2024.csv"
TRACE_PATH = DATA_DIR / "d25_traces.json"

for path in [NDVI_CSV, MANDI_CSV]:
    if not path.exists():
        fail(f"Dataset missing: {path}\n  Re-download the D25 package.")

# Load datasets once at startup
DF_NDVI  = pd.read_csv(NDVI_CSV)
DF_MANDI = pd.read_csv(MANDI_CSV)

# All available districts (for validation)
VALID_DISTRICTS = sorted(DF_NDVI["district"].unique().tolist())

# BIS/Govt reference: normal mandi price range for alert thresholding
CROP_PRICE_BASELINE = {
    "cotton": 6500, "soybean": 4500, "onion": 1500, "chilli": 9000,
    "rice": 2100, "maize": 1900, "groundnut": 5200, "tomato": 1800,
    "tobacco": 11000, "tur dal": 7500,
}

# ══════════════════════════════════════════════════════════════════
# LANGGRAPH STATE — the typed dict that flows through every node
# This is what makes LangGraph different from D21-D24:
# ALL state is explicit, typed, and inspectable at every step.
# ══════════════════════════════════════════════════════════════════
class FoodSecurityState(TypedDict):
    # Inputs
    district: str
    session_id: str
    assessment_date: str

    # Signal data (populated by fetch_signals)
    ndvi_data: Optional[dict]
    weather_data: Optional[dict]
    mandi_data: Optional[dict]
    primary_crop: Optional[str]

    # Assessments (populated by assess_* nodes)
    ndvi_assessment: Optional[dict]
    climate_assessment: Optional[dict]
    price_assessment: Optional[dict]

    # Final output (populated by synthesise_alert)
    risk_level: Optional[str]      # CRITICAL / HIGH / MODERATE / LOW
    alert: Optional[str]           # full alert text for District Collector
    elapsed_s: Optional[float]
    error: Optional[str]

# LLM — used only in synthesise_alert (the reasoning step)
llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=OPENAI_KEY)

# ══════════════════════════════════════════════════════════════════
# NODE 1: fetch_signals — pull all three data sources
# ══════════════════════════════════════════════════════════════════
def fetch_signals(state: FoodSecurityState) -> FoodSecurityState:
    """Fetch NDVI (bundled), weather (OpenMeteo live), mandi prices (bundled)."""
    district = state["district"]
    today    = state.get("assessment_date", date.today().isoformat())

    # ── NDVI: most recent 4 weeks for district ──
    ndvi_sub = DF_NDVI[DF_NDVI["district"] == district].sort_values("date")
    if ndvi_sub.empty:
        return {**state, "error": f"District '{district}' not in NDVI dataset. "
                f"Valid districts: {VALID_DISTRICTS[:5]}..."}
    latest_ndvi = ndvi_sub.tail(4)
    crop = ndvi_sub["primary_crop"].iloc[-1]
    ndvi_current = float(latest_ndvi["ndvi"].iloc[-1])
    ndvi_4wk_avg = float(latest_ndvi["ndvi"].mean())
    ndvi_trend   = float(latest_ndvi["ndvi"].diff().mean())  # + = recovering, - = declining
    state["ndvi_data"] = {
        "district": district, "primary_crop": crop,
        "ndvi_current": round(ndvi_current, 3),
        "ndvi_4wk_avg": round(ndvi_4wk_avg, 3),
        "ndvi_trend": round(ndvi_trend, 4),
        "ndvi_status": latest_ndvi["ndvi_status"].iloc[-1],
        "source": "MODIS MOD13Q1 (synthetic — real value range)",
    }
    state["primary_crop"] = crop

    # ── Weather: OpenMeteo (live, free, keyless) ──
    # Gets last 30 days of actual weather for the district's approximate coordinates
    DISTRICT_COORDS = {
        "Vidarbha": (20.56, 78.96), "Marathwada": (19.88, 75.33),
        "Nashik": (19.99, 73.79),   "Guntur": (16.30, 80.44),
        "Krishna": (16.52, 80.52),  "Warangal": (17.97, 79.59),
        "Nalgonda": (17.05, 79.27), "Medak": (18.04, 78.26),
        "Raichur": (16.20, 77.36),  "Bellary": (15.15, 76.93),
        "Bidar": (17.91, 77.52),    "Kurnool": (15.83, 78.05),
        "Chittoor": (13.22, 79.10), "Prakasam": (15.35, 79.62),
        "Nandurbar": (21.37, 74.23),"Yavatmal": (20.39, 78.12),
        "Osmanabad": (18.18, 76.04),"Latur": (18.40, 76.56),
        "Jalna": (19.84, 75.88),    "Aurangabad": (19.88, 75.32),
    }
    lat, lon = DISTRICT_COORDS.get(district, (20.0, 78.0))
    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "daily": "precipitation_sum,temperature_2m_max,temperature_2m_min",
                "past_days": 30, "forecast_days": 7,
                "timezone": "Asia/Kolkata"
            }, timeout=12)
        if r.status_code == 200:
            d = r.json()["daily"]
            total_rain_30d = sum(x for x in d["precipitation_sum"][:30] if x)
            avg_max_temp   = sum(d["temperature_2m_max"][:30]) / 30
            forecast_rain  = sum(x for x in d["precipitation_sum"][30:] if x)
            state["weather_data"] = {
                "source": "Open-Meteo (live)",
                "district": district,
                "lat": lat, "lon": lon,
                "rainfall_last_30d_mm": round(total_rain_30d, 1),
                "avg_max_temp_c": round(avg_max_temp, 1),
                "rainfall_forecast_7d_mm": round(forecast_rain, 1),
                "normal_kharif_30d_mm": 120.0,  # IMD normal: ~120mm/30d kharif
            }
        else:
            state["weather_data"] = {"source": "Open-Meteo", "error": f"HTTP {r.status_code}",
                                      "rainfall_last_30d_mm": 80.0}
    except Exception as e:
        state["weather_data"] = {"source": "Open-Meteo", "error": str(e),
                                  "rainfall_last_30d_mm": 80.0}

    # ── Mandi prices: last 4 weeks for district's primary crop ──
    mandi_sub = DF_MANDI[
        (DF_MANDI["district"] == district) &
        (DF_MANDI["commodity"] == crop)
    ].sort_values("date")
    if not mandi_sub.empty:
        recent = mandi_sub.tail(4)
        modal_now    = float(recent["modal_price_per_quintal"].iloc[-1])
        modal_4wk    = float(recent["modal_price_per_quintal"].mean())
        baseline     = CROP_PRICE_BASELINE.get(crop, 4000)
        price_vs_base= round((modal_now - baseline) / baseline * 100, 1)
        state["mandi_data"] = {
            "source": "Agmarknet (synthetic — real structure)",
            "district": district, "commodity": crop,
            "modal_price_now": round(modal_now),
            "modal_price_4wk_avg": round(modal_4wk),
            "baseline_price": baseline,
            "price_change_vs_baseline_pct": price_vs_base,
            "arrivals_tonnes": int(recent["arrivals_tonnes"].mean()),
        }
    else:
        state["mandi_data"] = {"source": "Agmarknet", "commodity": crop,
                                "error": "No price data for this district+crop"}
    return state

# ══════════════════════════════════════════════════════════════════
# NODE 2: assess_ndvi — score NDVI stress level
# ══════════════════════════════════════════════════════════════════
def assess_ndvi(state: FoodSecurityState) -> FoodSecurityState:
    """Convert raw NDVI numbers into a structured stress assessment."""
    if state.get("error"):
        return state
    ndvi = state["ndvi_data"]
    val  = ndvi["ndvi_current"]
    trend= ndvi["ndvi_trend"]

    if val < 0.20:
        level = "CRITICAL"
        detail = f"NDVI {val} is below 0.20 — severe crop stress, likely partial/total failure"
    elif val < 0.35:
        level = "HIGH"
        detail = f"NDVI {val} is in 0.20-0.35 range — significant stress, yield loss likely"
    elif val < 0.45:
        level = "MODERATE"
        detail = f"NDVI {val} in 0.35-0.45 — moderate stress, monitor closely"
    else:
        level = "LOW"
        detail = f"NDVI {val} above 0.45 — crops appear healthy"

    trend_note = ("Declining ↓ — stress worsening" if trend < -0.01 else
                  "Recovering ↑" if trend > 0.01 else "Stable →")

    state["ndvi_assessment"] = {
        "stress_level": level,
        "ndvi_value": val,
        "trend": trend_note,
        "detail": detail,
        "crop": ndvi.get("primary_crop"),
    }
    return state

# ══════════════════════════════════════════════════════════════════
# NODE 3: assess_climate — score rainfall deficit
# ══════════════════════════════════════════════════════════════════
def assess_climate(state: FoodSecurityState) -> FoodSecurityState:
    """Score rainfall against IMD kharif normals."""
    if state.get("error"):
        return state
    w = state["weather_data"]
    if "error" in w:
        state["climate_assessment"] = {"level": "UNKNOWN",
            "detail": f"Weather API error: {w['error']}"}
        return state

    rain     = w.get("rainfall_last_30d_mm", 80)
    normal   = w.get("normal_kharif_30d_mm", 120)
    deficit  = round((normal - rain) / normal * 100, 1)
    forecast = w.get("rainfall_forecast_7d_mm", 0)
    temp     = w.get("avg_max_temp_c", 32)

    if deficit > 40:
        level = "CRITICAL"
        detail = f"{deficit:.0f}% rainfall deficit vs IMD normal — severe drought conditions"
    elif deficit > 20:
        level = "HIGH"
        detail = f"{deficit:.0f}% rainfall deficit — significant dry spell"
    elif deficit > 0:
        level = "MODERATE"
        detail = f"{deficit:.0f}% below normal — minor deficit, monitor"
    else:
        level = "LOW"
        detail = "Rainfall at or above normal"

    heat_flag = temp > 38
    state["climate_assessment"] = {
        "level": level,
        "rainfall_30d_mm": rain,
        "deficit_pct": deficit,
        "forecast_7d_mm": forecast,
        "avg_max_temp_c": temp,
        "heat_stress_flag": heat_flag,
        "detail": detail + (f". Heat stress: {temp}°C avg max." if heat_flag else ""),
    }
    return state

# ══════════════════════════════════════════════════════════════════
# NODE 4: synthesise_alert — LLM combines all 3 signals → alert
# ══════════════════════════════════════════════════════════════════
def synthesise_alert(state: FoodSecurityState) -> FoodSecurityState:
    """Use GPT-4o-mini to synthesise all three signals into a District Collector alert."""
    if state.get("error"):
        state["risk_level"] = "UNKNOWN"
        state["alert"] = f"Assessment failed: {state['error']}"
        return state

    ndvi_a  = state.get("ndvi_assessment", {})
    clim_a  = state.get("climate_assessment", {})
    mandi_d = state.get("mandi_data", {})
    weather = state.get("weather_data", {})

    # Determine overall risk from the worst signal
    levels = {"CRITICAL": 4, "HIGH": 3, "MODERATE": 2, "LOW": 1, "UNKNOWN": 0}
    ndvi_lvl  = ndvi_a.get("stress_level","LOW")
    clim_lvl  = clim_a.get("level","LOW")
    overall   = max([ndvi_lvl, clim_lvl], key=lambda x: levels.get(x, 0))

    # Price shock check
    price_chg = mandi_d.get("price_change_vs_baseline_pct", 0)
    if price_chg > 30 and levels.get(overall, 0) < 3:
        overall = "HIGH"  # price spike elevates risk even if NDVI/weather moderate

    prompt = f"""You are a food security analyst for India's district administration.
Synthesise these three signals into a DISTRICT COLLECTOR ALERT:

DISTRICT: {state['district']}
PRIMARY CROP: {state.get('primary_crop', 'unknown')}
ASSESSMENT DATE: {state.get('assessment_date')}

SIGNAL 1 — SATELLITE (NDVI):
  Stress level: {ndvi_lvl}
  {ndvi_a.get('detail','')}
  Trend: {ndvi_a.get('trend','')}

SIGNAL 2 — CLIMATE (Open-Meteo live):
  Risk level: {clim_lvl}
  {clim_a.get('detail','')}
  Rainfall 30d: {weather.get('rainfall_last_30d_mm')}mm (normal: 120mm)
  7-day forecast: {weather.get('rainfall_forecast_7d_mm')}mm

SIGNAL 3 — MANDI PRICES (Agmarknet):
  Current modal price: ₹{mandi_d.get('modal_price_now',0)}/quintal
  vs baseline: {price_chg:+.1f}%
  Arrivals trend: {mandi_d.get('arrivals_tonnes')} tonnes/week

OVERALL RISK: {overall}

Write a concise FOOD SECURITY ALERT in this format:
FOOD SECURITY ALERT — {state['district'].upper()} DISTRICT
============================================================
RISK LEVEL    : {overall}
DATE          : {state.get('assessment_date')}
PRIMARY CROP  : {state.get('primary_crop','')}

SIGNAL SUMMARY:
• Satellite (NDVI): [key finding]
• Climate:          [key finding]
• Market (Mandi):   [key finding]

KEY CONCERN    : [one sentence — the most urgent issue]
IMMEDIATE ACTION (if CRITICAL/HIGH):
  • [specific action 1]
  • [specific action 2]
MEDIUM-TERM    : [1-2 sentences]
SCHEMES        : [relevant central/state schemes, e.g. PMFBY, NFSA, e-NAM]
DISCLAIMER     : This is AI-generated decision support. District Collector confirms."""

    try:
        response = llm.invoke([
            SystemMessage(content="You are a food security alert system for Indian district administration."),
            HumanMessage(content=prompt)
        ])
        alert_text = response.content
    except Exception as e:
        alert_text = f"LLM synthesis failed: {e}\n\nManual assessment: Risk Level = {overall}"

    state["risk_level"] = overall
    state["alert"]      = alert_text
    return state

# ══════════════════════════════════════════════════════════════════
# BUILD THE LANGGRAPH STATE MACHINE
# ══════════════════════════════════════════════════════════════════
# This is the key visual: nodes + edges = the agent's logic made explicit
def build_graph():
    builder = StateGraph(FoodSecurityState)

    # Add nodes
    builder.add_node("fetch_signals",   fetch_signals)
    builder.add_node("assess_ndvi",     assess_ndvi)
    builder.add_node("assess_climate",  assess_climate)
    builder.add_node("synthesise_alert",synthesise_alert)

    # Add edges (deterministic flow — no LLM routing needed here)
    builder.add_edge(START,              "fetch_signals")
    builder.add_edge("fetch_signals",   "assess_ndvi")
    builder.add_edge("assess_ndvi",     "assess_climate")
    builder.add_edge("assess_climate",  "synthesise_alert")
    builder.add_edge("synthesise_alert", END)

    # MemorySaver = in-memory checkpointing (no PostgreSQL needed for class)
    return builder.compile(checkpointer=MemorySaver())

graph = build_graph()

# ══════════════════════════════════════════════════════════════════
# FASTAPI APP — thin HTTP layer over the LangGraph graph
# n8n calls POST /assess, gets back the structured alert
# ══════════════════════════════════════════════════════════════════
app = FastAPI(
    title="D25 Crop Failure & Food Security Alert API",
    description="LangGraph state machine exposed via FastAPI. "
                "Called by n8n workflow to assess district food security risk.",
    version="1.0.0",
)
app.add_middleware(CORSMiddleware, allow_origins=["*"],
                   allow_methods=["*"], allow_headers=["*"])

class AssessRequest(BaseModel):
    district: str
    assessment_date: Optional[str] = None

class AssessResponse(BaseModel):
    session_id: str
    district: str
    risk_level: str
    primary_crop: str
    ndvi_status: str
    rainfall_deficit_pct: float
    price_change_pct: float
    alert: str
    elapsed_s: float

@app.get("/health")
def health():
    return {"status": "ok", "agent": "D25 Food Security", "framework": "LangGraph+FastAPI",
            "districts_available": len(VALID_DISTRICTS)}

@app.get("/districts")
def list_districts():
    return {"districts": VALID_DISTRICTS}

@app.post("/assess", response_model=AssessResponse)
def assess_district(req: AssessRequest):
    """Main endpoint — n8n calls this with a district name.
    Runs the LangGraph state machine and returns a structured alert."""
    if req.district not in VALID_DISTRICTS:
        raise HTTPException(
            status_code=422,
            detail=f"District '{req.district}' not found. Valid: {VALID_DISTRICTS}"
        )
    session_id = str(uuid.uuid4())[:12]
    t0 = time.time()

    initial_state: FoodSecurityState = {
        "district": req.district,
        "session_id": session_id,
        "assessment_date": req.assessment_date or date.today().isoformat(),
        "ndvi_data": None, "weather_data": None, "mandi_data": None,
        "primary_crop": None, "ndvi_assessment": None,
        "climate_assessment": None, "price_assessment": None,
        "risk_level": None, "alert": None, "elapsed_s": None, "error": None,
    }
    config = {"configurable": {"thread_id": session_id}}

    try:
        final = graph.invoke(initial_state, config=config)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Graph execution failed: {e}")

    if final.get("error"):
        raise HTTPException(status_code=422, detail=final["error"])

    elapsed = round(time.time() - t0, 1)

    # Save trace
    trace = {
        "session_id": session_id, "district": req.district,
        "risk_level": final.get("risk_level","UNKNOWN"),
        "elapsed_s": elapsed,
        "agentops_on": AGENTOPS_ON,
        "ndvi": final.get("ndvi_data",{}),
        "weather": final.get("weather_data",{}),
        "mandi": final.get("mandi_data",{}),
        "alert_preview": (final.get("alert","") or "")[:300],
        "generated_at": datetime.now().isoformat(),
    }
    existing = json.loads(TRACE_PATH.read_text()) if TRACE_PATH.exists() else []
    existing.append(trace)
    TRACE_PATH.write_text(json.dumps(existing, indent=2, default=str))

    if AGENTOPS_ON and _ao:
        try: _ao.end_trace()
        except Exception: pass

    return AssessResponse(
        session_id=session_id,
        district=req.district,
        risk_level=final.get("risk_level","UNKNOWN"),
        primary_crop=final.get("primary_crop","unknown"),
        ndvi_status=final.get("ndvi_data",{}).get("ndvi_status","UNKNOWN"),
        rainfall_deficit_pct=final.get("climate_assessment",{}).get("deficit_pct",0.0),
        price_change_pct=final.get("mandi_data",{}).get("price_change_vs_baseline_pct",0.0),
        alert=final.get("alert","No alert generated"),
        elapsed_s=elapsed,
    )

# ══════════════════════════════════════════════════════════════════
# CLI DEMO (run directly to test without n8n or Streamlit)
# ══════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="D25 Crop Failure Alert — LangGraph+FastAPI")
    p.add_argument("--district", default="Marathwada",
                   help=f"District to assess. Options: {VALID_DISTRICTS[:5]}...")
    p.add_argument("--serve", action="store_true",
                   help="Start the FastAPI server instead of running CLI demo")
    args = p.parse_args()

    if args.serve:
        print("\n  Starting D25 FastAPI server...")
        print("  LangGraph agent at: http://localhost:8000")
        print("  Swagger docs at:    http://localhost:8000/docs")
        print("  Health check:       http://localhost:8000/health")
        print("  n8n workflow calls: POST http://localhost:8000/assess")
        uvicorn.run("crop_agent_server:app", host="localhost", port=8000, reload=False)
    else:
        print(f"\n{'═'*72}")
        print(f"  D25 — CROP FAILURE & FOOD SECURITY ALERT SYSTEM")
        print(f"  LangGraph StateGraph + FastAPI · OpenMeteo live · NDVI + Mandi")
        print(f"{'═'*72}")
        print(f"\n  [CLI DEMO] District: {args.district}")
        print(f"  Running LangGraph state machine: fetch → assess_ndvi → assess_climate → synthesise\n")

        session_id = str(uuid.uuid4())[:12]
        t0 = time.time()
        initial: FoodSecurityState = {
            "district": args.district, "session_id": session_id,
            "assessment_date": date.today().isoformat(),
            "ndvi_data": None, "weather_data": None, "mandi_data": None,
            "primary_crop": None, "ndvi_assessment": None,
            "climate_assessment": None, "price_assessment": None,
            "risk_level": None, "alert": None, "elapsed_s": None, "error": None,
        }
        config = {"configurable": {"thread_id": session_id}}
        final = graph.invoke(initial, config=config)
        elapsed = round(time.time() - t0, 1)

        if final.get("error"):
            print(f"  ✗ Error: {final['error']}")
        else:
            print(f"\n  {'─'*68}")
            print(final.get("alert","No alert"))
            print(f"\n  {'─'*68}")
            print(f"\n  Session: {session_id} | Elapsed: {elapsed}s | Risk: {final.get('risk_level')}")
            print(f"  To start server: python crop_agent_server.py --serve")
            print(f"  Then: curl -X POST http://localhost:8000/assess -H 'Content-Type: application/json' "
                  f"-d '{{\"district\":\"{args.district}\"}}'")
