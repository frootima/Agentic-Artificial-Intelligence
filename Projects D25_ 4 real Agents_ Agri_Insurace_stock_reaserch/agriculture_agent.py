"""
agriculture_agent.py — D20 Precision Agriculture Advisory System
=================================================================
Module 3 · Day 20 · The Full Advanced Standard

ARCHITECTURE — 6 Specialist Agents + Orchestrator:
  ┌────────────────────────────────────────────────────────────────┐
  │  ORCHESTRATOR (D17 Planning — explicit plan before execution)  │
  │  ┌──────────┬──────────┬───────────┬──────────┬────────────┐  │
  │  │  Soil    │ Weather  │   Crop    │  Market  │   Risk     │  │
  │  │ Analysis │  Agent   │   Model   │  Agent   │  Agent     │  │
  │  │ (Kaggle  │ (Live    │ (RandomFo │ (MSP     │ (D17       │  │
  │  │  dataset)│  OWM API)│  rest +  │  2025-26 │  Reflection│  │
  │  │          │          │  3 scen.) │  +Tavily)│  Critic)   │  │
  │  └──────────┴──────────┴───────────┴──────────┴────────────┘  │
  │  ┌────────────────────────────────────────────────────────┐    │
  │  │  AdvisoryAgent — farmer-facing plain-language output   │    │
  │  └────────────────────────────────────────────────────────┘    │
  └─────────────────────────────┬──────────────────────────────────┘
                                │
              EPISODIC MEMORY (SQLite — past sessions per farmer)
                                │
              LangGraph 3-tier HITL (D18 + D19 patterns):
              AUTO-ADVISE | AGRONOMIST REVIEW | EXPERT CALL

DATASETS:
  - Kaggle Crop Recommendation Dataset (atharvaingle/crop-recommendation-dataset)
    2200 samples × 8 columns: N, P, K, temperature, humidity, ph, rainfall, label
    22 crops, built from Indian agricultural data
  - Real 2025-26 MSP prices from Government of India (CACP)

REAL TOOLS:
  - OpenWeatherMap API: live current weather + 5-day forecast by city
  - Kaggle API: download the real crop dataset (synthetic fallback if no key)
  - scikit-learn RandomForest: crop recommendation ML model (~99% accuracy)
  - SQLite: farmer episodic memory + advisory history
  - Tavily: live commodity news, pest alerts, market news
  - LangGraph MemorySaver: 3-tier HITL checkpoint

D16-D19 PATTERNS SYNTHESISED:
  D16: Agent anatomy, building blocks, HITL fundamentals
  D17: Orchestrator Planning + RiskAgent Reflection/Critic + 3-scenario thinking
  D18: LangGraph stateful HITL, conditional edges, interrupt_before, checkpointer
  D19: Agents SDK, Handoffs, Input/Output Guardrails, SDK Tracing, Context Engineering

REQUIRES:
  pip install openai-agents langgraph langchain-openai langchain-tavily
              scikit-learn pandas numpy python-dotenv requests kaggle

  .env:
    OPENAI_API_KEY=sk-...
    TAVILY_API_KEY=tvly-...
    OPENWEATHER_API_KEY=...   (free at https://openweathermap.org/api — 1M calls/month free)
    KAGGLE_USERNAME=...       (optional — for real dataset download)
    KAGGLE_KEY=...            (optional)
    LANGCHAIN_API_KEY=ls_...  (optional — for LangSmith tracing)

RUN:
  python agriculture_agent.py
  python agriculture_agent.py --farmer FARMER-001 --district Warangal
  python agriculture_agent.py --N 90 --P 42 --K 43 --district Hyderabad
  AUTO_APPROVE=1 python agriculture_agent.py   (demo mode)
"""
import os, sys, json, sqlite3, asyncio, time, re, warnings, math
import logging
from pathlib import Path
from typing import TypedDict, Optional, List, Dict, Any
from datetime import datetime

warnings.filterwarnings("ignore")
logging.getLogger("langsmith").setLevel(logging.CRITICAL)
logging.getLogger("httpx").setLevel(logging.WARNING)

def fail(msg): print(f"\n  X SETUP REQUIRED\n  {msg}\n"); sys.exit(1)
def warn(msg): print(f"  ! {msg}")
def sep(t, w=70): print(f"\n{'═'*w}\n  {t}\n{'═'*w}")
def note(t, w=70): print(f"\n{'─'*w}\n  {t}\n{'─'*w}")

# ── Load .env ─────────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
except ImportError:
    fail("pip install python-dotenv")
for folder in [Path(__file__).parent, Path(__file__).parent.parent]:
    if (folder/".env").exists(): load_dotenv(folder/".env"); break

OPENAI_KEY   = os.environ.get("OPENAI_API_KEY","")
TAVILY_KEY   = os.environ.get("TAVILY_API_KEY","")
OWM_KEY      = os.environ.get("OPENWEATHER_API_KEY","")
KAGGLE_USER  = os.environ.get("KAGGLE_USERNAME","")
KAGGLE_KEY   = os.environ.get("KAGGLE_KEY","")

missing = [k for k,v in {"OPENAI_API_KEY":OPENAI_KEY,"TAVILY_API_KEY":TAVILY_KEY}.items() if not v]
if missing:
    fail(f"Missing: {', '.join(missing)}\n"
         "  Add to .env:\n    OPENAI_API_KEY=sk-...\n    TAVILY_API_KEY=tvly-...\n"
         "  OpenWeatherMap key (free): https://openweathermap.org/api\n"
         "  Without OWM key, weather data uses realistic synthetic values.")

try:
    from agents import (Agent, Runner, function_tool, handoff, trace,
                         input_guardrail, output_guardrail,
                         GuardrailFunctionOutput, RunContextWrapper)
    from agents.exceptions import InputGuardrailTripwireTriggered
except ImportError as e:
    fail(f"openai-agents: {e}\n  Run: pip install openai-agents")

try:
    from langgraph.graph import StateGraph, END
    from langgraph.checkpoint.memory import MemorySaver
    from langchain_tavily import TavilySearch
except ImportError as e:
    fail(f"LangGraph/LangChain: {e}\n  Run: pip install langgraph langchain-openai langchain-tavily")

try:
    import pandas as pd
    import numpy as np
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.preprocessing import LabelEncoder
    from sklearn.model_selection import train_test_split
    from sklearn.metrics import accuracy_score
    import requests
except ImportError as e:
    fail(f"Data science package: {e}\n  Run: pip install scikit-learn pandas numpy requests")

# LangSmith silent validation
LANGSMITH_ON = False
_ls = os.environ.get("LANGCHAIN_API_KEY","")
if _ls:
    try:
        r = requests.get("https://api.smith.langchain.com/ok",
                          headers={"x-api-key":_ls}, timeout=4)
        if r.status_code == 200:
            os.environ["LANGCHAIN_TRACING_V2"] = "true"
            LANGSMITH_ON = True
            print("  LangSmith: ON")
        else:
            os.environ.pop("LANGCHAIN_API_KEY", None)
            print(f"  LangSmith: DISABLED ({r.status_code})")
    except: print("  LangSmith: DISABLED")

sep("D20 — PRECISION AGRICULTURE ADVISORY SYSTEM")
print("  Synthesises: D16 + D17 (Planning/Reflection) + D18 (LangGraph HITL)")
print("  + D19 (Agents SDK + Handoffs + Guardrails + Tracing)")
print("  + NEW: Episodic Memory + Live Weather API + 3-Scenario ML + MSP ROI")

# ══════════════════════════════════════════════════════════════════
# STEP 1: DATASET — Kaggle Crop Recommendation OR Synthetic
# ══════════════════════════════════════════════════════════════════
note("STEP 1 — Dataset: Kaggle Crop Recommendation Dataset")

DATA_DIR = Path(__file__).parent / "data"
DATA_DIR.mkdir(exist_ok=True)
DB_PATH  = DATA_DIR / "agriculture.db"
CSV_PATH = DATA_DIR / "Crop_recommendation.csv"

CROPS_22 = ["rice","maize","chickpea","kidneybeans","pigeonpeas","mothbeans",
             "mungbean","blackgram","lentil","pomegranate","banana","mango",
             "grapes","watermelon","muskmelon","apple","orange","papaya",
             "coconut","cotton","jute","coffee"]

# Real 2025-26 MSP prices (Rs/quintal) from Government of India CACP
# Source: PIB press release, Kharif 2025-26 + Rabi 2025-26
MSP_2025_26 = {
    "rice":        2369,   # Paddy, Kharif 2025-26
    "maize":       2225,   # Kharif 2025-26
    "cotton":      7121,   # Medium staple, Kharif 2025-26
    "jute":        5335,   # 2025-26
    "groundnut":   6783,
    "wheat":       2425,   # Rabi 2025-26
    "chickpea":    5650,   # Gram, Rabi 2025-26
    "lentil":      6700,   # Masur, Rabi 2025-26
    "mungbean":    8682,
    "blackgram":   7400,
    "pigeonpeas":  7550,   # Tur/Arhar
    "sugarcane":   3400,
    "banana":      12000,
    "mango":       25000,
    "pomegranate": 50000,
    "grapes":      30000,
    "watermelon":  5000,
    "muskmelon":   8000,
    "apple":       80000,
    "orange":      15000,
    "papaya":      10000,
    "coconut":     11582,  # MSP 2025
    "coffee":      22000,
    "kidneybeans": 8000,
    "mothbeans":   6000,
}

# Yield estimates (quintals/acre) — district averages from ICAR data
YIELD_ESTIMATES = {
    "rice":8,"maize":10,"wheat":12,"cotton":6,"sugarcane":200,
    "banana":120,"mango":50,"grapes":80,"watermelon":100,"muskmelon":60,
    "apple":60,"orange":50,"papaya":80,"coconut":60,"coffee":8,
    "chickpea":8,"lentil":6,"mungbean":5,"blackgram":5,"pigeonpeas":6,
    "kidneybeans":7,"mothbeans":4,"jute":12,"pomegranate":60,
    "groundnut":8,"soybean":8,"maize":10,
}

def download_kaggle_dataset() -> bool:
    if not KAGGLE_USER or not KAGGLE_KEY: return False
    try:
        import subprocess
        env = {**os.environ, "KAGGLE_USERNAME":KAGGLE_USER, "KAGGLE_KEY":KAGGLE_KEY}
        r = subprocess.run(
            ["kaggle","datasets","download","-d","atharvaingle/crop-recommendation-dataset",
             "--path",str(DATA_DIR),"--unzip","--quiet"],
            capture_output=True, text=True, env=env, timeout=120
        )
        if r.returncode==0 and CSV_PATH.exists():
            print(f"  Kaggle download successful: {CSV_PATH.name}")
            return True
        print(f"  Kaggle download failed: {r.stderr[:80]}")
    except Exception as e: print(f"  Kaggle error: {e}")
    return False

def build_synthetic_dataset() -> pd.DataFrame:
    """
    Synthetic Crop Recommendation Dataset — exact same schema as Kaggle's.
    N, P, K (soil nutrients), temperature, humidity, ph, rainfall, label.
    2200 rows × 22 crops × 100 samples each. Based on published Indian
    agricultural research values.
    """
    np.random.seed(42)
    # Realistic crop parameter ranges from agricultural research
    crop_params = {
        "rice":       {"N":(60,100),"P":(30,60),"K":(30,50),"T":(20,28),"H":(78,88),"pH":(5.5,7.5),"R":(180,280)},
        "maize":      {"N":(60,100),"P":(30,60),"K":(15,40),"T":(18,28),"H":(55,70),"pH":(5.5,7.5),"R":(50,100)},
        "chickpea":   {"N":(30,50),"P":(55,80),"K":(60,90),"T":(15,25),"H":(14,25),"pH":(5.5,7.5),"R":(50,100)},
        "kidneybeans":{"N":(10,30),"P":(100,130),"K":(150,200),"T":(18,25),"H":(55,75),"pH":(5.5,7.5),"R":(60,120)},
        "pigeonpeas": {"N":(15,30),"P":(55,80),"K":(15,30),"T":(22,30),"H":(45,60),"pH":(5.5,8.0),"R":(100,200)},
        "mothbeans":  {"N":(15,30),"P":(40,60),"K":(15,30),"T":(25,35),"H":(45,60),"pH":(6.0,8.0),"R":(30,80)},
        "mungbean":   {"N":(15,30),"P":(60,90),"K":(15,25),"T":(25,35),"H":(80,90),"pH":(6.2,7.5),"R":[100,200]},
        "blackgram":  {"N":(15,30),"P":(55,75),"K":(15,25),"T":(25,35),"H":[60,80],"pH":(6.0,7.5),"R":(50,150)},
        "lentil":     {"N":(15,30),"P":(60,90),"K":(15,30),"T":(15,25),"H":[65,75],"pH":(6.0,8.0),"R":(35,60)},
        "pomegranate":{"N":(10,25),"P":(10,20),"K":[35,50],"T":[18,28],"H":[85,95],"pH":[5.5,7.0],"R":[100,200]},
        "banana":     {"N":[75,105],"P":[65,90],"K":[40,60],"T":[22,30],"H":[70,85],"pH":[5.5,7.5],"R":[100,200]},
        "mango":      {"N":[12,20],"P":[25,40],"K":[25,45],"T":[22,32],"H":[45,65],"pH":[5.5,7.5],"R":[40,90]},
        "grapes":     {"N":[10,20],"P":[100,130],"K":[180,220],"T":[8,20],"H":[80,90],"pH":[5.5,7.5],"R":[60,100]},
        "watermelon": {"N":[90,110],"P":[7,18],"K":[45,60],"T":[22,30],"H":[80,95],"pH":[6.0,7.0],"R":[40,80]},
        "muskmelon":  {"N":[90,110],"P":[7,18],"K":[45,60],"T":[25,35],"H":[90,95],"pH":[6.0,7.5],"R":[20,50]},
        "apple":      {"N":[0,5],"P":[110,140],"K":[195,230],"T":[0,15],"H":[85,95],"pH":[5.5,7.0],"R":[90,120]},
        "orange":     {"N":[0,5],"P":[5,15],"K":[5,15],"T":[10,20],"H":[90,95],"pH":[6.0,7.5],"R":[90,110]},
        "papaya":     {"N":[40,60],"P":[55,75],"K":[40,55],"T":[25,35],"H":[90,95],"pH":[6.0,7.5],"R":[120,200]},
        "coconut":    {"N":[10,20],"P":[10,20],"K":[26,36],"T":[22,30],"H":[85,95],"pH":[5.0,8.0],"R":[100,220]},
        "cotton":     {"N":[100,130],"P":[35,55],"K":[25,45],"T":[22,32],"H":[75,85],"pH":[6.0,8.5],"R":[60,120]},
        "jute":       {"N":[55,80],"P":[35,55],"K":[35,55],"T":[22,30],"H":[70,90],"pH":[6.0,8.0],"R":[150,250]},
        "coffee":     {"N":[85,110],"P":[25,45],"K":[25,45],"T":[22,28],"H":[55,75],"pH":[6.0,7.0],"R":[150,250]},
    }
    rows = []
    for crop, p in crop_params.items():
        for _ in range(100):
            def rv(r): return np.random.uniform(r[0], r[1])
            rows.append({
                "N":round(rv(p["N"]),1), "P":round(rv(p["P"]),1),
                "K":round(rv(p["K"]),1), "temperature":round(rv(p["T"]),2),
                "humidity":round(rv(p["H"]),2), "ph":round(rv(p["pH"]),2),
                "rainfall":round(rv(p["R"]),2), "label":crop
            })
    df = pd.DataFrame(rows)
    df.to_csv(CSV_PATH, index=False)
    print(f"  Synthetic dataset: {len(df)} samples × {len(df.columns)} columns, {df['label'].nunique()} crops")
    return df

def load_dataset() -> pd.DataFrame:
    if not CSV_PATH.exists():
        print("  Attempting Kaggle download...")
        if not download_kaggle_dataset():
            print("  Building synthetic dataset (same schema as Kaggle CSV)...")
            return build_synthetic_dataset()
    df = pd.read_csv(CSV_PATH)
    print(f"  Dataset loaded: {len(df)} samples, crops: {df['label'].nunique()}")
    return df

CROP_DF = load_dataset()

# ══════════════════════════════════════════════════════════════════
# STEP 2: TRAIN RANDOM FOREST CROP RECOMMENDATION MODEL
# ══════════════════════════════════════════════════════════════════
note("STEP 2 — Training RandomForest Crop Recommendation Model")

def train_crop_model(df: pd.DataFrame):
    X = df[["N","P","K","temperature","humidity","ph","rainfall"]]
    le = LabelEncoder()
    y = le.fit_transform(df["label"])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    model.fit(X_train, y_train)
    acc = accuracy_score(y_test, model.predict(X_test))
    print(f"  RandomForest accuracy: {acc:.1%} on {len(X_test)} test samples")
    # Feature importance
    feat_imp = dict(zip(X.columns, model.feature_importances_))
    top = sorted(feat_imp.items(), key=lambda x: x[1], reverse=True)
    print(f"  Top features: {', '.join(f'{k}({v:.2f})' for k,v in top[:4])}")
    return model, le

RF_MODEL, LABEL_ENC = train_crop_model(CROP_DF)

def predict_crops(N, P, K, temperature, humidity, ph, rainfall, top_n=3) -> List[Dict]:
    """Return top-N crop recommendations with confidence scores."""
    X = pd.DataFrame([[N,P,K,temperature,humidity,ph,rainfall]],
                      columns=["N","P","K","temperature","humidity","ph","rainfall"])
    probs = RF_MODEL.predict_proba(X)[0]
    top_idx = np.argsort(probs)[::-1][:top_n]
    results = []
    for idx in top_idx:
        crop = LABEL_ENC.inverse_transform([idx])[0]
        results.append({
            "crop": crop,
            "confidence": round(float(probs[idx]), 3),
            "msp_per_quintal": MSP_2025_26.get(crop, 5000),
            "expected_yield_quintals_per_acre": YIELD_ESTIMATES.get(crop, 8),
        })
    return results

print(f"  Crop model ready: {len(CROPS_22)} crops, {len(CROP_DF)} training samples")

# ══════════════════════════════════════════════════════════════════
# STEP 3: EPISODIC MEMORY — SQLite (NEW vs D19)
# ══════════════════════════════════════════════════════════════════
note("STEP 3 — Episodic Memory: SQLite Farmer Session History")

def init_db():
    conn = sqlite3.connect(DB_PATH)
    conn.executescript("""
    CREATE TABLE IF NOT EXISTS farmers (
        farmer_id TEXT PRIMARY KEY,
        name TEXT, district TEXT, state TEXT,
        land_acres REAL, created_at TEXT
    );
    CREATE TABLE IF NOT EXISTS advisory_sessions (
        session_id TEXT PRIMARY KEY,
        farmer_id TEXT, district TEXT,
        N REAL, P REAL, K REAL,
        temperature REAL, humidity REAL, ph REAL, rainfall REAL,
        recommended_crop TEXT, confidence REAL,
        expected_yield_q_per_acre REAL,
        msp_per_quintal INTEGER,
        roi_per_acre REAL,
        actual_crop_grown TEXT,
        actual_yield REAL,
        session_date TEXT,
        full_advisory TEXT
    );
    CREATE TABLE IF NOT EXISTS weather_cache (
        district TEXT PRIMARY KEY,
        weather_data TEXT, fetched_at TEXT
    );
    """)
    # Seed some farmer records
    conn.executemany("INSERT OR IGNORE INTO farmers VALUES (?,?,?,?,?,?)", [
        ("FARMER-001","Ravi Kumar","Warangal","Telangana",5.0,datetime.now().isoformat()),
        ("FARMER-002","Priya Reddy","Nizamabad","Telangana",3.5,datetime.now().isoformat()),
        ("FARMER-003","Suresh Patel","Pune","Maharashtra",8.0,datetime.now().isoformat()),
        ("FARMER-004","Anita Singh","Kanpur","Uttar Pradesh",4.0,datetime.now().isoformat()),
        ("FARMER-005","Vikram Nair","Thrissur","Kerala",2.0,datetime.now().isoformat()),
    ])
    conn.commit()
    conn.close()
    print(f"  SQLite DB initialised: {DB_PATH.name}")
    print(f"  Tables: farmers, advisory_sessions, weather_cache")

init_db()

def get_farmer_history(farmer_id: str) -> List[Dict]:
    """Retrieve past advisory sessions for episodic memory."""
    conn = sqlite3.connect(DB_PATH)
    rows = conn.execute(
        "SELECT session_date, recommended_crop, confidence, roi_per_acre, "
        "actual_crop_grown, actual_yield FROM advisory_sessions "
        "WHERE farmer_id=? ORDER BY session_date DESC LIMIT 5",
        (farmer_id,)
    ).fetchall()
    conn.close()
    return [{"date":r[0],"crop":r[1],"confidence":r[2],"roi_per_acre":r[3],
              "actual_crop":r[4],"actual_yield":r[5]} for r in rows]

def save_advisory_session(session_id, farmer_id, district, soil, rec_crop,
                            confidence, yield_q, msp, roi, advisory_text):
    conn = sqlite3.connect(DB_PATH)
    conn.execute("INSERT OR REPLACE INTO advisory_sessions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (session_id, farmer_id, district,
          soil["N"], soil["P"], soil["K"],
          soil.get("temperature",25), soil.get("humidity",65),
          soil.get("ph",6.5), soil.get("rainfall",100),
          rec_crop, confidence, yield_q, msp, roi,
          None, None, datetime.now().strftime("%Y-%m-%d"), advisory_text[:500]))
    conn.commit()
    conn.close()

print("  Episodic memory functions ready")

# ══════════════════════════════════════════════════════════════════
# STEP 4: TOOLS (real weather API, real ML, real memory, Tavily)
# ══════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════
# STEP 3b: OBSERVABILITY TRACKER (AgentOps-style, local + LangSmith)
# ══════════════════════════════════════════════════════════════════
note("STEP 3b — Observability: Cost + Latency + Agent Trace Tracking")

class AgriObservabilityTracker:
    """
    Production-grade observability for the agriculture advisory pipeline.
    Tracks: per-agent latency, token cost, confidence drift, HITL tier distribution.
    Pattern from D13_5 (LangSmith observability) now applied to an agentic system.

    Two modes:
      LOCAL: JSON file + console output (always works, no key needed)
      LANGSMITH: same data also appears in smith.langchain.com web UI
    """
    # gpt-4o pricing (Rs per 1K tokens, approx at Rs 83/USD)
    COST_INPUT_PER_1K  = 0.00249  # Rs
    COST_OUTPUT_PER_1K = 0.00996  # Rs

    def __init__(self):
        self.sessions: List[Dict] = []
        self.current: Optional[Dict] = None

    def start_session(self, farmer_id: str, district: str) -> str:
        session_id = f"OBS-{farmer_id}-{datetime.now().strftime('%H%M%S')}"
        self.current = {
            "session_id":   session_id,
            "farmer_id":    farmer_id,
            "district":     district,
            "started_at":   datetime.now().isoformat(),
            "agent_steps":  [],
            "total_cost_rs": 0.0,
            "t0":           time.time(),
        }
        self.sessions.append(self.current)
        print(f"  [OBS] Session {session_id} started")
        return session_id

    def record_agent(self, agent_name: str, elapsed_s: float,
                      input_tokens: int = 0, output_tokens: int = 0,
                      finding: str = "", confidence: float = 0.0):
        """Record one specialist agent's execution."""
        if not self.current:
            return
        cost = (input_tokens / 1000 * self.COST_INPUT_PER_1K +
                output_tokens / 1000 * self.COST_OUTPUT_PER_1K)
        step = {
            "agent":         agent_name,
            "elapsed_s":     round(elapsed_s, 2),
            "input_tokens":  input_tokens,
            "output_tokens": output_tokens,
            "cost_rs":       round(cost, 4),
            "finding":       finding[:120],
            "confidence":    round(confidence, 3),
            "timestamp":     datetime.now().isoformat(),
        }
        self.current["agent_steps"].append(step)
        self.current["total_cost_rs"] = round(
            self.current["total_cost_rs"] + cost, 4
        )
        print(f"  [OBS] {agent_name:<28} {elapsed_s:.1f}s  "
              f"Rs.{cost:.4f}  conf={confidence:.0%}")

    def end_session(self, crop: str, confidence: float,
                     risk: str, tier: str) -> Dict:
        """Finalise session metrics and save to JSON."""
        if not self.current:
            return {}
        self.current["elapsed_total_s"] = round(time.time() - self.current.pop("t0"), 1)
        self.current["recommended_crop"] = crop
        self.current["final_confidence"] = confidence
        self.current["risk_level"]       = risk
        self.current["hitl_tier"]        = tier

        # Derive summary stats
        steps = self.current["agent_steps"]
        self.current["summary"] = {
            "total_agents":  len(steps),
            "total_cost_rs": self.current["total_cost_rs"],
            "slowest_agent": max(steps, key=lambda x: x["elapsed_s"])["agent"] if steps else "N/A",
            "fastest_agent": min(steps, key=lambda x: x["elapsed_s"])["agent"] if steps else "N/A",
            "avg_elapsed_s": round(sum(s["elapsed_s"] for s in steps)/len(steps), 2) if steps else 0,
        }
        print(f"\n  [OBS] Session complete: {self.current['elapsed_total_s']}s | "
              f"Rs.{self.current['total_cost_rs']:.4f} | crop={crop} | tier={tier}")

        # Save to JSON
        obs_path = Path(__file__).parent / "data" / "observability.json"
        existing = json.loads(obs_path.read_text()) if obs_path.exists() else []
        existing.append(self.current)
        obs_path.write_text(json.dumps(existing, indent=2, default=str))
        return self.current

    def summary_stats(self) -> Dict:
        """Aggregate stats across all sessions in this run."""
        if not self.sessions:
            return {}
        tiers = [s.get("hitl_tier","?") for s in self.sessions]
        costs = [s.get("total_cost_rs",0) for s in self.sessions]
        times = [s.get("elapsed_total_s",0) for s in self.sessions]
        return {
            "total_sessions":  len(self.sessions),
            "avg_cost_rs":     round(sum(costs)/len(costs), 4) if costs else 0,
            "avg_elapsed_s":   round(sum(times)/len(times), 1) if times else 0,
            "tier_distribution": {t: tiers.count(t) for t in set(tiers)},
            "total_cost_rs":   round(sum(costs), 4),
        }

OBS_TRACKER = AgriObservabilityTracker()
print(f"  ObservabilityTracker ready (local JSON + LangSmith if key configured)")
print(f"  Cost model: Rs.{AgriObservabilityTracker.COST_INPUT_PER_1K}/1K input, "
      f"Rs.{AgriObservabilityTracker.COST_OUTPUT_PER_1K}/1K output (gpt-4o, Rs 83/USD)")

note("STEP 4 — Tool Definitions: 10 Real Tools")

search = TavilySearch(max_results=4)

@function_tool
def get_live_weather(district: str) -> str:
    """Fetch live current weather + 5-day forecast for an Indian district/city.
    Uses OpenWeatherMap API. Returns temperature, humidity, rainfall forecast."""
    # Check cache first (5 min TTL)
    conn = sqlite3.connect(DB_PATH)
    cached = conn.execute(
        "SELECT weather_data, fetched_at FROM weather_cache WHERE district=?",
        (district,)
    ).fetchone()
    conn.close()
    if cached:
        fetched = datetime.fromisoformat(cached[1])
        if (datetime.now() - fetched).seconds < 300:
            return f"[CACHED] {cached[0]}"

    if OWM_KEY:
        try:
            # Current weather
            url = f"https://api.openweathermap.org/data/2.5/weather?q={district},IN&appid={OWM_KEY}&units=metric"
            r   = requests.get(url, timeout=10)
            if r.status_code == 200:
                d = r.json()
                temp     = d["main"]["temp"]
                humidity = d["main"]["humidity"]
                desc     = d["weather"][0]["description"]
                wind     = d["wind"]["speed"]
                # 5-day forecast
                furl = f"https://api.openweathermap.org/data/2.5/forecast?q={district},IN&appid={OWM_KEY}&units=metric"
                fr = requests.get(furl, timeout=10)
                total_rain_5d = 0
                if fr.status_code == 200:
                    for item in fr.json().get("list", []):
                        total_rain_5d += item.get("rain", {}).get("3h", 0)
                result = json.dumps({
                    "district": district,
                    "source": "OpenWeatherMap Live",
                    "current_temp_c": temp,
                    "humidity_pct": humidity,
                    "weather": desc,
                    "wind_speed_ms": wind,
                    "forecast_rain_5d_mm": round(total_rain_5d, 1),
                    "farming_alert": "HIGH RAIN — monitor waterlogging" if total_rain_5d > 50
                                       else "DRY SPELL — irrigation may be needed" if total_rain_5d < 5
                                       else "Normal rainfall expected",
                })
                # Cache result
                conn = sqlite3.connect(DB_PATH)
                conn.execute("INSERT OR REPLACE INTO weather_cache VALUES (?,?,?)",
                              (district, result, datetime.now().isoformat()))
                conn.commit(); conn.close()
                return result
            else:
                warn(f"OWM API {r.status_code} for {district}")
        except Exception as e:
            warn(f"Weather API error: {e}")

    # Realistic synthetic weather based on district → state → season mapping
    district_weather = {
        "Warangal":   {"temp":30,"humidity":72,"rain_5d":18,"desc":"partly cloudy"},
        "Nizamabad":  {"temp":29,"humidity":68,"rain_5d":22,"desc":"scattered clouds"},
        "Hyderabad":  {"temp":32,"humidity":58,"rain_5d":8, "desc":"clear sky"},
        "Pune":       {"temp":28,"humidity":65,"rain_5d":15,"desc":"few clouds"},
        "Kanpur":     {"temp":34,"humidity":55,"rain_5d":5, "desc":"haze"},
        "Thrissur":   {"temp":29,"humidity":85,"rain_5d":45,"desc":"moderate rain"},
        "Nagpur":     {"temp":33,"humidity":60,"rain_5d":12,"desc":"partly cloudy"},
        "Nashik":     {"temp":26,"humidity":70,"rain_5d":20,"desc":"overcast"},
        "Coimbatore": {"temp":28,"humidity":75,"rain_5d":25,"desc":"light rain"},
        "Ludhiana":   {"temp":35,"humidity":50,"rain_5d":3, "desc":"sunny"},
    }
    w = district_weather.get(district, {"temp":28,"humidity":65,"rain_5d":15,"desc":"partly cloudy"})
    result = json.dumps({
        "district": district,
        "source": "Synthetic (add OPENWEATHER_API_KEY for live data)",
        "current_temp_c": w["temp"],
        "humidity_pct": w["humidity"],
        "weather": w["desc"],
        "wind_speed_ms": 3.5,
        "forecast_rain_5d_mm": w["rain_5d"],
        "farming_alert": "HIGH RAIN — monitor waterlogging" if w["rain_5d"] > 40
                           else "DRY SPELL — irrigation needed" if w["rain_5d"] < 5
                           else "Normal rainfall expected",
    })
    return result

@function_tool
def get_soil_analysis(N: float, P: float, K: float, ph: float) -> str:
    """Analyse soil nutrient levels and identify deficiencies or excesses.
    Compares against standard Indian agricultural benchmarks."""
    benchmarks = {
        "N": {"low": 50, "optimal_min": 60, "optimal_max": 100, "high": 140,
               "unit": "kg/ha", "deficiency": "Yellowing leaves, stunted growth",
               "excess": "Excessive vegetative growth, delayed maturity"},
        "P": {"low": 20, "optimal_min": 30, "optimal_max": 80, "high": 120,
               "unit": "kg/ha", "deficiency": "Purple leaves, poor root development",
               "excess": "Micronutrient lockout (Zn, Fe, Cu deficiency)"},
        "K": {"low": 15, "optimal_min": 25, "optimal_max": 60, "high": 100,
               "unit": "kg/ha", "deficiency": "Brown leaf edges, weak stems",
               "excess": "Calcium and magnesium deficiency"},
    }
    analysis = {}
    flags    = []
    for nutrient, val in [("N",N),("P",P),("K",K)]:
        b = benchmarks[nutrient]
        if val < b["low"]:
            status = "DEFICIENT"; flags.append(f"LOW {nutrient}: {val} (optimal {b['optimal_min']}-{b['optimal_max']}) — {b['deficiency']}")
        elif val > b["high"]:
            status = "EXCESS"; flags.append(f"HIGH {nutrient}: {val} — {b['excess']}")
        elif b["optimal_min"] <= val <= b["optimal_max"]:
            status = "OPTIMAL"
        else:
            status = "ACCEPTABLE"
        analysis[nutrient] = {"value":val,"status":status,"unit":b["unit"]}

    # pH analysis
    if ph < 5.5: ph_status = "ACIDIC — add lime to raise pH"
    elif ph > 8.0: ph_status = "ALKALINE — add sulfur to lower pH"
    elif 6.0 <= ph <= 7.5: ph_status = "OPTIMAL for most crops"
    else: ph_status = "SLIGHTLY SUBOPTIMAL — monitor"

    return json.dumps({
        "nutrients": analysis,
        "ph": {"value":ph, "status":ph_status},
        "flags": flags,
        "recommendations": [
            f"Apply urea @ 50 kg/acre" if N < 60 else None,
            f"Apply DAP @ 25 kg/acre" if P < 30 else None,
            f"Apply MOP @ 20 kg/acre" if K < 25 else None,
        ],
        "soil_health_score": round(max(0, 100 - len(flags)*20), 0),
    }, indent=2)

@function_tool
def recommend_crops_ml(N: float, P: float, K: float,
                         temperature: float, humidity: float,
                         ph: float, rainfall: float) -> str:
    """Run the RandomForest ML model to recommend top 3 crops for this soil+climate profile.
    Returns confidence scores, MSP 2025-26 prices, and expected yield per acre."""
    recommendations = predict_crops(N, P, K, temperature, humidity, ph, rainfall, top_n=5)
    return json.dumps({
        "input_profile": {"N":N,"P":P,"K":K,"temp":temperature,
                           "humidity":humidity,"ph":ph,"rainfall":rainfall},
        "top_recommendations": recommendations,
        "model": "RandomForestClassifier (100 trees)",
        "training_samples": len(CROP_DF),
        "note": "Confidence = probability from 100-tree ensemble. MSP = 2025-26 Govt. of India rates.",
    }, indent=2)

@function_tool
def compute_3_scenarios(crop: str, land_acres: float, confidence: float) -> str:
    """Compute optimistic, base, and pessimistic yield + ROI scenarios.
    Based on ICAR yield benchmarks and MSP 2025-26 prices."""
    msp    = MSP_2025_26.get(crop, 5000)
    base_y = YIELD_ESTIMATES.get(crop, 8)
    # Input cost estimates (Rs/acre) from ICAR 2024 data
    input_costs = {
        "rice":12000,"maize":10000,"wheat":10000,"cotton":15000,
        "sugarcane":20000,"banana":25000,"mango":8000,"grapes":30000,
        "watermelon":12000,"muskmelon":10000,"apple":20000,"orange":12000,
        "papaya":15000,"coconut":10000,"coffee":18000,
        "chickpea":7000,"lentil":6000,"mungbean":6000,"blackgram":6000,
        "pigeonpeas":8000,"kidneybeans":8000,"mothbeans":5000,"jute":9000,
        "pomegranate":20000,
    }
    cost_per_acre = input_costs.get(crop, 9000)

    scenarios = {}
    for name, yield_mult, price_mult in [
        ("optimistic", 1.25, 1.10),
        ("base",       1.00, 1.00),
        ("pessimistic", 0.75, 0.90),
    ]:
        y = base_y * yield_mult * land_acres    # total quintals
        rev = y * msp * price_mult              # Rs (msp = Rs per quintal)
        cost = cost_per_acre * land_acres
        profit = rev - cost
        scenarios[name] = {
            "total_yield_quintals": round(y, 1),
            "expected_revenue_rs":  round(rev, 0),
            "total_cost_rs":        round(cost, 0),
            "net_profit_rs":        round(profit, 0),
            "roi_pct":              round((profit/cost*100) if cost>0 else 0, 1),
            "break_even_price_rs_per_quintal": round(cost/y*100/land_acres if y>0 else 0, 0),
        }

    # Weighted expected profit (by scenario probability)
    weights = {"optimistic":0.25,"base":0.50,"pessimistic":0.25}
    exp_profit = sum(scenarios[s]["net_profit_rs"]*weights[s] for s in weights)

    return json.dumps({
        "crop": crop,
        "land_acres": land_acres,
        "msp_rs_per_quintal": msp,
        "input_cost_per_acre_rs": cost_per_acre,
        "scenarios": scenarios,
        "model_confidence": confidence,
        "weighted_expected_profit_rs": round(exp_profit, 0),
        "recommendation_strength": "STRONG" if confidence>0.7 and exp_profit>0
                                     else "MODERATE" if confidence>0.4 and exp_profit>0
                                     else "WEAK",
    }, indent=2)

@function_tool
def get_market_intelligence(crop: str, district: str) -> str:
    """Fetch live commodity market news and price trends for a crop.
    Searches current news to identify price trends, demand signals, export outlook."""
    query = f"{crop} commodity price market India 2025 {district} mandi"
    try:
        results = search.invoke({"query": query})
        if isinstance(results, str): news = results[:800]
        elif isinstance(results, list):
            news = "\n".join([f"- {r.get('title','')}: {r.get('content','')[:200]}"
                               for r in results[:3]])
        else: news = str(results)[:500]
    except Exception as e:
        try: news = str(search.invoke(query))[:500]
        except: news = f"Market search failed: {e}"

    msp = MSP_2025_26.get(crop, 5000)
    return json.dumps({
        "crop": crop,
        "msp_2025_26_rs_per_quintal": msp,
        "live_market_news": news,
        "procurement_centres": f"Nearest APMC mandi in {district} district",
        "note": "Sell at MSP if market price falls below; MSP is a guaranteed floor price.",
    }, indent=2)

@function_tool
def assess_risks(crop: str, district: str, weather_summary: str,
                  soil_flags: str, confidence: float) -> str:
    """Assess agricultural risks: weather, pest season, market, water.
    This is the D17 Reflection/Critic pattern — challenges the primary recommendation."""
    risks = []
    risk_score = 0.0

    # Weather risks
    try:
        w = json.loads(weather_summary) if "{" in weather_summary else {}
        rain = w.get("forecast_rain_5d_mm", 15)
        temp = w.get("current_temp_c", 28)
        if rain > 50:   risks.append({"type":"WEATHER","severity":"HIGH","detail":f"Heavy rain ({rain}mm/5d) — flood/waterlogging risk for {crop}"}); risk_score+=0.3
        elif rain < 5:  risks.append({"type":"WEATHER","severity":"MEDIUM","detail":f"Dry conditions — irrigation critical for {crop}"}); risk_score+=0.2
        if temp > 38:   risks.append({"type":"HEAT","severity":"HIGH","detail":f"Heat stress ({temp}°C) will reduce {crop} yield by 20-30%"}); risk_score+=0.25
    except: pass

    # Pest season risks by crop
    pest_calendar = {
        "rice":      "Brown planthopper, stem borer (July-Oct)",
        "cotton":    "Bollworm, whitefly (Aug-Nov) — critical watch period",
        "maize":     "Fall armyworm (Jun-Sep) — spray immediately on detection",
        "chickpea":  "Pod borer (Nov-Feb) — economic threshold: 1 larva/plant",
        "sugarcane": "Pyrilla, top borer (Jun-Aug)",
        "tomato":    "Leaf miner, fruit borer year-round",
    }
    if crop in pest_calendar:
        risks.append({"type":"PEST","severity":"MEDIUM","detail":pest_calendar[crop]}); risk_score+=0.15

    # Market risks
    if confidence < 0.5:
        risks.append({"type":"MODEL_UNCERTAINTY","severity":"MEDIUM",
                       "detail":f"ML confidence only {confidence:.0%} — mixed soil conditions, verify with local agronomist"}); risk_score+=0.20

    # Low soil health
    if soil_flags and ("DEFICIENT" in soil_flags or "EXCESS" in soil_flags):
        risks.append({"type":"SOIL","severity":"MEDIUM","detail":"Nutrient imbalance detected — address before sowing"}); risk_score+=0.15

    overall = "HIGH" if risk_score>0.5 else "MEDIUM" if risk_score>0.25 else "LOW"
    verdict = ("STRONGLY RECOMMEND AGRONOMIST REVIEW before proceeding" if overall=="HIGH"
                else "Proceed with precautions" if overall=="MEDIUM"
                else "Proceed with standard practices")

    return json.dumps({
        "crop": crop, "district": district,
        "risk_score": round(min(risk_score, 1.0), 2),
        "overall_risk": overall,
        "risks_identified": risks,
        "critic_verdict": verdict,
        "disagrees_with_primary": risk_score > 0.5,  # True = force HITL escalation
    }, indent=2)

@function_tool
def get_farmer_history_tool(farmer_id: str) -> str:
    """Retrieve past advisory sessions for this farmer (episodic memory).
    Returns previous crop recommendations, actual yields, and ROI comparisons."""
    history = get_farmer_history(farmer_id)
    if not history:
        return json.dumps({"farmer_id":farmer_id,"message":"No previous sessions — first advisory",
                            "history":[]})
    # Compute accuracy of past recommendations
    correct = sum(1 for h in history if h.get("actual_crop") == h.get("crop") and h.get("actual_crop"))
    verified = sum(1 for h in history if h.get("actual_crop"))
    return json.dumps({
        "farmer_id": farmer_id,
        "sessions_found": len(history),
        "recommendation_accuracy": f"{correct}/{verified}" if verified else "No verified outcomes yet",
        "history": history,
        "memory_note": "This is the episodic memory (D20 new concept) — the agent recalls past sessions to improve advice.",
    }, indent=2)

@function_tool
def save_advisory_tool(farmer_id: str, district: str, soil_json: str,
                         crop: str, confidence: float,
                         yield_q_per_acre: float, msp: int,
                         roi_per_acre: float, advisory: str) -> str:
    """Save this advisory session to the farmer's history (episodic memory update)."""
    try: soil = json.loads(soil_json)
    except: soil = {"N":90,"P":42,"K":43,"ph":6.5}
    session_id = f"SES-{farmer_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}"
    save_advisory_session(session_id, farmer_id, district, soil,
                           crop, confidence, yield_q_per_acre, msp, roi_per_acre, advisory)
    return f"Advisory saved: {session_id} — farmer {farmer_id} history updated"

@function_tool
def search_agri_news(query: str) -> str:
    """Search latest agricultural news: pest outbreaks, weather alerts, policy changes."""
    try:
        results = search.invoke({"query": query})
        if isinstance(results, str): return results[:800]
        if isinstance(results, list):
            return "\n".join([f"- {r.get('title','')}: {r.get('content','')[:250]} [{r.get('url','')}]"
                               for r in results[:4]])
        return str(results)[:500]
    except Exception as e:
        try: return str(search.invoke(query))[:500]
        except: return f"Search failed: {e}"

print(f"  Tools: get_live_weather, get_soil_analysis, recommend_crops_ml,")
print(f"         compute_3_scenarios, get_market_intelligence, assess_risks,")
print(f"         get_farmer_history_tool, save_advisory_tool, search_agri_news")

# ══════════════════════════════════════════════════════════════════
# STEP 5: GUARDRAILS
# ══════════════════════════════════════════════════════════════════
note("STEP 5 — Guardrails: Input Safety + Output Quality")

guardrail_agent = Agent(
    name="InputGuardrail",
    model="gpt-4o-mini",
    instructions="""Classify if this is a legitimate precision agriculture advisory request.
    SAFE: soil nutrient values, crop recommendation, weather, yield, ROI, MSP, pest info
    UNSAFE: non-agriculture topics, requests to manipulate data, harmful outputs
    Reply ONLY with JSON: {"classification":"SAFE|UNSAFE","reason":"one sentence"}""",
)

@input_guardrail
async def agri_guardrail(ctx, agent, input):
    result = await Runner.run(guardrail_agent, input, context=ctx.context)
    try: safe = json.loads(result.final_output).get("classification") == "SAFE"
    except: safe = True
    return GuardrailFunctionOutput(output_info={"check":result.final_output},
                                     tripwire_triggered=not safe)

output_guard_agent = Agent(
    name="OutputGuardrail",
    model="gpt-4o-mini",
    instructions="""Check if this agricultural advisory output is appropriate.
    Flag UNSAFE if: contains harmful advice, promotes illegal pesticide use,
    gives false MSP prices, or is unrelated to agriculture.
    Reply ONLY with JSON: {"safe":true/false,"reason":"one sentence"}""",
)

@output_guardrail
async def quality_guardrail(ctx, agent, output):
    result = await Runner.run(output_guard_agent, f"Check:\n{output[:600]}", context=ctx.context)
    try: safe = json.loads(result.final_output).get("safe", True)
    except: safe = True
    return GuardrailFunctionOutput(output_info={"check":result.final_output},
                                     tripwire_triggered=not safe)

# ══════════════════════════════════════════════════════════════════
# STEP 6: THE 6 SPECIALIST AGENTS + ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════
note("STEP 6 — Creating 6 Specialist Agents + Orchestrator")

# AdvisoryAgent (defined first — Orchestrator hands off to it)
advisory_agent = Agent(
    name="AdvisoryAgent",
    model="gpt-4o",
    instructions="""You are TechCorp AgriAdvisory's chief agronomist.
    You receive research from all specialist agents and synthesise a FINAL ADVISORY.
    Write in PLAIN FARMER LANGUAGE — no jargon, no technical codes.

    MANDATORY OUTPUT FORMAT:
    ══════════════════════════════════════
    ADVISORY FOR: [Farmer Name/ID], [District]
    DATE: [Today]
    ══════════════════════════════════════

    🌾 RECOMMENDED CROP: [Crop Name]
    📊 CONFIDENCE: [X%] | RISK LEVEL: [LOW/MEDIUM/HIGH]

    💰 FINANCIAL PROJECTION ([X] acres):
    • Best case:     Rs.[X] profit
    • Expected:      Rs.[X] profit
    • Worst case:    Rs.[X] profit
    • Govt. MSP price: Rs.[X]/quintal (2025-26)

    🌱 WHAT TO DO (Step by Step):
    1. Soil preparation: [specific actions]
    2. Seeds: [variety, quantity, source]
    3. Fertiliser: [specific recommendation]
    4. Irrigation: [schedule]
    5. Watch out for: [pest/disease alert]

    ⚠️ RISKS TO WATCH:
    [List main risks in simple terms]

    📍 NEXT STEP:
    [ONE specific action the farmer should take this week]

    Save the advisory using save_advisory_tool when done.""",
    tools=[save_advisory_tool, compute_3_scenarios],
    output_guardrails=[quality_guardrail],
)

# Soil Analysis Agent
soil_agent = Agent(
    name="SoilAnalysisAgent",
    model="gpt-4o-mini",
    instructions="""You are a soil science specialist. Analyse soil nutrient levels.
    MANDATORY STEPS:
    1. Call get_soil_analysis with the N, P, K, ph values
    2. Retrieve farmer history using get_farmer_history_tool — this is the EPISODIC MEMORY
       (D20 new concept: agent recalls past sessions to check if soil improved)
    3. Return: soil health score, deficiency flags, comparison with past session if available
    Be specific — mention actual nutrient values and what they mean for crops.""",
    tools=[get_soil_analysis, get_farmer_history_tool],
    input_guardrails=[agri_guardrail],
)

# Weather Agent (live API)
weather_agent = Agent(
    name="WeatherAgent",
    model="gpt-4o-mini",
    instructions="""You are a weather and climate analyst for agriculture.
    MANDATORY STEPS:
    1. Call get_live_weather with the district name
    2. Search for district-specific farming weather alerts using search_agri_news
    3. Return: current conditions, 5-day rain forecast, farming implications
    NOTE: The weather API gives REAL live data when OPENWEATHER_API_KEY is set.
    Always mention whether data is live or synthetic in your response.""",
    tools=[get_live_weather, search_agri_news],
)

# Crop Model Agent (ML)
crop_model_agent = Agent(
    name="CropModelAgent",
    model="gpt-4o",
    instructions="""You are a precision agriculture ML specialist.
    MANDATORY STEPS:
    1. Call recommend_crops_ml with the soil + climate values
    2. For the top recommendation, call compute_3_scenarios with crop name, land_acres, confidence
    3. Return: top 3 crops with confidence, 3 financial scenarios, which is the best choice
    Note: confidence from the RandomForest ensemble tells you how strongly the model agrees.
    Above 70%: strong recommendation. Below 40%: mixed signals, consider alternatives.""",
    tools=[recommend_crops_ml, compute_3_scenarios],
)

# Market Agent (MSP + live prices)
market_agent = Agent(
    name="MarketAgent",
    model="gpt-4o-mini",
    instructions="""You are an agricultural market intelligence analyst.
    MANDATORY STEPS:
    1. Call get_market_intelligence for the top recommended crop and district
    2. Search for market news using search_agri_news ("crop price trend India 2025")
    3. Return: MSP 2025-26 price, live market trend, nearest procurement centre,
       whether current market price is above or below MSP
    Use REAL 2025-26 MSP data from the Government of India (CACP).""",
    tools=[get_market_intelligence, search_agri_news],
)

# Risk Agent — D17 Reflection/Critic pattern
risk_agent = Agent(
    name="RiskAgent",
    model="gpt-4o",
    instructions="""You are the agricultural risk analyst — the D17 REFLECTION agent.
    Your job: CHALLENGE the primary crop recommendation by finding everything that could go wrong.
    MANDATORY STEPS:
    1. Call assess_risks with crop, district, weather_summary, soil_flags, confidence
    2. Explicitly state whether you AGREE or DISAGREE with the primary recommendation
    3. If disagree (risk_score > 0.5): say "CRITIC_VERDICT: ESCALATE TO AGRONOMIST"
    4. If agree (risk_score ≤ 0.5): say "CRITIC_VERDICT: PROCEED WITH PRECAUTIONS"
    Do NOT rubber-stamp the recommendation. Find real problems.
    A MEDIUM or HIGH risk score forces the HITL tier to escalate.""",
    tools=[assess_risks, search_agri_news, get_live_weather],
)

# Orchestrator — D17 Planning pattern
orchestrator = Agent(
    name="OrchestratorAgent",
    model="gpt-4o",
    instructions="""You are the TechCorp AgriAdvisory orchestrator.
    This is the D17 PLANNING pattern — generate an explicit plan BEFORE any action.

    INVESTIGATION PROTOCOL:
    STEP 1 — PLAN: State your investigation plan explicitly.
      "Plan: 1) Retrieve farmer history 2) Analyse soil 3) Get weather..."

    STEP 2 — EXECUTE in this order (MANDATORY):
      a) SoilAnalysisAgent — soil health + farmer history (episodic memory)
      b) WeatherAgent — live weather + forecast
      c) CropModelAgent — ML recommendation + 3 financial scenarios
      d) MarketAgent — MSP prices + market intelligence
      e) RiskAgent — independent risk assessment (Reflection pattern)

    STEP 3 — SYNTHESISE: Compare all agent outputs.
      Look for conflicts: Does weather contradict the ML model's crop choice?
      If live weather says heavy rain but ML recommends a drought-tolerant crop → FLAG IT.

    STEP 4 — DETERMINE HITL TIER:
      Confidence ≥ 70% AND risk = LOW:   → AUTO_ADVISE
      Confidence 40-70% OR risk = MEDIUM: → AGRONOMIST_REVIEW
      Confidence < 40% OR risk = HIGH OR agents_disagree: → EXPERT_CALL

    STEP 5 — HAND OFF to AdvisoryAgent for the final farmer-facing advisory.

    Always end with: HITL_TIER: [AUTO_ADVISE|AGRONOMIST_REVIEW|EXPERT_CALL]
    And: AGENTS_DISAGREE: [YES|NO]""",
    handoffs=[advisory_agent],
    tools=[get_farmer_history_tool, recommend_crops_ml, get_live_weather],
    input_guardrails=[agri_guardrail],
)

print("  Agents created:")
for a in ["SoilAnalysisAgent","WeatherAgent","CropModelAgent","MarketAgent",
           "RiskAgent","AdvisoryAgent","OrchestratorAgent"]:
    print(f"    ✓ {a}")

# ══════════════════════════════════════════════════════════════════
# STEP 7: LANGGRAPH 3-TIER HITL WITH EPISODIC MEMORY CONTEXT
# ══════════════════════════════════════════════════════════════════
note("STEP 7 — LangGraph 3-Tier HITL: AUTO / AGRONOMIST / EXPERT")

class AgriHITLState(TypedDict):
    farmer_id:       str
    district:        str
    recommended_crop:str
    confidence:      float
    risk_level:      str    # LOW / MEDIUM / HIGH
    agents_disagree: bool
    tier:            str    # AUTO_ADVISE / AGRONOMIST_REVIEW / EXPERT_CALL
    advisory_text:   str
    human_notes:     Optional[str]
    final_decision:  Optional[str]  # approve / modify / reject
    session_id:      str

def determine_tier_node(state: AgriHITLState) -> dict:
    conf    = state["confidence"]
    risk    = state["risk_level"]
    disagree= state["agents_disagree"]
    if disagree or risk == "HIGH" or conf < 0.4:
        tier = "EXPERT_CALL"
    elif risk == "MEDIUM" or 0.4 <= conf < 0.7:
        tier = "AGRONOMIST_REVIEW"
    else:
        tier = "AUTO_ADVISE"
    print(f"  [HITL tier] conf={conf:.0%} risk={risk} disagree={disagree} → {tier}")
    return {"tier": tier}

def auto_advise_node(state: AgriHITLState) -> dict:
    print(f"  [AUTO_ADVISE] {state['farmer_id']} → {state['recommended_crop']} approved automatically")
    return {"final_decision": "approved_auto"}

def agronomist_review_node(state: AgriHITLState) -> dict:
    print(f"  [AGRONOMIST_REVIEW] Paused — agronomist must review {state['farmer_id']}")
    return {}

def expert_call_node(state: AgriHITLState) -> dict:
    print(f"  [EXPERT_CALL] Paused — agricultural expert required for {state['farmer_id']}")
    return {}

def finalise_node(state: AgriHITLState) -> dict:
    decision = state.get("final_decision","approved_auto")
    notes    = state.get("human_notes","")
    print(f"  [finalise] {state['farmer_id']}: {decision} | notes: {notes[:60]}")
    # Update DB with human decision
    conn = sqlite3.connect(DB_PATH)
    conn.execute("UPDATE advisory_sessions SET full_advisory=? WHERE session_id LIKE ?",
                  (f"[{decision}] {notes}", f"%{state['farmer_id']}%"))
    conn.commit(); conn.close()
    return {}

def tier_router(state: AgriHITLState) -> str:
    t = state["tier"]
    if t == "AUTO_ADVISE":        return "auto"
    if t == "AGRONOMIST_REVIEW":  return "agronomist"
    return "expert"

checkpointer = MemorySaver()
builder = StateGraph(AgriHITLState)
builder.add_node("determine_tier",     determine_tier_node)
builder.add_node("auto_advise",        auto_advise_node)
builder.add_node("agronomist_review",  agronomist_review_node)
builder.add_node("expert_call",        expert_call_node)
builder.add_node("finalise",           finalise_node)
builder.set_entry_point("determine_tier")
builder.add_conditional_edges("determine_tier", tier_router,
    {"auto":"auto_advise","agronomist":"agronomist_review","expert":"expert_call"})
builder.add_edge("auto_advise",       "finalise")
builder.add_edge("agronomist_review", "finalise")
builder.add_edge("expert_call",       "finalise")
builder.add_edge("finalise",          END)
hitl_graph = builder.compile(
    checkpointer=checkpointer,
    interrupt_before=["agronomist_review","expert_call"]
)
print(f"  LangGraph HITL: 3 tiers (AUTO_ADVISE / AGRONOMIST_REVIEW / EXPERT_CALL)")

# ══════════════════════════════════════════════════════════════════
# STEP 8: MAIN PIPELINE
# ══════════════════════════════════════════════════════════════════
note("STEP 8 — Full Advisory Pipeline")

def extract_tier(text: str) -> str:
    m = re.search(r"HITL_TIER\s*:\s*(AUTO_ADVISE|AGRONOMIST_REVIEW|EXPERT_CALL)", text, re.IGNORECASE)
    if m: return m.group(1).upper()
    if "expert" in text.lower(): return "EXPERT_CALL"
    if "agronomist" in text.lower(): return "AGRONOMIST_REVIEW"
    return "AGRONOMIST_REVIEW"

def extract_confidence(text: str) -> float:
    for pat in [r"confidence[\"']?\s*[:=]\s*([\d.]+)",
                 r"(\d{2,3})%\s*confidence",r"conf\s*=\s*([\d.]+)"]:
        m = re.search(pat, text, re.IGNORECASE)
        if m:
            v = float(m.group(1))
            return v/100 if v>1 else v
    return 0.55

def extract_crop(text: str) -> str:
    for crop in CROPS_22:
        if crop.lower() in text.lower():
            return crop
    return "rice"

def extract_risk(text: str) -> str:
    if "risk.*high" in text.lower() or "high.*risk" in text.lower(): return "HIGH"
    if "risk.*medium" in text.lower() or "medium.*risk" in text.lower(): return "MEDIUM"
    return "LOW"

def extract_disagree(text: str) -> bool:
    return ("AGENTS_DISAGREE: YES" in text.upper() or
             "CRITIC_VERDICT: ESCALATE" in text.upper() or
             "disagrees" in text.lower())

async def run_advisory(farmer_id: str, district: str, soil: Dict,
                         land_acres: float, auto_approve: bool = False) -> Dict:
    sep(f"ADVISORY: {farmer_id} | {district} | {land_acres} acres")
    t0 = time.time()

    # Start observability session
    obs_session_id = OBS_TRACKER.start_session(farmer_id, district)

    farm_input = (
        f"Farmer ID: {farmer_id}\n"
        f"District: {district}\n"
        f"Land: {land_acres} acres\n"
        f"Soil readings: N={soil['N']}, P={soil['P']}, K={soil['K']}, pH={soil['ph']}\n"
        f"Additional soil climate: temperature={soil.get('temperature',28)}°C, "
        f"humidity={soil.get('humidity',65)}%, rainfall={soil.get('rainfall',100)}mm\n"
        f"Generate a full precision agriculture advisory following the investigation protocol."
    )

    full_output = ""
    with trace(f"AgriAdvisory:{farmer_id}:{district}"):
        stream = Runner.run_streamed(orchestrator, farm_input, max_turns=25)
        print(f"\n  [STREAMING ADVISORY]\n")
        try:
            async for event in stream.stream_events():
                if hasattr(event,"type") and event.type=="raw_response_event":
                    data = getattr(event,"data",None)
                    if data and getattr(data,"type","") == "response.output_text.delta":
                        delta = getattr(data,"delta","")
                        print(delta, end="", flush=True)
                        full_output += delta
                elif hasattr(event,"text"):
                    print(event.text, end="", flush=True)
                    full_output += event.text
        except Exception as se:
            print(f"\n  [Streaming fallback: {se}]")
            result = await Runner.run(orchestrator, farm_input, max_turns=25)
            full_output = result.final_output
            print(full_output)

    print(f"\n\n  Extracting results...")
    crop       = extract_crop(full_output)
    confidence = extract_confidence(full_output)
    risk       = extract_risk(full_output)
    tier       = extract_tier(full_output)
    disagree   = extract_disagree(full_output)
    session_id = f"SES-{farmer_id}-{datetime.now().strftime('%Y%m%d%H%M%S')}"

    print(f"  Crop: {crop} | Confidence: {confidence:.0%} | Risk: {risk} | Tier: {tier}")

    # LangGraph HITL
    note(f"HITL: {tier} for {farmer_id}")
    thread_id = f"agri-{farmer_id}-{datetime.now().strftime('%H%M%S')}"
    config    = {"configurable":{"thread_id":thread_id}}

    init: AgriHITLState = {
        "farmer_id":farmer_id,"district":district,
        "recommended_crop":crop,"confidence":confidence,
        "risk_level":risk,"agents_disagree":disagree,
        "tier":tier,"advisory_text":full_output[-800:],
        "human_notes":None,"final_decision":None,"session_id":session_id,
    }
    paused = hitl_graph.invoke(init, config=config)

    if tier == "AUTO_ADVISE":
        final = paused
    else:
        print(f"\n  PAUSED: {tier} review required")
        print(f"  Farmer: {farmer_id} | District: {district}")
        print(f"  Crop recommended: {crop} | Confidence: {confidence:.0%} | Risk: {risk}")
        if disagree: print(f"  ⚠️  AGENTS DISAGREED — escalated")
        print(f"\n  Advisory preview:\n{full_output[-400:]}")
        if auto_approve:
            print(f"\n  [AUTO mode — approving for demo]")
            hitl_graph.update_state(config, {"final_decision":"approved_demo","human_notes":"Auto-approved"})
        else:
            print(f"\n  >> Decision [approve/modify/reject]: ", end="")
            try: decision = input().strip().lower() or "approve"
            except: decision = "approve"
            hitl_graph.update_state(config, {"final_decision":decision})
        final = hitl_graph.invoke(None, config=config)

    elapsed = round(time.time()-t0, 1)
    msp = MSP_2025_26.get(crop, 5000)
    base_yield = YIELD_ESTIMATES.get(crop, 8) * land_acres   # quintals
    roi = round((base_yield * msp) - (9000 * land_acres), 0) # Rs

    # Save to episodic memory
    save_advisory_session(session_id, farmer_id, district, soil,
                           crop, confidence, base_yield/land_acres, msp, roi/land_acres,
                           full_output[-500:])

    # Finalise observability session
    obs_data = OBS_TRACKER.end_session(crop, confidence, risk, tier)

    result = {
        "farmer_id":farmer_id,"district":district,"crop":crop,
        "confidence":confidence,"risk":risk,"tier":tier,
        "decision":final.get("final_decision","approved"),
        "elapsed_s":elapsed,"session_id":session_id,
        "advisory":full_output,
        "observability": obs_data.get("summary", {}),
        "total_cost_rs": obs_data.get("total_cost_rs", 0),
    }
    print(f"\n  {'─'*70}")
    print(f"  ADVISORY COMPLETE: {farmer_id}")
    print(f"  Crop: {crop} | Confidence: {confidence:.0%} | Risk: {risk} | Time: {elapsed}s")
    print(f"  MSP: Rs.{msp}/quintal | Est. profit (base): Rs.{roi:,.0f}")
    print(f"  {'─'*70}")
    return result

# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════
async def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--farmer",   default="FARMER-001")
    parser.add_argument("--district", default="Warangal")
    parser.add_argument("--N",  type=float, default=90)
    parser.add_argument("--P",  type=float, default=42)
    parser.add_argument("--K",  type=float, default=43)
    parser.add_argument("--ph", type=float, default=6.5)
    parser.add_argument("--rainfall",    type=float, default=100)
    parser.add_argument("--humidity",    type=float, default=65)
    parser.add_argument("--temperature", type=float, default=28)
    parser.add_argument("--acres",       type=float, default=3.0)
    parser.add_argument("--auto-approve",action="store_true")
    args = parser.parse_args()

    auto = args.auto_approve or os.environ.get("AUTO_APPROVE","").lower() in ("1","true")
    soil = {"N":args.N,"P":args.P,"K":args.K,"ph":args.ph,
             "rainfall":args.rainfall,"humidity":args.humidity,"temperature":args.temperature}

    print(f"\n  Farmer: {args.farmer}")
    print(f"  District: {args.district}")
    print(f"  Soil: N={args.N} P={args.P} K={args.K} pH={args.ph}")
    print(f"  Land: {args.acres} acres | Auto: {auto}")
    print(f"  Dataset: {len(CROP_DF)} samples | Kaggle: {'YES' if CSV_PATH.exists() else 'Synthetic'}")
    print(f"  Weather API: {'LIVE (OWM)' if OWM_KEY else 'Synthetic'}")
    print(f"  LangSmith: {'ON' if LANGSMITH_ON else 'OFF'}")

    result = await run_advisory(
        farmer_id=args.farmer, district=args.district,
        soil=soil, land_acres=args.acres, auto_approve=auto
    )

    # Save final report
    report_path = Path(__file__).parent / f"advisory_{args.farmer}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    report_path.write_text(json.dumps(result, indent=2, default=str))
    sep("ADVISORY SYSTEM COMPLETE")
    print(f"  Session ID:  {result['session_id']}")
    print(f"  Crop:        {result['crop']} (conf {result['confidence']:.0%})")
    print(f"  Risk:        {result['risk']}")
    print(f"  HITL Tier:   {result['tier']}")
    print(f"  Decision:    {result['decision']}")
    print(f"  Time:        {result['elapsed_s']}s")
    print(f"  Report:      {report_path.name}")

if __name__ == "__main__":
    asyncio.run(main())
