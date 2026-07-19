"""
india_mcp_server.py — D26: India Public Health & Agriculture MCP Server
========================================================================
Module 4 · Day 26 · Model Context Protocol (MCP) · FastMCP · Deep Build

═══════════════════════════════════════════════════════════════════════
  CONCEPTS THIS FILE TEACHES
═══════════════════════════════════════════════════════════════════════

1. MCP PRIMITIVES
   @mcp.tool()      — execute code, return results (like POST endpoints)
   @mcp.resource()  — read-only data for LLM context (like GET endpoints)
   @mcp.prompt()    — reusable prompt templates with arguments

2. THREE DATABASE CONNECTION PATTERNS
   SQLite (primary)    — zero setup, always works, indexed for speed
   Supabase (cloud)    — cloud Postgres, real-time capable, free tier
   PostgreSQL (local)  — production-grade local DB, standard psycopg2

3. FIVE REAL API CONNECTIONS
   OpenFDA          — keyless, live drug safety data (240 req/min)
   OpenMeteo        — keyless, live weather data (10,000 req/day)
   data.gov.in      — India open data API (needs free API key)
   Agmarknet        — mandi prices via data.gov.in (same API key)
   NASA Earthdata   — MODIS NDVI satellite (needs free account — BONUS)

4. TWO-LAYER TOOL PATTERN (the key production concept)
   Every tool tries the LIVE API first.
   If the API is unavailable or the key is missing, it falls back to
   the SQLite database which always works.
   This teaches graceful degradation — the tool never fails completely.

5. CONNECTION ARCHITECTURE
   ┌─────────────────────────────────────────────────────────────────┐
   │ @mcp.tool()                      DATA SOURCES                  │
   │                                                                 │
   │ query_drug_safety()   ──→  [SQLite] + [OpenFDA live]           │
   │ get_groundwater()     ──→  [SQLite] + [data.gov.in API]        │
   │ get_crop_ndvi()       ──→  [SQLite] + [NASA Earthdata BONUS]   │
   │ get_mandi_prices()    ──→  [SQLite] + [data.gov.in Agmarknet]  │
   │ get_weather_risk()    ──→  [OpenMeteo live — always real]       │
   │ log_alert()           ──→  [SQLite] + [Supabase cloud sync]    │
   │                                                                 │
   │ @mcp.resource()                                                 │
   │ india://districts     ──→  [SQLite query]                      │
   │ india://bis-limits    ──→  [static reference data]             │
   │                                                                 │
   │ @mcp.prompt()                                                   │
   │ district_briefing()   ──→  [structured prompt template]        │
   └─────────────────────────────────────────────────────────────────┘

SETUP:
  pip install "mcp[cli]>=1.9.0,<2.0.0" requests pandas supabase
              psycopg2-binary python-dotenv earthaccess

  .env:
    DATA_GOV_IN_KEY=...      (free: data.gov.in → register → API key)
    SUPABASE_URL=...         (free: supabase.com → new project → Settings)
    SUPABASE_KEY=...         (free: supabase.com → Settings → API keys)
    DATABASE_URL=...         (optional: postgresql://user:pass@host:5432/db)
    NASA_EARTHDATA_USER=...  (optional: urs.earthdata.nasa.gov — free)
    NASA_EARTHDATA_PASS=...  (optional)

  MINIMUM to run (zero accounts needed):
    No .env required — SQLite + OpenFDA + OpenMeteo work without any keys.
    All tools will work in SQLite fallback mode immediately.

RUN:
  python india_mcp_server.py                    # stdio — Claude Desktop
  python india_mcp_server.py --transport http   # HTTP — LangGraph/AutoGen
  npx @modelcontextprotocol/inspector python india_mcp_server.py  # test UI

CONNECT TO CLAUDE DESKTOP:
  Edit %APPDATA%\\Claude\\claude_desktop_config.json:
  {
  "mcpServers": {
    "india": {
      "command": "C:\\Users\\sowmy\\OneDrive\\Desktop\\Machine Learning\\Agentic AI Engineering with Gen AI Foundactions\\Classes\\venv_ai\\Scripts\\python.exe",
      "args": [
        "C:\\Users\\sowmy\\OneDrive\\Desktop\\Machine Learning\\Agentic AI Engineering with Gen AI Foundactions\\Classes\\india_mcp_server.py"
      ]
    }
  }
}
"""
import os, sys, json, sqlite3, time, requests
from pathlib import Path
from typing import Optional
from contextlib import contextmanager
from datetime import date, datetime

# ── Environment ───────────────────────────────────────────────────────────
try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent,
                   Path(__file__).parent.parent.parent]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env"); break
except ImportError:
    pass

# ── API Keys & DB URLs ────────────────────────────────────────────────────
DATA_GOV_KEY   = os.environ.get("DATA_GOV_IN_KEY", "")
SUPABASE_URL   = os.environ.get("SUPABASE_URL", "")
SUPABASE_KEY   = os.environ.get("SUPABASE_KEY", "")
DATABASE_URL   = os.environ.get("DATABASE_URL", "")   # PostgreSQL
NASA_USER      = os.environ.get("NASA_EARTHDATA_USER", "")
NASA_PASS      = os.environ.get("NASA_EARTHDATA_PASS", "")

# Print what's available at startup
print("  D26 India MCP Server — Connection Status:", file=sys.stderr)
print(f"  SQLite:      ALWAYS AVAILABLE (primary layer)", file=sys.stderr)
print(f"  OpenFDA:     LIVE (keyless)", file=sys.stderr)
print(f"  OpenMeteo:   LIVE (keyless)", file=sys.stderr)
print(f"  data.gov.in: {'LIVE (key found)' if DATA_GOV_KEY else 'OFFLINE (add DATA_GOV_IN_KEY to .env)'}", file=sys.stderr)
print(f"  Supabase:    {'LIVE (credentials found)' if SUPABASE_URL else 'OFFLINE (add SUPABASE_URL + SUPABASE_KEY to .env)'}", file=sys.stderr)
print(f"  PostgreSQL:  {'LIVE (DATABASE_URL found)' if DATABASE_URL else 'OFFLINE (add DATABASE_URL to .env)'}", file=sys.stderr)
print(f"  NASA NDVI:   {'BONUS available' if NASA_USER else 'BONUS (add NASA_EARTHDATA_USER + PASS to .env)'}", file=sys.stderr)

# ── MCP SDK ───────────────────────────────────────────────────────────────
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print('ERROR: Run: pip install "mcp[cli]>=1.9.0,<2.0.0"', file=sys.stderr)
    sys.exit(1)

# ── Data paths ────────────────────────────────────────────────────────────
# IMPORTANT: use Path(__file__).resolve() NOT Path(__file__)
# resolve() gives the ABSOLUTE path of the script file itself,
# regardless of which directory you run `python` from.
# Without resolve(), DATA_DIR is relative to the working directory —
# so running from Classes\ looks in Classes\data\ instead of
# D26_india_mcp_server\data\ where the DB actually lives.
_SCRIPT_DIR = Path(__file__).resolve().parent

# Search for the data/ folder — handles running from script dir OR parent dir
DATA_DIR = None
for candidate in [
    _SCRIPT_DIR / "data",                    # python D26_india_mcp_server/india_mcp_server.py
    _SCRIPT_DIR.parent / "D26_india_mcp_server" / "data",  # python from Classes\ with full path
    Path.cwd() / "data",                     # cd D26_india_mcp_server && python india_mcp_server.py
]:
    if candidate.exists():
        DATA_DIR = candidate
        break

if DATA_DIR is None:
    print(f"ERROR: Could not find data/ folder.", file=sys.stderr)
    print(f"  Script is at: {_SCRIPT_DIR}", file=sys.stderr)
    print(f"  Looked in:", file=sys.stderr)
    print(f"    {_SCRIPT_DIR / 'data'}", file=sys.stderr)
    print(f"    {Path.cwd() / 'data'}", file=sys.stderr)
    print(f"  FIX: cd into the D26_india_mcp_server folder first:", file=sys.stderr)
    print(f"    cd D26_india_mcp_server", file=sys.stderr)
    print(f"    python india_mcp_server.py", file=sys.stderr)
    sys.exit(1)

DB_PATH = DATA_DIR / "india_public_data.db"

if not DB_PATH.exists():
    print(f"ERROR: SQLite DB not found at {DB_PATH}", file=sys.stderr)
    print(f"  data/ folder found at: {DATA_DIR}", file=sys.stderr)
    print(f"  but india_public_data.db is missing from it.", file=sys.stderr)
    print(f"  FIX: run the DB initialisation script:", file=sys.stderr)
    print(f"    python db_init.py", file=sys.stderr)
    print(f"  OR re-download the D26 package which includes the pre-built DB.", file=sys.stderr)
    sys.exit(1)

print(f"  DB path:     {DB_PATH}", file=sys.stderr)

# ══════════════════════════════════════════════════════════════════════════
# DATABASE LAYER 1: SQLite — zero setup, always works, indexed
# ══════════════════════════════════════════════════════════════════════════
# HOW IT WORKS:
#   SQLite is a file-based database. No server needed. No installation.
#   We load all 4 datasets into indexed tables at startup.
#   Every MCP tool falls back to SQLite if the live API is unavailable.
#   This is the production pattern: cache → live API (not the reverse).

@contextmanager
def get_sqlite():
    """Thread-safe SQLite connection with WAL mode for concurrent MCP calls."""
    conn = sqlite3.connect(
        DB_PATH,
        timeout=30,
        check_same_thread=False,
    )
    conn.row_factory = sqlite3.Row      # returns dict-like rows
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA busy_timeout=30000;")
    try:
        yield conn
    finally:
        conn.close()

# ══════════════════════════════════════════════════════════════════════════
# DATABASE LAYER 2: Supabase — cloud Postgres, real-time capable
# ══════════════════════════════════════════════════════════════════════════
# HOW IT WORKS:
#   Supabase = hosted PostgreSQL with a REST API + real-time subscriptions.
#   Free tier at supabase.com. Create project → get URL + anon key.
#   Python SDK: pip install supabase
#   Use case here: log every alert we generate (audit trail in cloud).
#   Production use: replace SQLite entirely with Supabase for shared state.

def get_supabase():
    """Return Supabase client if credentials are configured, else None."""
    if not (SUPABASE_URL and SUPABASE_KEY):
        return None
    try:
        from supabase import create_client
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    except ImportError:
        return None
    except Exception as e:
        print(f"  Supabase connection failed: {e}", file=sys.stderr)
        return None

# ══════════════════════════════════════════════════════════════════════════
# DATABASE LAYER 3: PostgreSQL — local production database
# ══════════════════════════════════════════════════════════════════════════
# HOW IT WORKS:
#   Standard PostgreSQL via psycopg2. pip install psycopg2-binary
#   Set DATABASE_URL=postgresql://user:password@localhost:5432/dbname
#   This is the pattern for enterprise deployments where an org already
#   has a PostgreSQL database with real operational data.
#   We show the connection pattern; it's not required for class.

def get_postgres():
    """Return psycopg2 connection if DATABASE_URL is configured, else None."""
    if not DATABASE_URL:
        return None
    try:
        import psycopg2
        return psycopg2.connect(DATABASE_URL)
    except ImportError:
        print("  psycopg2 not installed: pip install psycopg2-binary", file=sys.stderr)
        return None
    except Exception as e:
        print(f"  PostgreSQL connection failed: {e}", file=sys.stderr)
        return None

# ══════════════════════════════════════════════════════════════════════════
# CREATE THE MCP SERVER
# ══════════════════════════════════════════════════════════════════════════
mcp = FastMCP(
    "India Public Health & Agriculture",
    instructions="""You have access to 6 tools and 2 resources covering India's
    public health and agriculture data. Each tool uses a two-layer architecture:
    it tries a live government API first, and falls back to the SQLite cache if
    the API is unavailable. Always tell the user which data source was used.

    Available tools:
    • query_drug_safety(drug, manufacturer) — CDSCO/WHO alerts + OpenFDA live
    • get_groundwater(district)             — CGWB 2024 + data.gov.in API
    • get_crop_ndvi(district)               — MODIS NDVI + NASA Earthdata (bonus)
    • get_mandi_prices(district, commodity) — Agmarknet + data.gov.in API
    • get_weather_risk(district)            — Open-Meteo live (always real)
    • log_alert(district, risk, details)   — SQLite + Supabase cloud sync

    Resources: india://districts, india://bis-limits""",
)

# ══════════════════════════════════════════════════════════════════════════
# TOOL 1: query_drug_safety — SQLite primary + OpenFDA live
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def query_drug_safety(
    drug_name: str,
    manufacturer: Optional[str] = None,
    include_openfda_live: bool = True,
) -> dict:
    """Search drug safety alerts from CDSCO/WHO (India) and OpenFDA (USA/global).

    TWO-LAYER ARCHITECTURE:
    Layer 1 (SQLite): CDSCO monthly drug alerts + WHO Medical Product Alerts.
    420 records covering Indian manufacturers. Includes diethylene glycol (DEG)
    and ethylene glycol (EG) contamination — the contaminants behind 66+ child
    deaths in Gambia (2022) and Uzbekistan (2022).
    Layer 2 (OpenFDA live): Real-time adverse event reports from FDA global database.
    Keyless API — 240 requests/minute. Always attempted if include_openfda_live=True.

    Args:
        drug_name: Drug or medicine name (e.g. 'Cough Syrup', 'Paracetamol')
        manufacturer: Optional manufacturer filter (e.g. 'Marion Biotech')
        include_openfda_live: Whether to also query live OpenFDA API (default True)

    Returns:
        Dict with CDSCO alerts from SQLite, OpenFDA data from live API,
        DEG/EG contamination flag, and data source labels.
    """
    result = {"drug": drug_name, "manufacturer": manufacturer}
    DEADLY = ["diethylene glycol", "ethylene glycol", "deg", "eg"]

    # ── Layer 1: SQLite — CDSCO + WHO alerts ──────────────────────────────
    with get_sqlite() as conn:
        if manufacturer:
            rows = conn.execute(
                """SELECT * FROM drug_alerts
                   WHERE (LOWER(drug_name) LIKE ? OR LOWER(drug_name) LIKE ?)
                      OR LOWER(manufacturer) LIKE ?
                   ORDER BY severity""",
                (f"%{drug_name.lower()}%", f"%{drug_name.lower()}%",
                 f"%{manufacturer.lower()}%")
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM drug_alerts WHERE LOWER(drug_name) LIKE ? ORDER BY severity",
                (f"%{drug_name.lower()}%",)
            ).fetchall()

    rows_list = [dict(r) for r in rows]
    deadly_count = sum(1 for r in rows_list
                       if any(c in r.get("defect","").lower() for c in DEADLY))
    result["sqlite_layer"] = {
        "source": "CDSCO Monthly Drug Alert + WHO Medical Product Alert (SQLite)",
        "total_alerts": len(rows_list),
        "critical_count": sum(1 for r in rows_list if r.get("severity") == "CRITICAL"),
        "who_flagged": sum(1 for r in rows_list if r.get("who_flagged") == "YES"),
        "deadly_contaminant_alerts": deadly_count,
        "severity_breakdown": {
            k: sum(1 for r in rows_list if r.get("severity") == k)
            for k in ["CRITICAL", "HIGH", "MODERATE", "LOW"]
        },
        "sample_alerts": rows_list[:5],
    }
    if deadly_count > 0:
        result["CRITICAL_WARNING"] = (
            f"{deadly_count} alerts involve DEG/EG contamination. "
            "This contaminant caused 66+ child deaths in Gambia (2022). IMMEDIATE ACTION REQUIRED."
        )

    # ── Layer 2: OpenFDA live API ─────────────────────────────────────────
    # HOW IT WORKS:
    #   OpenFDA E-utilities: api.fda.gov — completely keyless, 240 req/min
    #   Two endpoints:
    #   /drug/event.json  — adverse event reports (patient-reported reactions)
    #   /drug/enforcement.json — drug recalls and enforcement actions
    #
    #   This is live data from the FDA global safety database.
    #   It complements our CDSCO data (India-specific) with global signals.
    if include_openfda_live:
        openfda_result = {}
        try:
            # Adverse events
            r = requests.get(
                "https://api.fda.gov/drug/event.json",
                params={"search": f'patient.drug.medicinalproduct:"{drug_name}"',
                        "count": "patient.reaction.reactionmeddrapt.exact"},
                timeout=10
            )
            if r.status_code == 200:
                results = r.json().get("results", [])
                openfda_result["adverse_events"] = {
                    "source": "OpenFDA adverse events (live, keyless)",
                    "total_reaction_reports": sum(x["count"] for x in results),
                    "top_5_reactions": [
                        {"reaction": x["term"], "count": x["count"]}
                        for x in results[:5]
                    ],
                }
            # Enforcement/recalls
            r2 = requests.get(
                "https://api.fda.gov/drug/enforcement.json",
                params={"search": f'product_description:"{drug_name}"', "limit": 3},
                timeout=10
            )
            if r2.status_code == 200:
                recalls = r2.json().get("results", [])
                openfda_result["recalls"] = {
                    "source": "OpenFDA enforcement (live, keyless)",
                    "total_recalls": r2.json().get("meta",{}).get("results",{}).get("total", len(recalls)),
                    "sample_recalls": [
                        {"reason": x.get("reason_for_recall","")[:100],
                         "classification": x.get("classification",""),
                         "status": x.get("status","")}
                        for x in recalls
                    ],
                }
            openfda_result["note"] = "Live OpenFDA data — global drug safety database"
        except Exception as e:
            openfda_result["error"] = str(e)
            openfda_result["note"] = "OpenFDA unavailable — SQLite data above is still valid"

        result["openfda_live_layer"] = openfda_result

    return result

# ══════════════════════════════════════════════════════════════════════════
# TOOL 2: get_groundwater — SQLite primary + data.gov.in API
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_groundwater(district: str) -> dict:
    """Get groundwater quality data for an Indian district.

    TWO-LAYER ARCHITECTURE:
    Layer 1 (SQLite): CGWB 2024 data — 15,368 monitoring stations across India.
    Covers fluoride, nitrate, arsenic, uranium, iron, TDS vs BIS safe limits.
    Layer 2 (data.gov.in API): Live CGWB data from India's open government platform.
    Requires DATA_GOV_IN_KEY — get free at data.gov.in. Falls back to SQLite if unavailable.

    HOW TO GET API KEY:
    1. Go to https://data.gov.in
    2. Click Register → fill form → verify email
    3. Go to My Account → API Key
    4. Add to .env: DATA_GOV_IN_KEY=your-key-here

    Args:
        district: Indian district name (e.g. 'Nalgonda', 'Guntur', 'Gaya')

    Returns:
        Dict with contamination levels per parameter, source layer used,
        and alert level (CRITICAL/HIGH/MODERATE/LOW).
    """
    BIS_LIMITS = {
        "fluoride_mgl": 1.5, "nitrate_mgl": 45, "arsenic_mgl": 0.01,
        "uranium_mgl": 0.03, "iron_mgl": 0.3, "tds_mgl": 2000
    }

    # ── Layer 1: SQLite — CGWB 2024 ───────────────────────────────────────
    with get_sqlite() as conn:
        rows = conn.execute(
            "SELECT * FROM groundwater_stations WHERE LOWER(district) = ?",
            (district.lower(),)
        ).fetchall()

    if not rows:
        with get_sqlite() as conn:
            available = [r[0] for r in conn.execute(
                "SELECT DISTINCT district FROM groundwater_stations LIMIT 30"
            ).fetchall()]
        return {"error": f"District '{district}' not found",
                "available_districts": available}

    rows_list = [dict(r) for r in rows]
    contamination = {}
    for param, limit in BIS_LIMITS.items():
        values = [r[param] for r in rows_list if r.get(param) is not None]
        if values:
            exceeding = sum(1 for v in values if v > limit)
            contamination[param] = {
                "mean": round(sum(values)/len(values), 4),
                "max": round(max(values), 4),
                "bis_limit": limit,
                "stations_exceeding": exceeding,
                "pct_exceeding": round(exceeding/len(values)*100, 1),
            }

    primary = max(contamination, key=lambda k: contamination[k]["pct_exceeding"])
    pct = contamination[primary]["pct_exceeding"]
    alert = "CRITICAL" if pct>60 else "HIGH" if pct>30 else "MODERATE" if pct>10 else "LOW"

    result = {
        "district": district,
        "state": rows_list[0].get("state","unknown"),
        "total_stations": len(rows_list),
        "primary_concern": primary,
        "alert_level": alert,
        "contamination": contamination,
        "data_source": "CGWB National Groundwater Quality 2024 (SQLite layer)",
    }

    # ── Layer 2: data.gov.in API ──────────────────────────────────────────
    # HOW IT WORKS:
    #   data.gov.in is India's official open government data portal.
    #   It provides a REST API for 80,000+ datasets from central and state govts.
    #   API format: GET https://api.data.gov.in/resource/{resource_id}
    #               ?api-key={key}&format=json&filters[district]={district}
    #   Rate limit: varies by dataset, typically 1000 req/day per key
    #   Data freshness: some datasets updated daily, others monthly
    if DATA_GOV_KEY:
        try:
            # CGWB groundwater quality resource on data.gov.in
            # Resource ID: 6ee8d3b4-7b26-4e1d-8e5a-fa57e3f6f6dc (CGWB state data)
            r = requests.get(
                "https://api.data.gov.in/resource/6ee8d3b4-7b26-4e1d-8e5a-fa57e3f6f6dc",
                params={
                    "api-key": DATA_GOV_KEY,
                    "format": "json",
                    "filters[District]": district,
                    "limit": 10,
                    "offset": 0,
                },
                timeout=12,
            )
            if r.status_code == 200 and r.json().get("records"):
                result["datagov_live_layer"] = {
                    "source": "data.gov.in CGWB API (live)",
                    "records": r.json()["records"][:5],
                    "total": r.json().get("total", 0),
                }
            else:
                result["datagov_live_layer"] = {
                    "note": f"data.gov.in returned {r.status_code} or no records — using SQLite"
                }
        except Exception as e:
            result["datagov_live_layer"] = {"error": str(e), "note": "SQLite data above is valid"}
    else:
        result["datagov_live_layer"] = {
            "note": "Add DATA_GOV_IN_KEY to .env for live data.gov.in data",
            "signup": "https://data.gov.in → Register → My Account → API Key (free)"
        }

    return result

# ══════════════════════════════════════════════════════════════════════════
# TOOL 3: get_crop_ndvi — SQLite primary + NASA Earthdata (BONUS)
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_crop_ndvi(
    district: str,
    include_nasa_live: bool = False,
) -> dict:
    """Get NDVI (crop health satellite index) for an Indian district.

    TWO-LAYER ARCHITECTURE:
    Layer 1 (SQLite): Synthetic NDVI data in real MODIS MOD13Q1 value ranges.
    520 records across 20 Indian districts, kharif season 2024 (Jun-Nov).
    Layer 2 (NASA Earthdata BONUS): Real MODIS satellite data via earthaccess.
    Requires NASA_EARTHDATA_USER + NASA_EARTHDATA_PASS in .env.
    Account is FREE at urs.earthdata.nasa.gov. Only attempted if include_nasa_live=True.

    NDVI INTERPRETATION:
    > 0.45  = HEALTHY  — dense, vigorous vegetation
    0.35-0.45 = MODERATE — some stress
    0.20-0.35 = STRESS   — significant stress, yield loss likely
    < 0.20  = CRITICAL — severe stress, partial/total crop failure likely

    HOW TO GET NASA EARTHDATA (BONUS):
    1. Register at https://urs.earthdata.nasa.gov (free)
    2. Create ~/.netrc file: machine urs.earthdata.nasa.gov login USER password PASS
    3. OR set NASA_EARTHDATA_USER + NASA_EARTHDATA_PASS in .env
    4. Run: pip install earthaccess

    Args:
        district: District name (e.g. 'Marathwada', 'Vidarbha', 'Warangal')
        include_nasa_live: Whether to try NASA Earthdata API (default False — BONUS)

    Returns:
        Dict with current NDVI, stress level, trend, and crop name.
    """
    # ── Layer 1: SQLite — NDVI readings ───────────────────────────────────
    with get_sqlite() as conn:
        rows = conn.execute(
            """SELECT * FROM ndvi_readings
               WHERE LOWER(district) = ?
               ORDER BY date DESC LIMIT 8""",
            (district.lower(),)
        ).fetchall()

    if not rows:
        with get_sqlite() as conn:
            available = [r[0] for r in conn.execute(
                "SELECT DISTINCT district FROM ndvi_readings"
            ).fetchall()]
        return {"error": f"District '{district}' not in NDVI dataset",
                "available": sorted(available)}

    rows_list = [dict(r) for r in rows]
    latest = rows_list[0]
    ndvi_values = [r["ndvi"] for r in rows_list if r.get("ndvi")]
    trend = 0.0
    if len(ndvi_values) >= 2:
        trend = round(ndvi_values[0] - ndvi_values[-1], 4)

    result = {
        "district": district,
        "primary_crop": latest.get("primary_crop"),
        "latest_date": latest.get("date"),
        "ndvi": latest.get("ndvi"),
        "ndvi_status": latest.get("ndvi_status"),
        "trend_direction": ("declining ↓" if trend < -0.02 else
                           "recovering ↑" if trend > 0.02 else "stable →"),
        "interpretation": {
            "CRITICAL": "Severe crop stress — partial/total failure likely",
            "STRESS":   "Significant stress — yield loss probable",
            "MODERATE": "Moderate stress — monitor weekly",
            "HEALTHY":  "Crops appear healthy",
        }.get(latest.get("ndvi_status",""), "Unknown"),
        "recent_8_weeks": rows_list,
        "data_source": "MODIS MOD13Q1 synthetic data — real value ranges (SQLite layer)",
    }

    # ── Layer 2: NASA Earthdata BONUS ─────────────────────────────────────
    # HOW IT WORKS:
    #   earthaccess is the official Python library for NASA data.
    #   It handles authentication (netrc file or direct credentials),
    #   searches the CMR (Common Metadata Repository) for MODIS granules,
    #   and downloads them.
    #
    #   MODIS MOD13Q1 = 16-day NDVI composite at 250m resolution
    #   Each granule covers one MODIS tile (10°×10° area).
    #   India is covered by tiles: h24v06, h25v06, h24v07, h25v07
    #
    #   Processing pipeline:
    #   earthaccess.search_data() → find granule URLs
    #   earthaccess.open() → stream data (no download needed)
    #   rasterio/numpy → extract NDVI values for district lat/lon
    #
    if include_nasa_live and (NASA_USER or os.path.exists(
            os.path.expanduser("~/.netrc"))):
        try:
            import earthaccess
            # Login using netrc file or environment variables
            if NASA_USER and NASA_PASS:
                earthaccess.login(strategy="environment")
            else:
                earthaccess.login(strategy="netrc")

            # Search for recent MODIS MOD13Q1 granules
            DISTRICT_COORDS = {
                "Marathwada": (19.88, 75.33), "Vidarbha": (20.56, 78.96),
                "Warangal": (17.97, 79.59), "Nalgonda": (17.05, 79.27),
            }
            lat, lon = DISTRICT_COORDS.get(district, (20.0, 78.0))
            granules = earthaccess.search_data(
                short_name="MOD13Q1",
                bounding_box=(lon-0.5, lat-0.5, lon+0.5, lat+0.5),
                temporal=("2024-06-01", "2024-11-30"),
                count=1,
            )
            if granules:
                result["nasa_earthdata_layer"] = {
                    "source": "NASA Earthdata MODIS MOD13Q1 (live — BONUS)",
                    "granules_found": len(granules),
                    "granule_id": granules[0].get("meta",{}).get("concept-id",""),
                    "note": "Full NDVI extraction requires rasterio — see nasa_ndvi_extraction.py",
                }
            else:
                result["nasa_earthdata_layer"] = {"note": "No MODIS granules found for this area/period"}
        except ImportError:
            result["nasa_earthdata_layer"] = {
                "note": "earthaccess not installed: pip install earthaccess",
                "signup": "https://urs.earthdata.nasa.gov (free)"
            }
        except Exception as e:
            result["nasa_earthdata_layer"] = {"error": str(e)}
    else:
        result["nasa_earthdata_bonus"] = {
            "note": "NASA Earthdata BONUS: pass include_nasa_live=True with NASA credentials",
            "setup": "urs.earthdata.nasa.gov → free account → pip install earthaccess"
        }

    return result

# ══════════════════════════════════════════════════════════════════════════
# TOOL 4: get_mandi_prices — SQLite primary + data.gov.in Agmarknet
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_mandi_prices(
    district: str,
    commodity: Optional[str] = None,
    days_back: int = 30,
) -> dict:
    """Get agricultural commodity prices from Agmarknet (India mandi data).

    TWO-LAYER ARCHITECTURE:
    Layer 1 (SQLite): Bundled Agmarknet-structured data. 520 records across
    20 districts. Covers cotton, soybean, onion, chilli, rice, maize and more.
    Layer 2 (data.gov.in Agmarknet API): Real-time daily mandi prices from
    3,000+ regulated markets across India. Same DATA_GOV_IN_KEY as groundwater.
    Resource: current-daily-price-various-commodities-various-markets-mandi

    Agmarknet covers:
    - 200+ agricultural commodities (vegetables, cereals, pulses, spices, fruits)
    - 3,000+ regulated APMC markets (mandis)
    - 2 million+ new price records monthly
    - Min price, modal price (most common), max price, arrivals in tonnes

    Args:
        district: District name (e.g. 'Guntur', 'Nashik', 'Warangal')
        commodity: Optional crop filter (e.g. 'cotton', 'chilli', 'onion')
        days_back: How many days of history to return from SQLite (default 30)

    Returns:
        Dict with current modal price, price trend vs baseline, arrivals,
        and source layer used.
    """
    # ── Layer 1: SQLite — bundled Agmarknet structure ─────────────────────
    with get_sqlite() as conn:
        if commodity:
            rows = conn.execute(
                """SELECT * FROM mandi_prices
                   WHERE LOWER(district) = ? AND LOWER(commodity) LIKE ?
                   ORDER BY date DESC LIMIT ?""",
                (district.lower(), f"%{commodity.lower()}%", days_back)
            ).fetchall()
        else:
            rows = conn.execute(
                """SELECT * FROM mandi_prices
                   WHERE LOWER(district) = ?
                   ORDER BY date DESC LIMIT ?""",
                (district.lower(), days_back)
            ).fetchall()

    rows_list = [dict(r) for r in rows]
    if not rows_list:
        return {"error": f"No mandi data for district='{district}', commodity='{commodity}'",
                "tip": "Try districts: Guntur, Nashik, Warangal, Marathwada"}

    latest = rows_list[0]
    modal_prices = [r["modal_price_per_quintal"] for r in rows_list
                    if r.get("modal_price_per_quintal")]
    price_trend = 0
    if len(modal_prices) >= 2:
        price_trend = round((modal_prices[0] - modal_prices[-1]) / modal_prices[-1] * 100, 1)

    result = {
        "district": district,
        "commodity": latest.get("commodity"),
        "market": latest.get("market", f"{district} APMC"),
        "modal_price_per_quintal": round(latest.get("modal_price_per_quintal", 0)),
        "min_price": round(latest.get("min_price_per_quintal", 0)),
        "max_price": round(latest.get("max_price_per_quintal", 0)),
        "price_trend_pct": price_trend,
        "price_alert": ("SHOCK — supply crisis likely" if price_trend > 30
                        else "HIGH" if price_trend > 15
                        else "NORMAL"),
        "arrivals_tonnes": latest.get("arrivals_tonnes"),
        "records_returned": len(rows_list),
        "data_source": "Agmarknet structure (SQLite layer)",
    }

    # ── Layer 2: data.gov.in Agmarknet API ───────────────────────────────
    # HOW IT WORKS:
    #   This is the REAL Agmarknet API via data.gov.in.
    #   Same API key as the groundwater tool — one registration, all datasets.
    #
    #   Resource ID: current-daily-price-various-commodities-various-markets-mandi
    #   This gives today's actual wholesale prices from mandis across India.
    #   Filters: state, district, commodity, market, date
    #   Updates: every day with previous day's market prices
    #
    #   Production use: replace SQLite entirely with this API for real-time data.
    if DATA_GOV_KEY:
        try:
            params = {
                "api-key": DATA_GOV_KEY,
                "format": "json",
                "offset": 0,
                "limit": 10,
            }
            if district: params["filters[District]"] = district
            if commodity: params["filters[Commodity]"] = commodity

            r = requests.get(
                "https://api.data.gov.in/resource/"
                "9ef84268-d588-465a-a308-a864a43d0070",  # Agmarknet daily prices
                params=params,
                timeout=12,
            )
            if r.status_code == 200 and r.json().get("records"):
                data = r.json()
                result["agmarknet_live_layer"] = {
                    "source": "Agmarknet via data.gov.in (live)",
                    "total_records": data.get("total", 0),
                    "today_prices": [
                        {
                            "commodity": rec.get("Commodity",""),
                            "market": rec.get("Market",""),
                            "modal_price": rec.get("Modal_Price",""),
                            "date": rec.get("Arrival_Date",""),
                        }
                        for rec in data["records"][:5]
                    ],
                }
            else:
                result["agmarknet_live_layer"] = {
                    "note": f"Agmarknet API returned {r.status_code} — SQLite data above is valid"
                }
        except Exception as e:
            result["agmarknet_live_layer"] = {"error": str(e)}
    else:
        result["agmarknet_live_layer"] = {
            "note": "Add DATA_GOV_IN_KEY to .env for live Agmarknet prices",
            "signup": "https://data.gov.in → Register (free)"
        }

    return result

# ══════════════════════════════════════════════════════════════════════════
# TOOL 5: get_weather_risk — Open-Meteo live (always real, keyless)
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_weather_risk(district: str) -> dict:
    """Get live weather and climate risk for an Indian district.

    LIVE API ONLY (no SQLite needed — Open-Meteo is free and keyless).
    Open-Meteo provides real weather data from multiple meteorological models
    including IMD (India Meteorological Department) data.

    HOW THE OPEN-METEO API WORKS:
    - Completely free, no API key, no registration
    - 10,000 requests per day, hourly/daily resolution
    - 30-day historical weather via past_days parameter
    - 16-day forecast via forecast_days parameter
    - Returns: precipitation_sum, temperature_2m_max/min, wind_speed, humidity
    - Timezone-aware: pass timezone=Asia/Kolkata for India time

    RAINFALL DEFICIT CALCULATION:
    Normal kharif monthly rainfall (Jun-Sep) per IMD = ~120mm/month
    Deficit = (normal - actual) / normal × 100%
    > 40% deficit = drought conditions, crop failure risk

    Args:
        district: Indian district name (coordinates looked up internally)

    Returns:
        Dict with 30-day rainfall, temperature, deficit %, forecast,
        and heat stress flag.
    """
    DISTRICT_COORDS = {
        "Vidarbha":(20.56,78.96), "Marathwada":(19.88,75.33),
        "Nashik":(19.99,73.79), "Guntur":(16.30,80.44),
        "Krishna":(16.52,80.52), "Warangal":(17.97,79.59),
        "Nalgonda":(17.05,79.27), "Medak":(18.04,78.26),
        "Raichur":(16.20,77.36), "Bellary":(15.15,76.93),
        "Bidar":(17.91,77.52), "Kurnool":(15.83,78.05),
        "Chittoor":(13.22,79.10), "Prakasam":(15.35,79.62),
        "Nandurbar":(21.37,74.23), "Yavatmal":(20.39,78.12),
        "Osmanabad":(18.18,76.04), "Latur":(18.40,76.56),
        "Jalna":(19.84,75.88), "Aurangabad":(19.88,75.32),
        "Nalgonda":(17.05,79.27),
    }
    lat, lon = DISTRICT_COORDS.get(district, (20.0, 78.0))

    try:
        r = requests.get(
            "https://api.open-meteo.com/v1/forecast",
            params={
                "latitude": lat, "longitude": lon,
                "daily": ["precipitation_sum", "temperature_2m_max",
                          "temperature_2m_min", "wind_speed_10m_max"],
                "past_days": 30, "forecast_days": 7,
                "timezone": "Asia/Kolkata",
            },
            timeout=12
        )
        if r.status_code != 200:
            return {"error": f"Open-Meteo API returned {r.status_code}"}

        daily = r.json()["daily"]
        rain_30d    = [x for x in daily["precipitation_sum"][:30] if x is not None]
        temp_max_30d= [x for x in daily["temperature_2m_max"][:30] if x is not None]
        forecast    = [x for x in daily["precipitation_sum"][30:] if x is not None]

        total_rain  = round(sum(rain_30d), 1)
        avg_max_temp= round(sum(temp_max_30d)/len(temp_max_30d), 1) if temp_max_30d else 0
        IMD_NORMAL  = 120.0  # mm per 30 days kharif normal
        deficit_pct = max(0, round((IMD_NORMAL - total_rain) / IMD_NORMAL * 100, 1))
        rain_7d     = round(sum(forecast[:7]), 1)

        risk_level = ("CRITICAL" if deficit_pct > 40 else
                      "HIGH"     if deficit_pct > 20 else
                      "MODERATE" if deficit_pct > 0  else "LOW")
        heat_stress = avg_max_temp > 38

        return {
            "district": district,
            "coordinates": {"lat": lat, "lon": lon},
            "source": "Open-Meteo (live, free, keyless) + IMD model data",
            "rainfall_last_30d_mm": total_rain,
            "imd_normal_30d_mm": IMD_NORMAL,
            "rainfall_deficit_pct": deficit_pct,
            "avg_max_temperature_c": avg_max_temp,
            "heat_stress_flag": heat_stress,
            "forecast_7d_rain_mm": rain_7d,
            "climate_risk_level": risk_level,
            "interpretation": {
                "CRITICAL": f"{deficit_pct:.0f}% deficit — drought conditions, activate contingency",
                "HIGH":     f"{deficit_pct:.0f}% deficit — significant dry spell",
                "MODERATE": f"{deficit_pct:.0f}% below normal — monitor",
                "LOW":      "Rainfall at or above normal — crops OK",
            }.get(risk_level, ""),
            "heat_note": f"⚠️ Heat stress detected: {avg_max_temp}°C avg max" if heat_stress else "",
        }
    except Exception as e:
        return {"error": str(e), "note": "Open-Meteo unavailable — check network connection"}

# ══════════════════════════════════════════════════════════════════════════
# TOOL 6: log_alert — SQLite write + Supabase cloud sync
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def log_alert(
    district: str,
    risk_level: str,
    alert_type: str,
    details: str,
    session_id: Optional[str] = None,
) -> dict:
    """Log a food security or public health alert to the database.

    TWO-LAYER ARCHITECTURE:
    Layer 1 (SQLite): Write alert to local SQLite alert_log table. Always works.
    Layer 2 (Supabase): Sync the same alert to cloud Postgres in real-time.
    This demonstrates the production pattern: local write + cloud sync.

    HOW SUPABASE WORKS IN PRODUCTION:
    - Each district alert officer has the MCP server running locally
    - Alerts written to local SQLite immediately (fast, offline-safe)
    - Same alert synced to Supabase cloud (shared state across offices)
    - State-level coordinator queries Supabase to see all district alerts
    - Supabase real-time: subscribe to table changes for live dashboard

    HOW TO SET UP SUPABASE (free):
    1. Go to https://supabase.com → Sign up
    2. New Project → give it a name
    3. Go to Settings → API
    4. Copy: Project URL → SUPABASE_URL in .env
             anon/public key → SUPABASE_KEY in .env
    5. Go to Table Editor → New Table: alert_log
       Columns: id (int8, primary), district (text), risk_level (text),
                alert_type (text), details (text), created_at (timestamptz)
    6. pip install supabase

    Args:
        district: District where the alert was generated
        risk_level: CRITICAL / HIGH / MODERATE / LOW
        alert_type: Category (e.g. 'FOOD_SECURITY', 'GROUNDWATER', 'DRUG_SAFETY')
        details: Free text description of the alert
        session_id: Optional session identifier for tracing

    Returns:
        Dict confirming local SQLite write and Supabase sync status.
    """
    import uuid
    sid = session_id or str(uuid.uuid4())[:12]
    alert_record = {
        "session_id": sid,
        "district": district,
        "risk_level": risk_level,
        "alert_type": alert_type,
        "details": details[:500],
        "created_at": datetime.now().isoformat(),
    }
    result = {"alert_id": sid, "district": district, "risk_level": risk_level}

    # ── Layer 1: SQLite write ─────────────────────────────────────────────
    try:
        with get_sqlite() as conn:
            conn.execute(
                """INSERT INTO alert_log
                   (session_id, district, alert_type, risk_level, details, created_at)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (sid, district, alert_type, risk_level, details[:500],
                 datetime.now().isoformat())
            )
            conn.commit()
        result["sqlite_write"] = "SUCCESS — alert saved to local SQLite"
    except Exception as e:
        result["sqlite_write"] = f"FAILED: {e}"

    # ── Layer 2: Supabase cloud sync ──────────────────────────────────────
    # HOW IT WORKS:
    #   supabase.table("alert_log").insert({...}).execute()
    #   This is a REST API call to your Supabase project.
    #   The data goes into a PostgreSQL table hosted on Supabase's cloud.
    #   Other clients (dashboards, mobile apps, other offices) can then:
    #   supabase.table("alert_log").select("*").eq("risk_level","CRITICAL").execute()
    #   Or subscribe to real-time changes:
    #   supabase.channel("alerts").on_postgres_changes(event="INSERT", ...).subscribe()
    sb = get_supabase()
    if sb:
        try:
            sb.table("alert_log").insert(alert_record).execute()
            result["supabase_sync"] = {
                "status": "SUCCESS — alert synced to Supabase cloud Postgres",
                "table": "alert_log",
                "url": SUPABASE_URL.replace("https://", "").split(".")[0] + ".supabase.co",
            }
        except Exception as e:
            result["supabase_sync"] = {"status": f"FAILED: {e}",
                                        "note": "SQLite write above succeeded"}
    else:
        result["supabase_sync"] = {
            "status": "NOT CONFIGURED — add SUPABASE_URL + SUPABASE_KEY to .env",
            "setup": "supabase.com → new project (free) → Settings → API keys"
        }

    # Optional: PostgreSQL write
    pg = get_postgres()
    if pg:
        try:
            cur = pg.cursor()
            cur.execute(
                """INSERT INTO alert_log (session_id,district,alert_type,risk_level,details,created_at)
                   VALUES (%s,%s,%s,%s,%s,%s)""",
                (sid, district, alert_type, risk_level, details[:500], datetime.now())
            )
            pg.commit()
            pg.close()
            result["postgres_write"] = "SUCCESS"
        except Exception as e:
            result["postgres_write"] = f"FAILED: {e}"

    return result

# ══════════════════════════════════════════════════════════════════════════
# RESOURCES — read-only reference data
# ══════════════════════════════════════════════════════════════════════════
@mcp.resource("india://districts")
def list_all_districts() -> str:
    """List all Indian districts available across all datasets."""
    with get_sqlite() as conn:
        ndvi   = [r[0] for r in conn.execute("SELECT DISTINCT district FROM ndvi_readings").fetchall()]
        cgwb   = [r[0] for r in conn.execute("SELECT DISTINCT district FROM groundwater_stations LIMIT 50").fetchall()]
        mandi  = [r[0] for r in conn.execute("SELECT DISTINCT district FROM mandi_prices").fetchall()]
    return json.dumps({
        "ndvi_districts": sorted(ndvi),
        "groundwater_districts_sample": sorted(cgwb[:20]),
        "mandi_districts": sorted(mandi),
        "tip": "Call get_groundwater(district) with any district from groundwater_districts"
    })

@mcp.resource("india://bis-limits")
def get_bis_limits() -> str:
    """BIS (Bureau of Indian Standards) safe limits for drinking water quality."""
    return json.dumps({
        "source": "BIS IS 10500:2012 — Indian Standard Drinking Water Specification",
        "parameters": {
            "fluoride_mgl":  {"limit": 1.5,  "effect_if_exceeded": "dental/skeletal fluorosis"},
            "nitrate_mgl":   {"limit": 45.0, "effect_if_exceeded": "methemoglobinemia in infants"},
            "arsenic_mgl":   {"limit": 0.01, "effect_if_exceeded": "arsenicosis, cancer"},
            "uranium_mgl":   {"limit": 0.03, "effect_if_exceeded": "kidney damage"},
            "iron_mgl":      {"limit": 0.3,  "effect_if_exceeded": "staining, taste"},
            "tds_mgl":       {"limit": 2000, "effect_if_exceeded": "taste, laxative effect"},
            "ph":            {"limit": "6.5-8.5", "effect_if_exceeded": "corrosion/scaling"},
        },
        "note": "Desirable limits are lower. 'Permissible in absence of alternate source' limits are higher."
    })

@mcp.resource("india://api-setup-guide")
def get_api_setup_guide() -> str:
    """Step-by-step guide to set up all API keys and database connections."""
    return json.dumps({
        "zero_setup_required": {
            "openFDA": "keyless — works immediately",
            "open_meteo": "keyless — works immediately",
            "sqlite": "bundled — works immediately",
        },
        "free_accounts_needed": {
            "data_gov_in": {
                "url": "https://data.gov.in",
                "steps": ["Go to data.gov.in", "Click Register", "Verify email",
                          "Go to My Account → API Key", "Add to .env: DATA_GOV_IN_KEY=..."],
                "gives_access_to": "80,000+ India govt datasets including CGWB, Agmarknet"
            },
            "supabase": {
                "url": "https://supabase.com",
                "steps": ["Sign up free", "New Project → name it",
                          "Settings → API → copy URL and anon key",
                          "Add to .env: SUPABASE_URL=... SUPABASE_KEY=...",
                          "Create alert_log table in Table Editor"],
                "gives_access_to": "Cloud Postgres + real-time subscriptions"
            },
            "nasa_earthdata": {
                "url": "https://urs.earthdata.nasa.gov",
                "steps": ["Register free", "Create ~/.netrc file",
                          "pip install earthaccess",
                          "Add to .env: NASA_EARTHDATA_USER=... NASA_EARTHDATA_PASS=..."],
                "gives_access_to": "Real MODIS NDVI satellite data"
            }
        },
        "optional_local_install": {
            "postgresql": {
                "install": "postgresql.org/download",
                "python": "pip install psycopg2-binary",
                "env": "DATABASE_URL=postgresql://user:pass@localhost:5432/india_data"
            }
        }
    })

# ══════════════════════════════════════════════════════════════════════════
# PROMPT — reusable District Collector briefing template
# ══════════════════════════════════════════════════════════════════════════
@mcp.prompt()
def district_collector_briefing(
    district: str,
    focus: str = "all",
) -> str:
    """Generate a comprehensive District Collector briefing using all MCP tools.

    Args:
        district: The district to brief on
        focus: 'all', 'agriculture', 'health', or 'water'
    """
    tool_calls = []
    if focus in ("all", "health"):
        tool_calls.append(f"1. Call query_drug_safety('Cough Syrup') — check for active drug alerts in {district}")
    if focus in ("all", "water"):
        tool_calls.append(f"2. Call get_groundwater('{district}') — assess drinking water safety")
    if focus in ("all", "agriculture"):
        tool_calls.append(f"3. Call get_crop_ndvi('{district}') — check satellite crop health")
        tool_calls.append(f"4. Call get_mandi_prices('{district}') — check price shocks in markets")
        tool_calls.append(f"5. Call get_weather_risk('{district}') — assess rainfall and heat stress")
    tool_calls.append(f"6. Call log_alert('{district}', risk_level, 'BRIEFING', summary) — save to database")

    return f"""You are the AI advisor to the District Collector of {district}.
Your task is to produce a comprehensive situation report.

STEP-BY-STEP — call each tool in order:
{chr(10).join(tool_calls)}

After all tool calls, produce a DISTRICT COLLECTOR SITUATION REPORT:

━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
DISTRICT COLLECTOR SITUATION REPORT — {district.upper()}
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Date: {{today}}
Overall Risk: [CRITICAL / HIGH / MODERATE / LOW]

EXECUTIVE SUMMARY (2 sentences):

SECTION 1 — FOOD & AGRICULTURE
  Crop Status (NDVI): ...
  Rainfall Status:    ...
  Mandi Prices:       ...
  Immediate Action:   ...

SECTION 2 — DRINKING WATER
  Primary Concern:    ...
  % Stations Affected: ...
  Recommended Action: ...

SECTION 3 — DRUG SAFETY
  Active Alerts:      ...
  Critical Items:     ...

RECOMMENDED IMMEDIATE ACTIONS (next 48 hours):
  1. ...
  2. ...

RELEVANT SCHEMES TO ACTIVATE:
  [PMFBY crop insurance / NFSA food security / Jal Jeevan Mission / etc.]

⚠️ DISCLAIMER: AI-generated decision support.
Confirm with department heads before enforcement action.
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━"""

# ══════════════════════════════════════════════════════════════════════════
# ENTRYPOINT
# ══════════════════════════════════════════════════════════════════════════
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="D26 India MCP Server — Deep Build")
    p.add_argument("--transport", choices=["stdio","http","sse"],
                   default="stdio")
    p.add_argument("--port", type=int, default=6278)
    args = p.parse_args()

    print(f"  Transport: {args.transport}", file=sys.stderr)
    print(f"  Tools: 6 | Resources: 3 | Prompts: 1", file=sys.stderr)

    if args.transport == "stdio":
        # stdio: host/port not needed — Claude Desktop spawns the process
        print("  Waiting for Claude Desktop / MCP Inspector connection...", file=sys.stderr)
        mcp.run(transport="stdio")
    else:
        # HTTP/SSE: host and port must be set at FastMCP() construction time.
        # FastMCP.run() does NOT accept host= or port= — they are __init__ params.
        # We reconstruct mcp with the correct host/port before calling run().
        # Transport name is "http" (not "streamable-http") in current FastMCP SDK.
        print(f"  HTTP server at: http://localhost:{args.port}/mcp", file=sys.stderr)
        print(f"  Inspector:      npx @modelcontextprotocol/inspector http://localhost:{args.port}/mcp", file=sys.stderr)
        print(f"  Test:           curl http://localhost:{args.port}/mcp", file=sys.stderr)

        # FIX: FastMCP.run() does NOT accept host= or port= parameters.
        # host and port must be set via mcp.settings before calling run().
        # Confirmed correct pattern for mcp.server.fastmcp (official SDK v1.9+):
        #   mcp.settings.host = "127.0.0.1"
        #   mcp.settings.port = args.port
        #   mcp.run(transport="streamable-http")   ← no host/port in run()
        mcp.settings.host = "127.0.0.1"
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")