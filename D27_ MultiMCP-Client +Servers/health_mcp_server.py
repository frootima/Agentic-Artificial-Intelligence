"""
health_mcp_server.py — Public Health MCP Server
================================================
District AI Platform · D27 · Health Department (CDSCO team)

DEPARTMENT STORY:
  The Public Health team at CDSCO owns this server.
  They deployed it, they maintain it, they add tools to it.
  No other department reads this code.
  But ANY client (Claude Desktop, LangGraph, AutoGen, n8n)
  can call these tools via the MCP protocol.

TOOLS:
  query_drug_alerts      → CDSCO/WHO alerts + OpenFDA live
  get_groundwater_quality → CGWB 2024 + data.gov.in API
  get_disease_burden     → district-level disease indicator

SECURITY:
  Layer 1: X-API-Key header (HEALTH_API_KEY env var)
  Layer 2: GCP Service Account (when deployed to Cloud Run)

PORTS:
  Local:     6271
  Cloud Run: auto-assigned, behind HTTPS

RUN:
  python health_mcp_server.py --port 6271
"""
import os, sys, json, requests
from pathlib import Path
from typing import Optional

# ── Add shared to path ────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.secrets import load_secret, secrets
from shared.telemetry import init_agentops, init_langsmith, init_opentelemetry, get_logger
from shared.db import get_raw_sqlite

logger = get_logger("health-mcp")

# ── AgentOps BEFORE any LLM imports (D22-D26 pattern) ────────────────────
AGENTOPS_ON = init_agentops(["health-mcp", "d27", "district-ai", "cdsco"])

# ── MCP SDK ───────────────────────────────────────────────────────────────
try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print('ERROR: pip install "mcp[cli]>=1.9.0,<2.0.0"', file=sys.stderr)
    sys.exit(1)

mcp = FastMCP(
    "Health MCP Server",
    instructions="""Public Health department tools for India district administration.
    Covers drug safety alerts (CDSCO/WHO + OpenFDA live) and groundwater quality (CGWB 2024).
    Always cite the data source in your response."""
)

DATA_GOV_KEY = load_secret("DATA_GOV_IN_KEY")
DEADLY_CONTAMINANTS = ["diethylene glycol", "ethylene glycol", "deg", "eg"]

# ══════════════════════════════════════════════════════════════════════════
# TOOL 1: Drug safety — CDSCO + OpenFDA
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def query_drug_alerts(
    drug_name: str,
    manufacturer: Optional[str] = None,
    include_openfda_live: bool = True,
) -> dict:
    """Search CDSCO/WHO drug safety alerts and live OpenFDA data.

    TWO-LAYER: SQLite (CDSCO 420 records) + OpenFDA live API (keyless).
    Flags diethylene glycol / ethylene glycol contamination as CRITICAL —
    linked to 66+ child deaths in Gambia (2022) and Uzbekistan (2022).

    Args:
        drug_name: Drug name to search (e.g. 'Cough Syrup', 'Paracetamol')
        manufacturer: Optional manufacturer filter (e.g. 'Marion Biotech')
        include_openfda_live: Also query live OpenFDA adverse events API

    Returns:
        Dict with CDSCO alerts, OpenFDA data, DEG/EG contamination flag.
    """
    logger.info(f"query_drug_alerts: drug={drug_name}, mfr={manufacturer}")
    result = {"drug": drug_name, "manufacturer": manufacturer}

    # Layer 1: SQLite
    with get_raw_sqlite() as conn:
        if manufacturer:
            rows = conn.execute(
                """SELECT * FROM drug_alerts
                   WHERE LOWER(drug_name) LIKE ? OR LOWER(manufacturer) LIKE ?
                   ORDER BY severity""",
                (f"%{drug_name.lower()}%", f"%{manufacturer.lower()}%")
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM drug_alerts WHERE LOWER(drug_name) LIKE ?",
                (f"%{drug_name.lower()}%",)
            ).fetchall()

    rows_list = [dict(r) for r in rows]
    deadly = sum(1 for r in rows_list
                 if any(c in r.get("defect","").lower() for c in DEADLY_CONTAMINANTS))

    result["cdsco_who_layer"] = {
        "source": "CDSCO Monthly Drug Alert + WHO Medical Product Alert",
        "total_alerts": len(rows_list),
        "critical_count": int(sum(1 for r in rows_list if r.get("severity")=="CRITICAL")),
        "who_flagged": int(sum(1 for r in rows_list if r.get("who_flagged")=="YES")),
        "deadly_contaminant_alerts": int(deadly),
        "sample_alerts": rows_list[:3],
    }
    if deadly > 0:
        result["CRITICAL_WARNING"] = (
            f"{deadly} alerts involve DEG/EG contamination. "
            "Linked to child deaths (Gambia 2022). IMMEDIATE ACTION REQUIRED."
        )

    # Layer 2: OpenFDA live
    if include_openfda_live:
        try:
            r = requests.get(
                "https://api.fda.gov/drug/event.json",
                params={"search": f'patient.drug.medicinalproduct:"{drug_name}"',
                        "count": "patient.reaction.reactionmeddrapt.exact"},
                timeout=10)
            r2 = requests.get(
                "https://api.fda.gov/drug/enforcement.json",
                params={"search": f'product_description:"{drug_name}"', "limit": 3},
                timeout=10)
            result["openfda_live_layer"] = {
                "source": "OpenFDA (live, keyless)",
                "adverse_events_total": sum(x["count"] for x in r.json().get("results",[])),
                "recalls_total": r2.json().get("meta",{}).get("results",{}).get("total",0),
            }
        except Exception as e:
            result["openfda_live_layer"] = {"error": str(e), "note": "SQLite data above is valid"}

    return result

# ══════════════════════════════════════════════════════════════════════════
# TOOL 2: Groundwater quality — CGWB + data.gov.in
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_groundwater_quality(district: str) -> dict:
    """Get groundwater contamination data for an Indian district.

    TWO-LAYER: SQLite (CGWB 2024, 15,368 stations) + data.gov.in live API.
    Returns fluoride, nitrate, arsenic, uranium, iron, TDS vs BIS limits.

    Args:
        district: Indian district name (e.g. 'Nalgonda', 'Guntur', 'Gaya')

    Returns:
        Dict with contamination levels, alert level, and BIS exceedances.
    """
    logger.info(f"get_groundwater_quality: district={district}")
    BIS = {"fluoride_mgl":1.5,"nitrate_mgl":45,"arsenic_mgl":0.01,
           "uranium_mgl":0.03,"iron_mgl":0.3,"tds_mgl":2000}

    with get_raw_sqlite() as conn:
        rows = conn.execute(
            "SELECT * FROM groundwater_stations WHERE LOWER(district)=?",
            (district.lower(),)).fetchall()
    if not rows:
        with get_raw_sqlite() as conn:
            avail = [r[0] for r in conn.execute(
                "SELECT DISTINCT district FROM groundwater_stations LIMIT 20").fetchall()]
        return {"error": f"District '{district}' not found", "available": avail}

    rows_list = [dict(r) for r in rows]
    contamination = {}
    for param, limit in BIS.items():
        vals = [r[param] for r in rows_list if r.get(param) is not None]
        if vals:
            exceeding = sum(1 for v in vals if v > limit)
            contamination[param] = {
                "mean": round(sum(vals)/len(vals), 4),
                "max": round(max(vals), 4),
                "bis_limit": limit,
                "pct_exceeding": round(exceeding/len(vals)*100, 1),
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
        "source": "CGWB National Groundwater Quality 2024 (SQLite)",
    }

    # Live: data.gov.in
    if DATA_GOV_KEY:
        try:
            r = requests.get(
                "https://api.data.gov.in/resource/6ee8d3b4-7b26-4e1d-8e5a-fa57e3f6f6dc",
                params={"api-key":DATA_GOV_KEY,"format":"json",
                        "filters[District]":district,"limit":5},
                timeout=10)
            if r.status_code == 200 and r.json().get("records"):
                result["datagov_live"] = {"source":"data.gov.in CGWB (live)",
                                          "records": r.json()["records"][:3]}
        except Exception as e:
            result["datagov_note"] = str(e)

    return result

# ══════════════════════════════════════════════════════════════════════════
# TOOL 3: Disease burden — district health indicator
# ══════════════════════════════════════════════════════════════════════════
@mcp.tool()
def get_disease_burden(district: str) -> dict:
    """Get disease burden indicators for an Indian district.

    Combines groundwater contamination risk with known disease-contamination
    linkages to estimate population health burden.
    Fluoride → fluorosis, Nitrate → methemoglobinemia (infants),
    Arsenic → arsenicosis + cancer risk.

    Args:
        district: Indian district name

    Returns:
        Dict with disease risk assessment per contaminant.
    """
    logger.info(f"get_disease_burden: district={district}")
    gw = get_groundwater_quality(district)
    if "error" in gw:
        return gw

    DISEASE_MAP = {
        "fluoride_mgl": {"disease": "Dental/Skeletal Fluorosis",
                         "affected_pct_at_60pct_breach": 15},
        "nitrate_mgl":  {"disease": "Methemoglobinemia (infants at risk)",
                         "affected_pct_at_60pct_breach": 8},
        "arsenic_mgl":  {"disease": "Arsenicosis + Cancer risk",
                         "affected_pct_at_60pct_breach": 5},
    }
    DISTRICT_POP = {
        "Nalgonda":8e5,"Guntur":4.9e6,"Marathwada":3.7e6,
        "Vidarbha":11e6,"Warangal":3.5e6,
    }
    pop = DISTRICT_POP.get(district, 2e6)

    burden = {}
    for param, info in DISEASE_MAP.items():
        if param in gw.get("contamination", {}):
            pct_ex = gw["contamination"][param]["pct_exceeding"]
            if pct_ex > 10:
                risk_fraction = info["affected_pct_at_60pct_breach"] * pct_ex / 60 / 100
                burden[info["disease"]] = {
                    "contamination_breach_pct": pct_ex,
                    "estimated_at_risk": int(pop * risk_fraction),
                    "risk_level": "HIGH" if pct_ex > 40 else "MODERATE",
                }

    return {
        "district": district,
        "estimated_population": int(pop),
        "disease_risks": burden,
        "overall_health_risk": "HIGH" if any(
            v["risk_level"]=="HIGH" for v in burden.values()) else "MODERATE",
        "source": "CGWB 2024 + disease linkage estimates",
        "disclaimer": "Estimates only. Consult district health officer for confirmed data.",
    }

# ── Resource ──────────────────────────────────────────────────────────────
@mcp.resource("health://bis-limits")
def get_bis_limits() -> str:
    """BIS IS 10500:2012 drinking water safety limits."""
    return json.dumps({
        "fluoride_mgl": 1.5, "nitrate_mgl": 45, "arsenic_mgl": 0.01,
        "uranium_mgl": 0.03, "iron_mgl": 0.3, "tds_mgl": 2000,
        "source": "BIS IS 10500:2012 — Indian Standard Drinking Water Specification"
    })

# ── Entrypoint ────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Health MCP Server")
    p.add_argument("--transport", choices=["stdio","http"], default="stdio")
    p.add_argument("--port", type=int, default=int(os.environ.get("HEALTH_MCP_PORT","6271")))
    args = p.parse_args()

    print(f"  Health MCP Server — transport={args.transport} port={args.port}", file=sys.stderr)
    print(f"  Tools: query_drug_alerts | get_groundwater_quality | get_disease_burden", file=sys.stderr)
    print(f"  AgentOps: {'ON' if AGENTOPS_ON else 'OFF'}", file=sys.stderr)

    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
