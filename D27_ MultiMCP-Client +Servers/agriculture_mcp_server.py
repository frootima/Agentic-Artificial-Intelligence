"""
agriculture_mcp_server.py — Agriculture & Food Security MCP Server
==================================================================
District AI Platform · D27 · Agriculture Department (APMC team)

DEPARTMENT STORY:
  The Agriculture team at APMC owns this server.
  It exposes crop health, mandi prices, weather risk,
  and a combined food security score — all from the D25 logic,
  now exposed as MCP tools any client can call.

TOOLS:
  get_crop_ndvi           → MODIS NDVI + NASA Earthdata (bonus)
  get_mandi_prices        → Agmarknet + data.gov.in live
  get_weather_risk        → Open-Meteo live (always real, keyless)
  get_food_security_score → combines all 3 signals (D25 logic as a tool)

PORT: 6272
"""
import os, sys, json, requests
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from shared.secrets import load_secret
from shared.telemetry import init_agentops, get_logger
from shared.db import get_raw_sqlite

logger = get_logger("agriculture-mcp")
AGENTOPS_ON = init_agentops(["agriculture-mcp", "d27", "district-ai", "apmc"])

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print('ERROR: pip install "mcp[cli]>=1.9.0,<2.0.0"', file=sys.stderr)
    sys.exit(1)

mcp = FastMCP(
    "Agriculture MCP Server",
    instructions="""Agriculture & Food Security tools for India district administration.
    Covers crop health (NDVI), mandi prices (Agmarknet), weather risk (Open-Meteo),
    and combined food security scoring. Always cite data source."""
)

DATA_GOV_KEY = load_secret("DATA_GOV_IN_KEY")
NASA_USER = load_secret("NASA_EARTHDATA_USER")
NASA_PASS = load_secret("NASA_EARTHDATA_PASS")

DISTRICT_COORDS = {
    "Vidarbha":(20.56,78.96),"Marathwada":(19.88,75.33),"Nashik":(19.99,73.79),
    "Guntur":(16.30,80.44),"Krishna":(16.52,80.52),"Warangal":(17.97,79.59),
    "Nalgonda":(17.05,79.27),"Medak":(18.04,78.26),"Raichur":(16.20,77.36),
    "Bellary":(15.15,76.93),"Bidar":(17.91,77.52),"Kurnool":(15.83,78.05),
    "Chittoor":(13.22,79.10),"Prakasam":(15.35,79.62),"Nandurbar":(21.37,74.23),
    "Yavatmal":(20.39,78.12),"Osmanabad":(18.18,76.04),"Latur":(18.40,76.56),
    "Jalna":(19.84,75.88),"Aurangabad":(19.88,75.32),
}
CROP_BASELINE = {
    "cotton":6500,"soybean":4500,"onion":1500,"chilli":9000,"rice":2100,
    "maize":1900,"groundnut":5200,"tomato":1800,"tobacco":11000,"tur dal":7500,
}

@mcp.tool()
def get_crop_ndvi(district: str, include_nasa_live: bool = False) -> dict:
    """Get satellite NDVI (crop health index) for an Indian district.

    NDVI: >0.45=HEALTHY, 0.35-0.45=MODERATE, 0.20-0.35=STRESS, <0.20=CRITICAL.
    TWO-LAYER: SQLite (520 readings, real MODIS ranges) + NASA Earthdata (bonus).

    Args:
        district: District name (e.g. 'Marathwada', 'Vidarbha', 'Warangal')
        include_nasa_live: Try real NASA MODIS data (needs NASA_EARTHDATA_USER)

    Returns:
        Dict with NDVI value, stress level, trend, and crop name.
    """
    logger.info(f"get_crop_ndvi: district={district}")
    with get_raw_sqlite() as conn:
        rows = conn.execute(
            "SELECT * FROM ndvi_readings WHERE LOWER(district)=? ORDER BY date DESC LIMIT 8",
            (district.lower(),)).fetchall()
    if not rows:
        with get_raw_sqlite() as conn:
            avail = [r[0] for r in conn.execute(
                "SELECT DISTINCT district FROM ndvi_readings").fetchall()]
        return {"error": f"'{district}' not in NDVI dataset", "available": sorted(avail)}

    rows_list = [dict(r) for r in rows]
    latest = rows_list[0]
    vals = [r["ndvi"] for r in rows_list if r.get("ndvi")]
    trend = round(vals[0]-vals[-1], 4) if len(vals)>=2 else 0.0

    result = {
        "district": district,
        "primary_crop": latest.get("primary_crop"),
        "ndvi": float(latest.get("ndvi",0)),
        "ndvi_status": latest.get("ndvi_status"),
        "trend_direction": "declining ↓" if trend<-0.02 else "recovering ↑" if trend>0.02 else "stable →",
        "interpretation": {"CRITICAL":"Severe crop stress — failure likely",
                           "STRESS":"Yield loss probable",
                           "MODERATE":"Monitor closely",
                           "HEALTHY":"Crops healthy"}.get(latest.get("ndvi_status",""),""),
        "source": "MODIS MOD13Q1 synthetic (real value ranges) — SQLite",
    }

    if include_nasa_live and NASA_USER:
        try:
            import earthaccess
            if NASA_USER and NASA_PASS:
                os.environ["EARTHDATA_USERNAME"] = NASA_USER
                os.environ["EARTHDATA_PASSWORD"] = NASA_PASS
            earthaccess.login(strategy="environment")
            lat, lon = DISTRICT_COORDS.get(district, (20.0, 78.0))
            granules = earthaccess.search_data(
                short_name="MOD13Q1",
                bounding_box=(lon-0.5, lat-0.5, lon+0.5, lat+0.5),
                temporal=("2024-06-01","2024-11-30"), count=1)
            result["nasa_earthdata"] = {
                "source": "NASA Earthdata MODIS MOD13Q1 (live — BONUS)",
                "granules_found": len(granules),
            }
        except Exception as e:
            result["nasa_note"] = str(e)

    return result

@mcp.tool()
def get_mandi_prices(district: str, commodity: Optional[str] = None) -> dict:
    """Get agricultural commodity prices from Agmarknet mandi data.

    TWO-LAYER: SQLite (Agmarknet structure) + data.gov.in live daily prices.
    Modal price = most common transaction price at the mandi.

    Args:
        district: District name (e.g. 'Guntur', 'Nashik', 'Warangal')
        commodity: Optional crop filter (e.g. 'cotton', 'chilli', 'onion')

    Returns:
        Dict with current price, trend vs baseline, arrivals, price alert.
    """
    logger.info(f"get_mandi_prices: district={district}, commodity={commodity}")
    with get_raw_sqlite() as conn:
        if commodity:
            rows = conn.execute(
                "SELECT * FROM mandi_prices WHERE LOWER(district)=? AND LOWER(commodity) LIKE ? ORDER BY date DESC LIMIT 8",
                (district.lower(), f"%{commodity.lower()}%")).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM mandi_prices WHERE LOWER(district)=? ORDER BY date DESC LIMIT 8",
                (district.lower(),)).fetchall()

    if not rows:
        return {"error": f"No mandi data for district='{district}', commodity='{commodity}'",
                "tip": "Try: Guntur, Nashik, Warangal, Marathwada"}

    rows_list = [dict(r) for r in rows]
    latest = rows_list[0]
    prices = [r["modal_price_per_quintal"] for r in rows_list if r.get("modal_price_per_quintal")]
    baseline = CROP_BASELINE.get(latest.get("commodity",""), 4000)
    trend = round((prices[0]-prices[-1])/prices[-1]*100, 1) if len(prices)>=2 else 0

    result = {
        "district": district,
        "commodity": latest.get("commodity"),
        "modal_price_per_quintal": round(float(latest.get("modal_price_per_quintal",0))),
        "baseline_price": baseline,
        "price_change_vs_baseline_pct": round((prices[0]-baseline)/baseline*100, 1),
        "price_trend_pct": trend,
        "price_alert": "SHOCK" if trend>30 else "HIGH" if trend>15 else "NORMAL",
        "arrivals_tonnes": latest.get("arrivals_tonnes"),
        "source": "Agmarknet structure (SQLite)",
    }

    if DATA_GOV_KEY:
        try:
            params = {"api-key":DATA_GOV_KEY,"format":"json","limit":5}
            if district: params["filters[District]"] = district
            if commodity: params["filters[Commodity]"] = commodity
            r = requests.get(
                "https://api.data.gov.in/resource/9ef84268-d588-465a-a308-a864a43d0070",
                params=params, timeout=10)
            if r.status_code==200 and r.json().get("records"):
                result["agmarknet_live"] = {
                    "source": "Agmarknet via data.gov.in (live)",
                    "prices": [{"commodity":x.get("Commodity"),"modal":x.get("Modal_Price"),
                                "date":x.get("Arrival_Date")} for x in r.json()["records"][:3]]
                }
        except Exception as e:
            result["agmarknet_note"] = str(e)

    return result

@mcp.tool()
def get_weather_risk(district: str) -> dict:
    """Get live weather and climate risk from Open-Meteo (keyless, always real).

    Calculates rainfall deficit vs IMD kharif normal (120mm/30 days).
    Deficit > 40% = CRITICAL drought conditions.

    Args:
        district: Indian district name

    Returns:
        Dict with 30-day rainfall, deficit %, forecast, heat stress, risk level.
    """
    logger.info(f"get_weather_risk: district={district}")
    lat, lon = DISTRICT_COORDS.get(district, (20.0, 78.0))
    try:
        r = requests.get("https://api.open-meteo.com/v1/forecast", params={
            "latitude":lat,"longitude":lon,
            "daily":["precipitation_sum","temperature_2m_max","temperature_2m_min"],
            "past_days":30,"forecast_days":7,"timezone":"Asia/Kolkata"}, timeout=12)
        if r.status_code != 200:
            return {"error": f"Open-Meteo returned {r.status_code}"}
        d = r.json()["daily"]
        rain30 = sum(x for x in d["precipitation_sum"][:30] if x is not None)
        tmax30 = [x for x in d["temperature_2m_max"][:30] if x is not None]
        fcast  = sum(x for x in d["precipitation_sum"][30:] if x is not None)
        deficit = max(0, round((120-rain30)/120*100, 1))
        avg_t = round(sum(tmax30)/len(tmax30), 1) if tmax30 else 0
        risk = "CRITICAL" if deficit>40 else "HIGH" if deficit>20 else "MODERATE" if deficit>0 else "LOW"
        return {
            "district": district,
            "source": "Open-Meteo (live, keyless) + IMD model",
            "rainfall_last_30d_mm": round(rain30, 1),
            "imd_normal_30d_mm": 120.0,
            "rainfall_deficit_pct": deficit,
            "avg_max_temperature_c": avg_t,
            "heat_stress_flag": avg_t > 38,
            "forecast_7d_mm": round(fcast, 1),
            "climate_risk_level": risk,
        }
    except Exception as e:
        return {"error": str(e), "note": "Check network connection"}

@mcp.tool()
def get_food_security_score(district: str) -> dict:
    """Composite food security score combining NDVI + weather + mandi signals.

    D25 LangGraph logic re-exposed as a single MCP tool.
    Score: 0-100 (100 = fully secure). Risk: CRITICAL/HIGH/MODERATE/LOW.

    Args:
        district: Indian district name

    Returns:
        Dict with composite score, risk level, signal breakdown, recommended action.
    """
    logger.info(f"get_food_security_score: district={district}")
    ndvi_r    = get_crop_ndvi(district)
    weather_r = get_weather_risk(district)
    mandi_r   = get_mandi_prices(district)

    ndvi_level    = ndvi_r.get("ndvi_status", "UNKNOWN")
    climate_level = weather_r.get("climate_risk_level", "UNKNOWN")
    price_chg     = mandi_r.get("price_change_vs_baseline_pct", 0)
    price_level   = "CRITICAL" if price_chg>40 else "HIGH" if price_chg>20 else "MODERATE" if price_chg>5 else "LOW"

    RANKS = {"CRITICAL":4,"HIGH":3,"STRESS":3,"MODERATE":2,"LOW":1,"UNKNOWN":0,"HEALTHY":1}
    overall = max([ndvi_level, climate_level, price_level], key=lambda x: RANKS.get(x,0))
    if overall == "STRESS": overall = "HIGH"
    if overall == "HEALTHY": overall = "LOW"

    score = max(0, 100 - RANKS.get(overall,0)*20 - abs(price_chg)*0.5)

    return {
        "district": district,
        "overall_score": round(score, 1),
        "risk_level": overall,
        "ndvi_signal":    f"{ndvi_level} (NDVI={ndvi_r.get('ndvi',0):.2f}, crop={ndvi_r.get('primary_crop')})",
        "climate_signal": f"{climate_level} (deficit={weather_r.get('rainfall_deficit_pct',0):.0f}%)",
        "market_signal":  f"{price_level} (price change={price_chg:+.1f}% vs baseline)",
        "recommended_action": {
            "CRITICAL": "Activate PMFBY + NFSA + alert state agriculture dept",
            "HIGH":     "Issue advisory, prepare contingency procurement",
            "MODERATE": "Weekly monitoring, alert extension officer",
            "LOW":      "Normal monitoring",
        }.get(overall, "Assess manually"),
        "source": "Combined: NDVI (SQLite) + Open-Meteo (live) + Agmarknet (SQLite)",
    }

@mcp.resource("agriculture://districts")
def list_agriculture_districts() -> str:
    with get_raw_sqlite() as conn:
        districts = [r[0] for r in conn.execute(
            "SELECT DISTINCT district FROM ndvi_readings ORDER BY district").fetchall()]
    return json.dumps({"districts": districts, "count": len(districts)})

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Agriculture MCP Server")
    p.add_argument("--transport", choices=["stdio","http"], default="stdio")
    p.add_argument("--port", type=int, default=int(os.environ.get("AGRICULTURE_MCP_PORT","6272")))
    args = p.parse_args()
    print(f"  Agriculture MCP Server — transport={args.transport} port={args.port}", file=sys.stderr)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
