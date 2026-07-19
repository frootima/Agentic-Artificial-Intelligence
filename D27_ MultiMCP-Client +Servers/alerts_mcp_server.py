"""
alerts_mcp_server.py — Alerts & Notification MCP Server
=======================================================
District AI Platform · D27 · DC Alert Office

TOOLS:
  log_alert            → SQLite + Supabase cloud sync
  get_active_alerts    → query open alerts for a district
  escalate_to_state    → mark alert as escalated to state government
  get_alert_history    → historical alerts with risk trend

SECURITY NOTE:
  log_alert and escalate_to_state are WRITE tools.
  In production they require JWT (Layer 3) in addition to API key.
  get_active_alerts and get_alert_history are READ tools — API key only.

PORT: 6273
"""
import os, sys, json, uuid
from pathlib import Path
from typing import Optional
from datetime import datetime, timedelta

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from shared.secrets import load_secret
from shared.telemetry import init_agentops, get_logger
from shared.db import get_raw_sqlite

logger = get_logger("alerts-mcp")
AGENTOPS_ON = init_agentops(["alerts-mcp", "d27", "district-ai", "dc-office"])

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    print('ERROR: pip install "mcp[cli]>=1.9.0,<2.0.0"', file=sys.stderr)
    sys.exit(1)

SUPABASE_URL = load_secret("SUPABASE_URL")
SUPABASE_KEY = load_secret("SUPABASE_KEY")

mcp = FastMCP(
    "Alerts MCP Server",
    instructions="""District Collector alert management tools.
    log_alert and escalate_to_state write to database — use responsibly.
    get_active_alerts and get_alert_history are read-only queries.
    All alerts are tagged with district, risk level, and alert type."""
)

def _get_supabase():
    if not (SUPABASE_URL and SUPABASE_KEY):
        return None
    try:
        from supabase import create_client
        return create_client(SUPABASE_URL, SUPABASE_KEY)
    except Exception:
        return None

@mcp.tool()
def log_alert(
    district:   str,
    risk_level: str,
    alert_type: str,
    details:    str,
    session_id: Optional[str] = None,
) -> dict:
    """Log a food security or public health alert to the database.

    WRITE TOOL: Saves to SQLite (primary) + Supabase cloud (sync).
    In production requires JWT authentication (Security Layer 3).

    Risk levels: CRITICAL / HIGH / MODERATE / LOW
    Alert types: FOOD_SECURITY / GROUNDWATER / DRUG_SAFETY / WEATHER / ESCALATION

    Args:
        district:   District name
        risk_level: CRITICAL / HIGH / MODERATE / LOW
        alert_type: Category of alert
        details:    Description (max 500 chars)
        session_id: Optional trace session ID

    Returns:
        Dict confirming SQLite write and Supabase sync status.
    """
    logger.info(f"log_alert: district={district} risk={risk_level} type={alert_type}")
    sid = session_id or str(uuid.uuid4())[:12]
    now = datetime.now().isoformat()
    record = {
        "session_id": sid, "district": district,
        "alert_type": alert_type, "risk_level": risk_level,
        "details": details[:500], "created_at": now, "escalated": False,
    }
    result = {"alert_id": sid, "district": district, "risk_level": risk_level}

    # SQLite write
    try:
        with get_raw_sqlite() as conn:
            conn.execute(
                "INSERT INTO alert_log (session_id,district,alert_type,risk_level,details,created_at) VALUES (?,?,?,?,?,?)",
                (sid, district, alert_type, risk_level, details[:500], now))
            conn.commit()
        result["sqlite_write"] = "SUCCESS"
    except Exception as e:
        result["sqlite_write"] = f"FAILED: {e}"

    # Supabase cloud sync
    sb = _get_supabase()
    if sb:
        try:
            sb.table("alert_log").insert(record).execute()
            result["supabase_sync"] = "SUCCESS — synced to cloud Postgres"
        except Exception as e:
            result["supabase_sync"] = f"FAILED: {e} (SQLite write succeeded)"
    else:
        result["supabase_sync"] = "NOT CONFIGURED — add SUPABASE_URL + SUPABASE_KEY"

    return result

@mcp.tool()
def get_active_alerts(district: str, limit: int = 10) -> dict:
    """Get currently active (non-escalated) alerts for a district.

    READ TOOL: Queries SQLite alert_log table.
    Returns alerts ordered by severity then timestamp.

    Args:
        district: Indian district name
        limit:    Max number of alerts to return (default 10)

    Returns:
        Dict with active alert count, CRITICAL count, and alert records.
    """
    logger.info(f"get_active_alerts: district={district}")
    with get_raw_sqlite() as conn:
        # Check if escalated column exists
        cols = [r[1] for r in conn.execute("PRAGMA table_info(alert_log)").fetchall()]
        if "escalated" in cols:
            rows = conn.execute(
                """SELECT * FROM alert_log
                   WHERE LOWER(district)=? AND (escalated=0 OR escalated IS NULL)
                   ORDER BY CASE risk_level
                     WHEN 'CRITICAL' THEN 1 WHEN 'HIGH' THEN 2
                     WHEN 'MODERATE' THEN 3 ELSE 4 END,
                     created_at DESC LIMIT ?""",
                (district.lower(), limit)).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM alert_log WHERE LOWER(district)=? ORDER BY created_at DESC LIMIT ?",
                (district.lower(), limit)).fetchall()

    rows_list = [dict(r) for r in rows]
    return {
        "district":      district,
        "active_count":  len(rows_list),
        "critical_count": sum(1 for r in rows_list if r.get("risk_level")=="CRITICAL"),
        "high_count":    sum(1 for r in rows_list if r.get("risk_level")=="HIGH"),
        "alerts":        rows_list,
    }

@mcp.tool()
def escalate_to_state(
    district:  str,
    alert_id:  str,
    reason:    str,
) -> dict:
    """Escalate a CRITICAL alert to state government.

    WRITE TOOL: Marks alert as escalated + logs escalation record.
    In production sends notification to state dashboard.

    Args:
        district:  District name
        alert_id:  Session ID of the alert to escalate
        reason:    Reason for escalation (goes into escalation report)

    Returns:
        Dict with escalation reference number and confirmation.
    """
    logger.info(f"escalate_to_state: district={district} alert={alert_id}")
    escalation_ref = f"ESC-{district[:3].upper()}-{str(uuid.uuid4())[:8].upper()}"
    now = datetime.now().isoformat()

    # Mark as escalated in SQLite
    try:
        with get_raw_sqlite() as conn:
            cols = [r[1] for r in conn.execute("PRAGMA table_info(alert_log)").fetchall()]
            if "escalated" in cols:
                conn.execute(
                    "UPDATE alert_log SET escalated=1 WHERE session_id=?",
                    (alert_id,))
            conn.execute(
                "INSERT INTO alert_log (session_id,district,alert_type,risk_level,details,created_at) VALUES (?,?,?,?,?,?)",
                (escalation_ref, district, "ESCALATION", "HIGH",
                 f"Escalated alert {alert_id}: {reason}", now))
            conn.commit()
        sqlite_status = "SUCCESS"
    except Exception as e:
        sqlite_status = f"FAILED: {e}"

    # Supabase cloud sync
    sb = _get_supabase()
    supabase_status = "NOT CONFIGURED"
    if sb:
        try:
            sb.table("alert_log").insert({
                "session_id": escalation_ref, "district": district,
                "alert_type": "ESCALATION", "risk_level": "HIGH",
                "details": f"Escalated alert {alert_id}: {reason}",
                "created_at": now,
            }).execute()
            supabase_status = "SYNCED"
        except Exception as e:
            supabase_status = f"FAILED: {e}"

    return {
        "escalation_ref":  escalation_ref,
        "district":        district,
        "original_alert":  alert_id,
        "escalated_to":    "State Agriculture Commissioner + State Health Secretary",
        "reason":          reason,
        "timestamp":       now,
        "sqlite_status":   sqlite_status,
        "supabase_status": supabase_status,
        "note": "In production: triggers email + SMS + state dashboard notification",
    }

@mcp.tool()
def get_alert_history(district: str, days_back: int = 30) -> dict:
    """Get alert history for a district showing risk trend over time.

    Args:
        district:  Indian district name
        days_back: How many days of history to return (default 30)

    Returns:
        Dict with total alerts, trend (improving/worsening), and records.
    """
    logger.info(f"get_alert_history: district={district} days={days_back}")
    cutoff = (datetime.now() - timedelta(days=days_back)).isoformat()
    with get_raw_sqlite() as conn:
        rows = conn.execute(
            "SELECT * FROM alert_log WHERE LOWER(district)=? AND created_at>=? ORDER BY created_at DESC",
            (district.lower(), cutoff)).fetchall()

    rows_list = [dict(r) for r in rows]
    risk_counts = {"CRITICAL":0,"HIGH":0,"MODERATE":0,"LOW":0}
    for r in rows_list:
        lvl = r.get("risk_level","")
        if lvl in risk_counts:
            risk_counts[lvl] += 1

    return {
        "district":     district,
        "period_days":  days_back,
        "total_alerts": len(rows_list),
        "by_risk":      risk_counts,
        "trend": "WORSENING" if risk_counts["CRITICAL"]>2 else
                 "STABLE" if risk_counts["HIGH"]>0 else "IMPROVING",
        "alerts":       rows_list[:20],
    }

@mcp.resource("alerts://active-districts")
def list_districts_with_alerts() -> str:
    with get_raw_sqlite() as conn:
        rows = conn.execute(
            "SELECT DISTINCT district, COUNT(*) as cnt FROM alert_log GROUP BY district"
        ).fetchall()
    return json.dumps([{"district":r[0],"alert_count":r[1]} for r in rows])

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="Alerts MCP Server")
    p.add_argument("--transport", choices=["stdio","http"], default="stdio")
    p.add_argument("--port", type=int, default=int(os.environ.get("ALERTS_MCP_PORT","6273")))
    args = p.parse_args()
    print(f"  Alerts MCP Server — transport={args.transport} port={args.port}", file=sys.stderr)
    if args.transport == "stdio":
        mcp.run(transport="stdio")
    else:
        mcp.settings.host = "0.0.0.0"
        mcp.settings.port = args.port
        mcp.run(transport="streamable-http")
