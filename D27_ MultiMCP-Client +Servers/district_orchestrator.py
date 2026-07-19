"""
district_orchestrator.py — LangGraph Multi-Server MCP Orchestrator
===================================================================
District AI Platform · D27 · Multi-Client Demo

TEACHING POINT — D26 vs D27 multi-server:
  D26: MultiServerMCPClient({"india": {"url": "localhost:6278/mcp"}})
  D27: MultiServerMCPClient({
         "health":      {"url": "localhost:6271/mcp"},
         "agriculture": {"url": "localhost:6272/mcp"},
         "alerts":      {"url": "localhost:6273/mcp"},
       })
  LangGraph gets tools from ALL three servers merged into one registry.
  The LLM sees all tools as if they came from one place.
  Tool names are prefixed by server to avoid conflicts.

OBSERVABILITY: AgentOps + LangSmith + OpenTelemetry all active simultaneously.

RUN:
  # Start all 3 servers first (3 terminals)
  python services/health-mcp/health_mcp_server.py --transport http --port 6271
  python services/agriculture-mcp/agriculture_mcp_server.py --transport http --port 6272
  python services/alerts-mcp/alerts_mcp_server.py --transport http --port 6273

  # Then run orchestrator
  python agents/langgraph/district_orchestrator.py --district Marathwada
"""
import os, sys, asyncio, time, uuid, json
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from shared.secrets import load_secret
from shared.telemetry import init_agentops, end_agentops, init_langsmith, init_opentelemetry, get_logger
from agents.langgraph.state import DistrictAssessmentState

logger = get_logger("district-orchestrator")

# ── Observability — ALL THREE LAYERS ────────────────────────────────────
# Init AgentOps BEFORE any LLM/LangChain imports
AGENTOPS_ON = init_agentops(["district-orchestrator","d27","langgraph","multi-server-mcp"])
LANGSMITH_ON = init_langsmith("district-ai-platform-d27")
OTEL_ON = init_opentelemetry("district-orchestrator")

# ── LangGraph + MCP imports ───────────────────────────────────────────────
try:
    from langgraph.graph import StateGraph, START, END
    from langgraph.checkpoint.memory import MemorySaver
    from langchain_openai import ChatOpenAI
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent
except ImportError as e:
    print(f"Missing: {e}")
    print("Run: pip install langgraph langchain-openai langchain-mcp-adapters")
    sys.exit(1)

OPENAI_KEY = load_secret("OPENAI_API_KEY")
if not OPENAI_KEY:
    print("ERROR: Missing OPENAI_API_KEY in .env")
    sys.exit(1)

# MCP server URLs — use env vars for Cloud Run, fallback to localhost
HEALTH_URL = os.environ.get("HEALTH_MCP_URL", "http://localhost:6271/mcp")
AGRI_URL   = os.environ.get("AGRICULTURE_MCP_URL", "http://localhost:6272/mcp")
ALERTS_URL = os.environ.get("ALERTS_MCP_URL", "http://localhost:6273/mcp")

MCP_SERVERS = {
    "health":      {"url": HEALTH_URL,  "transport": "streamable_http"},
    "agriculture": {"url": AGRI_URL,    "transport": "streamable_http"},
    "alerts":      {"url": ALERTS_URL,  "transport": "streamable_http"},
}

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.1, api_key=OPENAI_KEY)

# ══════════════════════════════════════════════════════════════════════════
# LANGGRAPH NODES — each node uses tools from specific MCP servers
# ══════════════════════════════════════════════════════════════════════════
async def assess_health(state: DistrictAssessmentState, tools: list) -> DistrictAssessmentState:
    """Node 1: Call health MCP server tools for this district."""
    district = state["district"]
    logger.info(f"assess_health: {district}")

    health_tools = [t for t in tools if t.name in
                    ["query_drug_alerts","get_groundwater_quality","get_disease_burden"]]
    agent = create_react_agent(llm, health_tools)
    result = await agent.ainvoke({"messages": [{
        "role": "user",
        "content": f"Assess the public health situation in {district}. "
                   f"Check drug alerts, groundwater quality, and disease burden. "
                   f"Return a structured JSON summary with risk_level."
    }]})
    response = result["messages"][-1].content

    # Parse risk from response
    risk = "MODERATE"
    if "CRITICAL" in response.upper(): risk = "CRITICAL"
    elif "HIGH" in response.upper(): risk = "HIGH"

    return {**state, "health_risk": risk,
            "drug_safety": {"summary": response[:300]},
            "groundwater": {}, "disease_burden": {}}

async def assess_agriculture(state: DistrictAssessmentState, tools: list) -> DistrictAssessmentState:
    """Node 2: Call agriculture MCP server tools for this district."""
    district = state["district"]
    logger.info(f"assess_agriculture: {district}")

    agri_tools = [t for t in tools if t.name in
                  ["get_crop_ndvi","get_mandi_prices","get_weather_risk","get_food_security_score"]]
    agent = create_react_agent(llm, agri_tools)
    result = await agent.ainvoke({"messages": [{
        "role": "user",
        "content": f"Assess food security in {district}. "
                   f"Check NDVI, mandi prices, weather risk, and food security score. "
                   f"Return structured summary with risk_level."
    }]})
    response = result["messages"][-1].content

    risk = "MODERATE"
    if "CRITICAL" in response.upper(): risk = "CRITICAL"
    elif "HIGH" in response.upper(): risk = "HIGH"

    return {**state, "agriculture_risk": risk,
            "food_security": {"summary": response[:300]}}

async def synthesise_brief(state: DistrictAssessmentState, tools: list) -> DistrictAssessmentState:
    """Node 3: Synthesise health + agriculture findings into DC brief."""
    district = state["district"]
    logger.info(f"synthesise_brief: {district}")

    RANKS = {"CRITICAL":4,"HIGH":3,"MODERATE":2,"LOW":1}
    h_risk = state.get("health_risk","MODERATE")
    a_risk = state.get("agriculture_risk","MODERATE")
    overall = h_risk if RANKS.get(h_risk,0) >= RANKS.get(a_risk,0) else a_risk

    synthesis_prompt = f"""You are drafting a District Collector brief for {district}.

Health Risk:       {h_risk}
Health Summary:    {state.get('drug_safety',{}).get('summary','')}

Agriculture Risk:  {a_risk}
Food Security:     {state.get('food_security',{}).get('summary','')}

Overall Risk:      {overall}

Write a concise DISTRICT COLLECTOR BRIEF:
DISTRICT COLLECTOR BRIEF — {district.upper()}
============================================
OVERALL RISK: {overall}
HEALTH: [key finding]
AGRICULTURE: [key finding]
IMMEDIATE ACTIONS:
  1. [if CRITICAL/HIGH]
  2. [if CRITICAL/HIGH]
SCHEMES TO ACTIVATE: [PMFBY/NFSA/JJM as relevant]
⚠️ AI decision support — confirm with department heads."""

    response = await llm.ainvoke(synthesis_prompt)
    return {**state, "overall_risk": overall, "brief": response.content}

async def log_to_alerts(state: DistrictAssessmentState, tools: list) -> DistrictAssessmentState:
    """Node 4: Log the assessment to the alerts MCP server."""
    district = state["district"]
    logger.info(f"log_to_alerts: {district}")
    alert_tools = [t for t in tools if t.name in ["log_alert","get_active_alerts"]]
    if not alert_tools:
        return {**state, "alert_logged": False, "active_alerts": 0}
    try:
        log_tool = next(t for t in alert_tools if t.name == "log_alert")
        await log_tool.ainvoke({
            "district": district,
            "risk_level": state.get("overall_risk","MODERATE"),
            "alert_type": "FOOD_SECURITY",
            "details": (state.get("brief","") or "")[:300],
            "session_id": state["session_id"],
        })
        count_tool = next((t for t in alert_tools if t.name=="get_active_alerts"), None)
        active_count = 0
        if count_tool:
            result = await count_tool.ainvoke({"district": district})
            active_count = result.get("active_count", 0) if isinstance(result,dict) else 0
        return {**state, "alert_logged": True, "active_alerts": active_count}
    except Exception as e:
        logger.error(f"log_to_alerts failed: {e}")
        return {**state, "alert_logged": False, "active_alerts": 0}

# ══════════════════════════════════════════════════════════════════════════
# BUILD AND RUN
# ══════════════════════════════════════════════════════════════════════════
async def run_assessment(district: str) -> dict:
    """Run full district assessment using all three MCP servers."""
    session_id = str(uuid.uuid4())[:12]
    t0 = time.time()

    print(f"\n{'═'*72}")
    print(f"  D27 — DISTRICT AI PLATFORM · MULTI-SERVER MCP ORCHESTRATOR")
    print(f"  District: {district} · Session: {session_id}")
    print(f"  Connecting to 3 MCP servers:")
    print(f"    Health:      {HEALTH_URL}")
    print(f"    Agriculture: {AGRI_URL}")
    print(f"    Alerts:      {ALERTS_URL}")
    print(f"  Observability: AgentOps={'ON' if AGENTOPS_ON else 'OFF'} | "
          f"LangSmith={'ON' if LANGSMITH_ON else 'OFF'} | "
          f"OpenTelemetry={'ON' if OTEL_ON else 'OFF'}")
    print(f"{'─'*72}\n")

    async with MultiServerMCPClient(MCP_SERVERS) as client:
        tools = await client.get_tools()
        print(f"  Tools discovered from all 3 servers: {[t.name for t in tools]}\n")

        # Build LangGraph with tool-aware nodes using closures
        builder = StateGraph(DistrictAssessmentState)
        builder.add_node("assess_health",     lambda s: asyncio.get_event_loop().run_until_complete(assess_health(s, tools)))
        builder.add_node("assess_agriculture",lambda s: asyncio.get_event_loop().run_until_complete(assess_agriculture(s, tools)))
        builder.add_node("synthesise_brief",  lambda s: asyncio.get_event_loop().run_until_complete(synthesise_brief(s, tools)))
        builder.add_node("log_to_alerts",     lambda s: asyncio.get_event_loop().run_until_complete(log_to_alerts(s, tools)))
        builder.add_edge(START,               "assess_health")
        builder.add_edge("assess_health",     "assess_agriculture")
        builder.add_edge("assess_agriculture","synthesise_brief")
        builder.add_edge("synthesise_brief",  "log_to_alerts")
        builder.add_edge("log_to_alerts",      END)
        graph = builder.compile(checkpointer=MemorySaver())

        initial: DistrictAssessmentState = {
            "district": district, "session_id": session_id,
            "drug_safety":None,"groundwater":None,"disease_burden":None,"health_risk":None,
            "ndvi":None,"mandi":None,"weather":None,"food_security":None,"agriculture_risk":None,
            "active_alerts":None,"overall_risk":None,"brief":None,
            "alert_logged":None,"elapsed_s":None,"error":None,
        }
        final = await asyncio.get_event_loop().run_in_executor(
            None, lambda: graph.invoke(initial, config={"configurable":{"thread_id":session_id}}))

    elapsed = round(time.time()-t0, 1)
    final["elapsed_s"] = elapsed

    print(f"\n{final.get('brief','')}")
    print(f"\n{'─'*72}")
    print(f"  Session: {session_id} | Elapsed: {elapsed}s | Risk: {final.get('overall_risk')}")
    print(f"  Active alerts for {district}: {final.get('active_alerts',0)}")

    end_agentops()
    return final

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="D27 District Orchestrator")
    p.add_argument("--district", default="Marathwada")
    args = p.parse_args()
    asyncio.run(run_assessment(args.district))
