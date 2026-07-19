"""
autogen_dc_agents.py — AutoGen Multi-Agent District Assessment
==============================================================
District AI Platform · D27 · Multi-Client: AutoGen + Multi-Server MCP

TEACHING POINT — D22/D23 AutoGen vs D27:
  D22/D23: AutoGen agents used register_function() — tools in the SAME process
  D27:     AutoGen agents use MCP tools from SEPARATE servers
           HealthAnalystAgent only gets health-mcp tools
           AgricultureAnalystAgent only gets agriculture-mcp tools
           DCBriefingAgent uses alerts-mcp + synthesises the full brief
           GroupChat coordinates the three specialists

  This teaches domain-bounded agents — each agent is an expert in
  exactly one domain, accessing exactly one department's data.
  The District Collector's brief comes from COLLABORATION.

OBSERVABILITY: AgentOps traces every agent turn + tool call.

RUN (after starting 3 MCP servers):
  python agents/autogen/autogen_dc_agents.py --district Marathwada
"""
import os, sys, asyncio
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
from shared.secrets import load_secret
from shared.telemetry import init_agentops, end_agentops, get_logger

logger = get_logger("autogen-dc-agents")
AGENTOPS_ON = init_agentops(["autogen-dc","d27","district-ai","multi-server-mcp"])

try:
    import autogen
    from autogen import AssistantAgent, UserProxyAgent, GroupChat, GroupChatManager
except ImportError as e:
    print(f"AutoGen not installed: {e}")
    print("Run: pip install pyautogen")
    sys.exit(1)

try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
except ImportError:
    print("Run: pip install langchain-mcp-adapters")
    sys.exit(1)

OPENAI_KEY = load_secret("OPENAI_API_KEY")
HEALTH_URL = os.environ.get("HEALTH_MCP_URL", "http://localhost:6271/mcp")
AGRI_URL   = os.environ.get("AGRICULTURE_MCP_URL", "http://localhost:6272/mcp")
ALERTS_URL = os.environ.get("ALERTS_MCP_URL", "http://localhost:6273/mcp")

LLM_CONFIG = {
    "config_list": [{"model": "gpt-4o-mini", "api_key": OPENAI_KEY}],
    "temperature": 0.1,
    "timeout": 120,
}

def make_autogen_tool(mcp_tool) -> callable:
    """Wrap an MCP tool (LangChain format) as an AutoGen-callable function."""
    def wrapped(**kwargs):
        import asyncio
        loop = asyncio.new_event_loop()
        result = loop.run_until_complete(mcp_tool.ainvoke(kwargs))
        loop.close()
        return str(result)
    wrapped.__name__ = mcp_tool.name
    wrapped.__doc__  = mcp_tool.description or mcp_tool.name
    return wrapped

async def run_autogen_assessment(district: str):
    """Run AutoGen multi-agent district assessment using 3 MCP servers."""
    print(f"\n{'═'*72}")
    print(f"  D27 — AutoGen Multi-Agent District Assessment")
    print(f"  District: {district}")
    print(f"  3 specialist agents × 3 MCP servers")
    print(f"{'─'*72}\n")

    async with MultiServerMCPClient({
        "health":      {"url": HEALTH_URL,  "transport": "streamable_http"},
        "agriculture": {"url": AGRI_URL,    "transport": "streamable_http"},
        "alerts":      {"url": ALERTS_URL,  "transport": "streamable_http"},
    }) as client:
        all_tools = await client.get_tools()

        # Partition tools by domain
        health_tools = [t for t in all_tools if t.name in
                        ["query_drug_alerts","get_groundwater_quality","get_disease_burden"]]
        agri_tools   = [t for t in all_tools if t.name in
                        ["get_crop_ndvi","get_mandi_prices","get_weather_risk","get_food_security_score"]]
        alerts_tools = [t for t in all_tools if t.name in
                        ["log_alert","get_active_alerts","get_alert_history"]]

        print(f"  Health tools:      {[t.name for t in health_tools]}")
        print(f"  Agriculture tools: {[t.name for t in agri_tools]}")
        print(f"  Alerts tools:      {[t.name for t in alerts_tools]}\n")

        # ── Agent 1: Health Analyst (only sees health MCP tools) ────────
        health_analyst = AssistantAgent(
            name="HealthAnalystAgent",
            llm_config=LLM_CONFIG,
            system_message=f"""You are the Public Health analyst for {district} district.
You have access to CDSCO drug alert data, CGWB groundwater quality data,
and disease burden estimates. ONLY use the health tools available to you.
Report: drug safety status, groundwater contamination levels, and population health risk.
End your analysis with: HEALTH_RISK: [CRITICAL/HIGH/MODERATE/LOW]""",
        )
        for tool in health_tools:
            health_analyst.register_function(
                function_map={tool.name: make_autogen_tool(tool)})

        # ── Agent 2: Agriculture Analyst (only sees agriculture MCP tools) ──
        agriculture_analyst = AssistantAgent(
            name="AgricultureAnalystAgent",
            llm_config=LLM_CONFIG,
            system_message=f"""You are the Agriculture & Food Security analyst for {district} district.
You have access to NDVI satellite data, mandi price data, weather risk data,
and food security scoring. ONLY use the agriculture tools available to you.
Report: crop health status, price shocks, rainfall deficit, and food security score.
End your analysis with: AGRICULTURE_RISK: [CRITICAL/HIGH/MODERATE/LOW]""",
        )
        for tool in agri_tools:
            agriculture_analyst.register_function(
                function_map={tool.name: make_autogen_tool(tool)})

        # ── Agent 3: DC Briefing Agent (uses alerts tools + synthesises) ──
        dc_briefing = AssistantAgent(
            name="DCBriefingAgent",
            llm_config=LLM_CONFIG,
            system_message=f"""You are the District Collector's AI advisor for {district}.
After HealthAnalystAgent and AgricultureAnalystAgent complete their analyses,
you synthesise their findings into a DISTRICT COLLECTOR BRIEF.
You also have access to the alerts database to log the final assessment.

Your brief must follow this format:
DISTRICT COLLECTOR BRIEF — {district.upper()}
============================================
OVERALL RISK: [worst of health + agriculture]
DATE: [today]
HEALTH FINDINGS: [from HealthAnalystAgent]
AGRICULTURE FINDINGS: [from AgricultureAnalystAgent]
IMMEDIATE ACTIONS (next 48 hours):
  1. [specific action]
  2. [specific action]
SCHEMES TO ACTIVATE: [PMFBY/NFSA/JJM/PM-KISAN]
⚠️ AI decision support — confirm with department heads.

After writing the brief, call log_alert to save it.
End with: DISTRICT_BRIEF_COMPLETE""",
        )
        for tool in alerts_tools:
            dc_briefing.register_function(
                function_map={tool.name: make_autogen_tool(tool)})

        # ── Coordinator (code executor) ────────────────────────────────
        coordinator = UserProxyAgent(
            name="Coordinator",
            human_input_mode="NEVER",
            max_consecutive_auto_reply=15,
            is_termination_msg=lambda m: "DISTRICT_BRIEF_COMPLETE" in m.get("content",""),
            code_execution_config=False,
        )

        # ── GroupChat: health → agriculture → DC briefing ──────────────
        groupchat = GroupChat(
            agents=[coordinator, health_analyst, agriculture_analyst, dc_briefing],
            messages=[],
            max_round=12,
            speaker_selection_method="round_robin",
        )
        manager = GroupChatManager(groupchat=groupchat, llm_config=LLM_CONFIG)

        print(f"  Starting GroupChat — 3 specialist agents + coordinator\n")
        await coordinator.a_initiate_chat(
            manager,
            message=f"""Assess district {district} comprehensively.

Step 1: HealthAnalystAgent — assess public health situation
Step 2: AgricultureAnalystAgent — assess food security situation
Step 3: DCBriefingAgent — synthesise findings + write brief + log alert

District: {district}
Begin now."""
        )

    end_agentops()
    print(f"\n  AutoGen assessment complete for {district}")

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="D27 AutoGen DC Agents")
    p.add_argument("--district", default="Marathwada")
    args = p.parse_args()
    asyncio.run(run_autogen_assessment(args.district))
