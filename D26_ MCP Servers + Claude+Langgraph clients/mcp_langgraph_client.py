"""
mcp_langgraph_client.py — D26: LangGraph agent using the India MCP Server
=========================================================================
This file shows HOW to consume an MCP server from LangGraph.
The MCP server (india_mcp_server.py) must be running first:
  python india_mcp_server.py --transport http --port 6278

KEY TEACHING POINT:
  The same tools defined ONCE in india_mcp_server.py are now
  accessible from LangGraph WITHOUT rewriting them.
  LangGraph agents from D25 can pick up these tools with no changes
  to the tool logic — just change where they connect.

COMPARE with D25:
  D25: LangGraph nodes called Python functions DIRECTLY (same process)
  D26: LangGraph agent calls MCP tools over HTTP (separate process, any language)
"""
import os, sys, asyncio
from pathlib import Path

try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).parent, Path(__file__).parent.parent,
                   Path(__file__).parent.parent.parent]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env"); break
except ImportError:
    pass

OPENAI_KEY = os.environ.get("OPENAI_API_KEY","")
if not OPENAI_KEY:
    print("Missing OPENAI_API_KEY in .env"); sys.exit(1)

try:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.prebuilt import create_react_agent
    from langchain_openai import ChatOpenAI
except ImportError as e:
    print(f"Missing package: {e}")
    print("Run: pip install langchain-mcp-adapters langgraph langchain-openai")
    sys.exit(1)

MCP_SERVER_URL = "http://localhost:6278/mcp"

async def run_langgraph_mcp_agent(query: str):
    """Connect LangGraph to the India MCP Server and run a query."""
    print(f"\n{'═'*68}")
    print(f"  D26 — LangGraph + MCP Client Demo")
    print(f"  MCP Server: {MCP_SERVER_URL}")
    print(f"  Query: {query}")
    print(f"{'─'*68}\n")

    # MultiServerMCPClient discovers tools from the MCP server automatically
    # No need to define tools — the MCP protocol handles discovery
    async with MultiServerMCPClient(
        {"india-data": {"url": MCP_SERVER_URL, "transport": "streamable_http"}}
    ) as client:
        tools = await client.get_tools()
        print(f"  Tools discovered from MCP server: {[t.name for t in tools]}\n")

        llm   = ChatOpenAI(model="gpt-4o-mini", temperature=0, api_key=OPENAI_KEY)
        agent = create_react_agent(llm, tools)

        result = await agent.ainvoke({"messages": [{"role":"user","content": query}]})
        response = result["messages"][-1].content
        print(response)
        return response

if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description="D26 LangGraph MCP Client")
    p.add_argument("--query", default="Assess food security risk for Marathwada district and recommend immediate actions.")
    args = p.parse_args()

    print(f"\n  ⚠️  Requires india_mcp_server.py running on port 6278:")
    print(f"       python india_mcp_server.py --transport http --port 6278\n")
    asyncio.run(run_langgraph_mcp_agent(args.query))
