# District AI Platform — D27

India District Collectorate AI System: Multi-Server Multi-Client MCP on GCP.

## Architecture

```
THREE MCP SERVERS (one per department):
  services/health-mcp/       → Port 6271 — Public Health (CDSCO)
  services/agriculture-mcp/  → Port 6272 — Agriculture (APMC)
  services/alerts-mcp/       → Port 6273 — DC Alert Office

FOUR CLIENTS (all connect to all three servers):
  agents/langgraph/          → LangGraph state machine orchestrator
  agents/autogen/            → AutoGen 3-specialist GroupChat
  agents/n8n/                → n8n visual workflow (JSON-RPC 2.0)
  agents/claude_desktop/     → Claude Desktop (3 mcpServers entries)

BACKEND:  services/api/      → FastAPI gateway (Port 8000)
FRONTEND: frontend/          → Next.js React dashboard (Port 3000)
INFRA:    infrastructure/    → Terraform (Cloud Run + Cloud SQL + Secret Manager)
```

## Quick Start (Local — No Docker)

```bash
# 1. Install dependencies
pip install "mcp[cli]>=1.9.0,<2.0.0" requests pandas python-dotenv \
            langgraph langchain-openai langchain-mcp-adapters pyautogen \
            fastapi uvicorn agentops supabase

# 2. Copy and fill in secrets
cp .env.example .env
# Edit .env with your API keys

# 3. Start all 3 MCP servers (3 terminals)
python services/health-mcp/health_mcp_server.py --transport http --port 6271
python services/agriculture-mcp/agriculture_mcp_server.py --transport http --port 6272
python services/alerts-mcp/alerts_mcp_server.py --transport http --port 6273

# 4. Run a client (4th terminal — pick one)
python agents/langgraph/district_orchestrator.py --district Marathwada
python agents/autogen/autogen_dc_agents.py --district Marathwada

# 5. Run tests
pytest tests/ -v
```

## D26 → D27: The Multi-Server Difference

```python
# D26: one server
MultiServerMCPClient({"india": {"url": "localhost:6278/mcp"}})

# D27: three servers — tools from all three merged automatically
MultiServerMCPClient({
    "health":      {"url": "localhost:6271/mcp"},
    "agriculture": {"url": "localhost:6272/mcp"},
    "alerts":      {"url": "localhost:6273/mcp"},
})
```

## Security Layers

| Layer | What | Where |
|-------|------|-------|
| 1 | X-API-Key per department | `shared/security.py` → `HEALTH_API_KEY` etc |
| 2 | GCP IAM Service Accounts | `infrastructure/terraform/iam.tf` |
| 3 | JWT (Firebase Auth) | `services/api/middleware/auth_middleware.py` |

## Observability Layers

| Layer | What | Config |
|-------|------|--------|
| AgentOps | LLM + tool call traces | `shared/telemetry.py` → `init_agentops()` |
| LangSmith | LangGraph state machine traces | `shared/telemetry.py` → `init_langsmith()` |
| OpenTelemetry | Distributed tracing → Cloud Trace | `shared/telemetry.py` → `init_opentelemetry()` |

## GCP Deployment

```bash
# Prerequisites: gcloud CLI installed + authenticated
gcloud auth login
gcloud config set project YOUR_PROJECT_ID

# Build and push Docker images
make build PROJECT_ID=your-project-id

# Deploy to Cloud Run
make deploy PROJECT_ID=your-project-id

# Smoke test
make smoke PROJECT_ID=your-project-id
```

## What D21-D26 Contributed

| Day | Framework | Where in D27 |
|-----|-----------|-------------|
| D21 | CrewAI | Architecture reference — single-agent baseline |
| D22 | AutoGen | `agents/autogen/autogen_dc_agents.py` |
| D23 | Critic pattern | HealthAnalyst challenges AgriAnalyst findings |
| D24 | A2A protocol | Orchestrator delegates to specialist agents |
| D25 | LangGraph + n8n | `agents/langgraph/` + `agents/n8n/` |
| D26 | MCP single-server | Evolved into 3 department-owned servers |
| D27 | MCP multi-server | This entire platform |
