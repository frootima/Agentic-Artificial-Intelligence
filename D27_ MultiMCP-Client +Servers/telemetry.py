"""
telemetry.py — Three-layer observability: AgentOps + LangSmith + OpenTelemetry.

LAYER 1: AgentOps — LLM + tool call tracing (D22-D26 pattern)
LAYER 2: LangSmith — LangGraph/LangChain state machine tracing (D25 pattern)
LAYER 3: OpenTelemetry → Cloud Trace + Cloud Monitoring (GCP production)

TEACHING POINT:
  All three layers can run simultaneously.
  They trace different LEVELS of the system:
  AgentOps:    agent-level (which tool was called, how many tokens)
  LangSmith:   graph-level (which node ran, state at each checkpoint)
  OpenTelemetry: service-level (full request path across all 5 services)
"""
import os, logging
from shared.secrets import load_secret

# ── Layer 1: AgentOps ─────────────────────────────────────────────────────
def init_agentops(tags: list[str]) -> bool:
    """Initialise AgentOps BEFORE any LLM framework imports."""
    key = load_secret("AGENTOPS_API_KEY")
    if not key:
        return False
    try:
        import agentops as _ao
        os.environ["AGENTOPS_API_KEY"] = key
        _ao.init(api_key=key, tags=tags)
        return True
    except ImportError:
        print("  ⚠️  AgentOps not installed: pip install agentops")
    except Exception as e:
        print(f"  ⚠️  AgentOps init failed: {e}")
    return False

def end_agentops():
    try:
        import agentops as _ao
        _ao.end_trace()
    except Exception:
        pass

# ── Layer 2: LangSmith ────────────────────────────────────────────────────
def init_langsmith(project: str) -> bool:
    """Configure LangSmith tracing for LangGraph/LangChain."""
    key = load_secret("LANGCHAIN_API_KEY")
    if not key:
        return False
    os.environ["LANGCHAIN_TRACING_V2"]  = "true"
    os.environ["LANGCHAIN_API_KEY"]     = key
    os.environ["LANGCHAIN_PROJECT"]     = project
    return True

# ── Layer 3: OpenTelemetry → Cloud Trace ──────────────────────────────────
def init_opentelemetry(service_name: str) -> bool:
    """
    Initialise OpenTelemetry for distributed tracing.

    In GCP Cloud Run: auto-exports to Cloud Trace + Cloud Monitoring.
    Locally: exports to console (OTEL_EXPORTER_OTLP_ENDPOINT not set).

    HOW IT WORKS:
      Every HTTP request gets a trace-id (UUID).
      Each service adds spans to the same trace.
      Cloud Trace shows: frontend(50ms) → API(120ms) → orchestrator(2s)
        → health-mcp(400ms) + agriculture-mcp(350ms) + alerts-mcp(100ms)
      One view shows the ENTIRE request chain across all 5 services.
    """
    try:
        from opentelemetry import trace
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.instrumentation.fastapi import FastAPIInstrumentor
        from opentelemetry.instrumentation.requests import RequestsInstrumentor
        from opentelemetry.instrumentation.sqlalchemy import SQLAlchemyInstrumentor

        resource = Resource.create({"service.name": service_name,
                                    "service.version": "1.0.0",
                                    "deployment.environment": os.environ.get("ENV", "local")})
        provider = TracerProvider(resource=resource)

        # GCP Cloud Trace exporter
        gcp_project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
        if gcp_project:
            try:
                from opentelemetry.exporter.cloud_trace import CloudTraceSpanExporter
                provider.add_span_processor(
                    BatchSpanProcessor(CloudTraceSpanExporter(project_id=gcp_project)))
            except ImportError:
                pass

        # Console exporter for local dev
        from opentelemetry.sdk.trace.export import ConsoleSpanExporter
        provider.add_span_processor(BatchSpanProcessor(ConsoleSpanExporter()))

        trace.set_tracer_provider(provider)
        FastAPIInstrumentor().instrument()      # auto-traces all FastAPI endpoints
        RequestsInstrumentor().instrument()     # auto-traces requests.get/post calls
        try: SQLAlchemyInstrumentor().instrument()
        except Exception: pass
        return True
    except ImportError:
        print("  ⚠️  OpenTelemetry not installed: pip install opentelemetry-sdk")
        return False

# ── Structured logging for Cloud Logging ─────────────────────────────────
def get_logger(name: str) -> logging.Logger:
    """Structured JSON logger — Cloud Logging picks up JSON automatically."""
    import json
    class JsonFormatter(logging.Formatter):
        def format(self, record):
            return json.dumps({
                "severity": record.levelname,
                "message": record.getMessage(),
                "logger": record.name,
                "service": os.environ.get("K_SERVICE", "local"),
                "revision": os.environ.get("K_REVISION", "local"),
            })
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(JsonFormatter())
        logger.addHandler(handler)
    logger.setLevel(logging.INFO)
    return logger
