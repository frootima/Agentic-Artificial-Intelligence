"""
secrets.py — Unified secret loading: .env locally, GCP Secret Manager in prod.

TEACHING POINT (Security Layer 2):
  Locally:   load_secret("OPENAI_API_KEY") reads from .env
  On GCP:    load_secret("OPENAI_API_KEY") reads from Secret Manager
  Code is IDENTICAL — only the environment changes.

  This is the 12-factor app pattern: config from environment, never hardcoded.
"""
import os
from functools import lru_cache
from pathlib import Path

try:
    from dotenv import load_dotenv
    for folder in [Path(__file__).resolve().parent.parent,
                   Path(__file__).resolve().parent.parent.parent]:
        if (folder / ".env").exists():
            load_dotenv(folder / ".env")
            break
except ImportError:
    pass


@lru_cache(maxsize=None)
def load_secret(name: str, default: str = "") -> str:
    """Load a secret from env var (local) or GCP Secret Manager (production).

    GCP Secret Manager is used when GOOGLE_CLOUD_PROJECT is set.
    Secrets are cached after first load (lru_cache) — no repeated API calls.
    """
    # Local / container env var (also works on Cloud Run via --set-env-vars)
    val = os.environ.get(name, "")
    if val:
        return val

    # GCP Secret Manager (production)
    project = os.environ.get("GOOGLE_CLOUD_PROJECT", "")
    if project:
        try:
            from google.cloud import secretmanager
            client = secretmanager.SecretManagerServiceClient()
            secret_path = f"projects/{project}/secrets/{name}/versions/latest"
            response = client.access_secret_version(request={"name": secret_path})
            return response.payload.data.decode("UTF-8").strip()
        except Exception as e:
            print(f"  [secrets] Could not load '{name}' from Secret Manager: {e}")

    return default


# ── Pre-load all platform secrets ────────────────────────────────────────
class Secrets:
    """Centralised secret access. Import this anywhere in the platform."""
    OPENAI_API_KEY      = property(lambda self: load_secret("OPENAI_API_KEY"))
    GOOGLE_API_KEY      = property(lambda self: load_secret("GOOGLE_API_KEY"))
    DATA_GOV_IN_KEY     = property(lambda self: load_secret("DATA_GOV_IN_KEY"))
    SUPABASE_URL        = property(lambda self: load_secret("SUPABASE_URL"))
    SUPABASE_KEY        = property(lambda self: load_secret("SUPABASE_KEY"))
    DATABASE_URL        = property(lambda self: load_secret("DATABASE_URL"))
    AGENTOPS_API_KEY    = property(lambda self: load_secret("AGENTOPS_API_KEY"))
    LANGCHAIN_API_KEY   = property(lambda self: load_secret("LANGCHAIN_API_KEY"))
    JWT_SECRET          = property(lambda self: load_secret("JWT_SECRET", "dev-secret-change-in-prod"))
    # Per-department API keys (Security Layer 1)
    HEALTH_API_KEY      = property(lambda self: load_secret("HEALTH_API_KEY"))
    AGRICULTURE_API_KEY = property(lambda self: load_secret("AGRICULTURE_API_KEY"))
    ALERTS_API_KEY      = property(lambda self: load_secret("ALERTS_API_KEY"))

secrets = Secrets()
