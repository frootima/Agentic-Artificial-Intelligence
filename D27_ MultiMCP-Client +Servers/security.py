"""
security.py — Three-layer progressive security for MCP servers.

LAYER 1: X-API-Key per department (teach in class, simplest)
LAYER 2: GCP IAM Service Accounts (Cloud Run identity tokens)
LAYER 3: OAuth2 + JWT (frontend user authentication)

TEACHING POINT:
  Each layer adds security without breaking the layer below.
  Start with Layer 1 in development.
  Add Layer 2 when deploying to Cloud Run.
  Add Layer 3 when adding a human-facing frontend.
"""
import os, time
from typing import Optional
from fastapi import HTTPException, Request, Security
from fastapi.security import APIKeyHeader, HTTPBearer, HTTPAuthorizationCredentials

# ── Layer 1: X-API-Key (per department) ──────────────────────────────────
# Each department team gets their own key.
# Stored in GCP Secret Manager in production.
# Passed as X-API-Key header on every MCP HTTP request.

_API_KEY_HEADER = APIKeyHeader(name="X-API-Key", auto_error=False)

VALID_KEYS: dict[str, str] = {
    os.environ.get("HEALTH_API_KEY", "health-dev-key-change-in-prod"):      "health-team",
    os.environ.get("AGRICULTURE_API_KEY", "agri-dev-key-change-in-prod"):   "agriculture-team",
    os.environ.get("ALERTS_API_KEY", "alerts-dev-key-change-in-prod"):      "alerts-team",
    os.environ.get("ORCHESTRATOR_API_KEY", "orch-dev-key-change-in-prod"):  "orchestrator",
}

def verify_api_key(api_key: str = Security(_API_KEY_HEADER)) -> str:
    """FastAPI dependency: validates X-API-Key header.
    Returns the team name if valid, raises 403 if not.
    """
    if api_key in VALID_KEYS:
        return VALID_KEYS[api_key]
    raise HTTPException(
        status_code=403,
        detail="Invalid API key. Contact your department admin.",
        headers={"WWW-Authenticate": "ApiKey"},
    )

# ── Layer 2: GCP IAM Identity Token ──────────────────────────────────────
# Cloud Run services call each other using Google-signed identity tokens.
# Each service has a Service Account with specific IAM roles.
# This verification runs server-side — no client code changes needed.

def verify_gcp_identity_token(request: Request) -> Optional[str]:
    """Verify GCP identity token from Authorization header.
    Used for Cloud Run service-to-service calls.
    Returns service account email if valid.
    """
    auth_header = request.headers.get("Authorization", "")
    if not auth_header.startswith("Bearer "):
        return None
    token = auth_header.split(" ")[1]
    try:
        from google.auth.transport import requests as grequests
        from google.oauth2 import id_token
        info = id_token.verify_oauth2_token(
            token,
            grequests.Request(),
            audience=request.url.scheme + "://" + request.url.netloc,
        )
        return info.get("email")
    except Exception:
        return None

# ── Layer 3: JWT (frontend user auth via Firebase) ────────────────────────
# User logs in via Firebase Auth (Google OAuth).
# Frontend sends JWT in Authorization: Bearer <token>.
# FastAPI validates token before processing request.

_bearer = HTTPBearer(auto_error=False)

def verify_jwt(credentials: HTTPAuthorizationCredentials = Security(_bearer)) -> dict:
    """FastAPI dependency: validates Firebase JWT.
    Returns decoded token claims {uid, email, name} if valid.
    """
    if not credentials:
        raise HTTPException(status_code=401, detail="Authentication required.")
    token = credentials.credentials
    try:
        import firebase_admin.auth as fb_auth
        decoded = fb_auth.verify_id_token(token)
        return {"uid": decoded["uid"], "email": decoded.get("email", ""),
                "name": decoded.get("name", "")}
    except ImportError:
        # firebase_admin not installed — dev mode, accept any token
        import base64, json
        payload = token.split(".")[1] + "=="
        decoded = json.loads(base64.urlsafe_b64decode(payload))
        return {"uid": decoded.get("sub", "dev"), "email": decoded.get("email", "dev@local"),
                "name": "Dev User"}
    except Exception as e:
        raise HTTPException(status_code=401, detail=f"Invalid token: {e}")

# ── Rate limiting (simple in-memory, use Redis in production) ─────────────
_rate_store: dict[str, list[float]] = {}
RATE_LIMIT = int(os.environ.get("RATE_LIMIT_PER_MIN", "60"))

def check_rate_limit(key: str) -> bool:
    """Simple sliding-window rate limiter. 60 requests/minute per key."""
    now = time.time()
    window = _rate_store.get(key, [])
    window = [t for t in window if now - t < 60]
    if len(window) >= RATE_LIMIT:
        return False
    window.append(now)
    _rate_store[key] = window
    return True
