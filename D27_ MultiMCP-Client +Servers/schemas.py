"""
schemas.py — Shared Pydantic schemas used by all 5 services and the frontend.

TEACHING POINT:
  One schema definition, used everywhere:
  - FastAPI validates request/response bodies automatically
  - Frontend TypeScript types are generated from these schemas
  - MCP tool return dicts match these schemas
  - Tests assert against these schemas
"""
from pydantic import BaseModel, Field
from typing import Optional, List
from datetime import datetime
from enum import Enum

class RiskLevel(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH     = "HIGH"
    MODERATE = "MODERATE"
    LOW      = "LOW"
    UNKNOWN  = "UNKNOWN"

class AlertType(str, Enum):
    FOOD_SECURITY  = "FOOD_SECURITY"
    GROUNDWATER    = "GROUNDWATER"
    DRUG_SAFETY    = "DRUG_SAFETY"
    WEATHER        = "WEATHER"
    ESCALATION     = "ESCALATION"
    GENERAL        = "GENERAL"

# ── Health schemas ────────────────────────────────────────────────────────
class DrugAlertResult(BaseModel):
    district:                Optional[str]
    drug:                    str
    manufacturer:            Optional[str]
    total_alerts:            int
    critical_count:          int
    who_flagged:             int
    deadly_contaminant_alerts: int
    source:                  str
    warning:                 Optional[str]

class GroundwaterResult(BaseModel):
    district:        str
    state:           Optional[str]
    total_stations:  int
    alert_level:     RiskLevel
    primary_concern: str
    contamination:   dict

# ── Agriculture schemas ───────────────────────────────────────────────────
class NdviResult(BaseModel):
    district:        str
    primary_crop:    Optional[str]
    ndvi:            float
    ndvi_status:     str
    trend_direction: str
    interpretation:  str
    source:          str

class MandiResult(BaseModel):
    district:                str
    commodity:               Optional[str]
    modal_price_per_quintal: int
    price_trend_pct:         float
    price_alert:             str
    arrivals_tonnes:         Optional[int]
    source:                  str

class WeatherResult(BaseModel):
    district:               str
    rainfall_last_30d_mm:   float
    rainfall_deficit_pct:   float
    avg_max_temperature_c:  float
    climate_risk_level:     RiskLevel
    forecast_7d_rain_mm:    float
    heat_stress_flag:       bool
    source:                 str

class FoodSecurityScore(BaseModel):
    district:        str
    overall_score:   float          # 0-100, higher = more secure
    risk_level:      RiskLevel
    ndvi_signal:     str
    climate_signal:  str
    market_signal:   str
    recommended_action: str

# ── Alerts schemas ────────────────────────────────────────────────────────
class AlertRecord(BaseModel):
    id:          Optional[int]
    session_id:  str
    district:    str
    risk_level:  RiskLevel
    alert_type:  AlertType
    details:     str
    created_at:  Optional[str]
    escalated:   bool = False

class EscalationResult(BaseModel):
    alert_id:        int
    district:        str
    escalated_to:    str    # e.g. "State Agriculture Commissioner"
    escalation_ref:  str    # reference number
    timestamp:       str

# ── District assessment (full synthesis) ─────────────────────────────────
class DistrictAssessmentRequest(BaseModel):
    district: str = Field(..., example="Marathwada")

class DistrictAssessmentResponse(BaseModel):
    district:        str
    overall_risk:    RiskLevel
    session_id:      str
    elapsed_s:       float
    health_summary:  dict
    agriculture_summary: dict
    active_alerts:   int
    alert_logged:    bool
    brief:           str            # full District Collector brief
    agentops_url:    Optional[str]  # link to AgentOps trace
    langsmith_url:   Optional[str]  # link to LangSmith trace

# ── Auth schemas ──────────────────────────────────────────────────────────
class UserProfile(BaseModel):
    uid:        str
    email:      str
    name:       str
    department: Optional[str]   # health | agriculture | alerts | admin
