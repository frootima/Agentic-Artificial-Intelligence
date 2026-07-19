# main.tf — District AI Platform: GCP Infrastructure
# Provisions: Cloud Run services + Cloud SQL + Secret Manager + Artifact Registry

terraform {
  required_providers {
    google = { source = "hashicorp/google", version = "~> 5.0" }
  }
}

provider "google" {
  project = var.project_id
  region  = var.region
}

# ── Artifact Registry (Docker image storage) ──────────────────────────────
resource "google_artifact_registry_repository" "district_ai" {
  location      = var.region
  repository_id = "district-ai-platform"
  description   = "Docker images for District AI Platform"
  format        = "DOCKER"
}

# ── Cloud SQL (PostgreSQL) ─────────────────────────────────────────────────
resource "google_sql_database_instance" "district_db" {
  name             = "district-ai-db"
  database_version = "POSTGRES_15"
  region           = var.region
  settings {
    tier = "db-f1-micro"   # cheapest tier for learning
    database_flags { name = "max_connections" value = "100" }
    backup_configuration { enabled = true }
  }
  deletion_protection = false   # set true in real production
}

resource "google_sql_database" "district" {
  name     = "district_ai"
  instance = google_sql_database_instance.district_db.name
}

resource "google_sql_user" "app_user" {
  name     = "district_app"
  instance = google_sql_database_instance.district_db.name
  password = var.db_password
}

# ── Secret Manager ────────────────────────────────────────────────────────
locals {
  secrets = [
    "OPENAI_API_KEY","DATA_GOV_IN_KEY","SUPABASE_URL","SUPABASE_KEY",
    "AGENTOPS_API_KEY","LANGCHAIN_API_KEY","JWT_SECRET",
    "HEALTH_API_KEY","AGRICULTURE_API_KEY","ALERTS_API_KEY",
  ]
}

resource "google_secret_manager_secret" "platform_secrets" {
  for_each  = toset(local.secrets)
  secret_id = each.value
  replication { auto {} }
}

# ── Cloud Run: Health MCP Server ──────────────────────────────────────────
resource "google_cloud_run_v2_service" "health_mcp" {
  name     = "health-mcp-server"
  location = var.region
  template {
    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/district-ai-platform/health-mcp:latest"
      ports { container_port = 6271 }
      resources { limits = { cpu = "1", memory = "512Mi" } }
      env { name = "TRANSPORT" value = "http" }
      env { name = "GOOGLE_CLOUD_PROJECT" value = var.project_id }
    }
    service_account = google_service_account.health_mcp_sa.email
  }
}

# ── Cloud Run: Agriculture MCP Server ────────────────────────────────────
resource "google_cloud_run_v2_service" "agriculture_mcp" {
  name     = "agriculture-mcp-server"
  location = var.region
  template {
    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/district-ai-platform/agriculture-mcp:latest"
      ports { container_port = 6272 }
      resources { limits = { cpu = "1", memory = "512Mi" } }
      env { name = "TRANSPORT" value = "http" }
      env { name = "GOOGLE_CLOUD_PROJECT" value = var.project_id }
    }
    service_account = google_service_account.agriculture_mcp_sa.email
  }
}

# ── Cloud Run: Alerts MCP Server ─────────────────────────────────────────
resource "google_cloud_run_v2_service" "alerts_mcp" {
  name     = "alerts-mcp-server"
  location = var.region
  template {
    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/district-ai-platform/alerts-mcp:latest"
      ports { container_port = 6273 }
      resources { limits = { cpu = "1", memory = "512Mi" } }
      env { name = "TRANSPORT" value = "http" }
      env { name = "GOOGLE_CLOUD_PROJECT" value = var.project_id }
    }
    service_account = google_service_account.alerts_mcp_sa.email
  }
}

# ── Cloud Run: Orchestrator ───────────────────────────────────────────────
resource "google_cloud_run_v2_service" "orchestrator" {
  name     = "district-orchestrator"
  location = var.region
  template {
    containers {
      image = "${var.region}-docker.pkg.dev/${var.project_id}/district-ai-platform/orchestrator:latest"
      ports { container_port = 8001 }
      resources { limits = { cpu = "2", memory = "1Gi" } }
      env { name = "HEALTH_MCP_URL"      value = "https://${google_cloud_run_v2_service.health_mcp.uri}/mcp" }
      env { name = "AGRICULTURE_MCP_URL" value = "https://${google_cloud_run_v2_service.agriculture_mcp.uri}/mcp" }
      env { name = "ALERTS_MCP_URL"      value = "https://${google_cloud_run_v2_service.alerts_mcp.uri}/mcp" }
      env { name = "GOOGLE_CLOUD_PROJECT" value = var.project_id }
    }
    service_account = google_service_account.orchestrator_sa.email
  }
}
