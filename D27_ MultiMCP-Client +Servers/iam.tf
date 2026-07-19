# Service accounts — each service has minimal permissions (principle of least privilege)

resource "google_service_account" "health_mcp_sa" {
  account_id   = "health-mcp-sa"
  display_name = "Health MCP Server Service Account"
}
resource "google_service_account" "agriculture_mcp_sa" {
  account_id   = "agriculture-mcp-sa"
  display_name = "Agriculture MCP Server Service Account"
}
resource "google_service_account" "alerts_mcp_sa" {
  account_id   = "alerts-mcp-sa"
  display_name = "Alerts MCP Server Service Account"
}
resource "google_service_account" "orchestrator_sa" {
  account_id   = "orchestrator-sa"
  display_name = "Orchestrator Service Account"
}

# All services can write logs
resource "google_project_iam_member" "logging" {
  for_each = {
    health       = google_service_account.health_mcp_sa.email
    agriculture  = google_service_account.agriculture_mcp_sa.email
    alerts       = google_service_account.alerts_mcp_sa.email
    orchestrator = google_service_account.orchestrator_sa.email
  }
  project = var.project_id
  role    = "roles/logging.logWriter"
  member  = "serviceAccount:${each.value}"
}

# All services can access Secret Manager
resource "google_project_iam_member" "secrets" {
  for_each = {
    health       = google_service_account.health_mcp_sa.email
    agriculture  = google_service_account.agriculture_mcp_sa.email
    alerts       = google_service_account.alerts_mcp_sa.email
    orchestrator = google_service_account.orchestrator_sa.email
  }
  project = var.project_id
  role    = "roles/secretmanager.secretAccessor"
  member  = "serviceAccount:${each.value}"
}

# Alerts MCP + Orchestrator can write to Cloud SQL
resource "google_project_iam_member" "cloudsql" {
  for_each = {
    alerts       = google_service_account.alerts_mcp_sa.email
    orchestrator = google_service_account.orchestrator_sa.email
  }
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = "serviceAccount:${each.value}"
}

# Orchestrator can invoke all MCP servers (Cloud Run invoker)
resource "google_cloud_run_service_iam_member" "orchestrator_invokes_health" {
  service  = google_cloud_run_v2_service.health_mcp.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.orchestrator_sa.email}"
}
resource "google_cloud_run_service_iam_member" "orchestrator_invokes_agriculture" {
  service  = google_cloud_run_v2_service.agriculture_mcp.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.orchestrator_sa.email}"
}
resource "google_cloud_run_service_iam_member" "orchestrator_invokes_alerts" {
  service  = google_cloud_run_v2_service.alerts_mcp.name
  location = var.region
  role     = "roles/run.invoker"
  member   = "serviceAccount:${google_service_account.orchestrator_sa.email}"
}
