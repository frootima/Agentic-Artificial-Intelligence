#!/bin/bash
# deploy_cloudrun.sh — Deploy all services to Cloud Run
# Usage: ./deploy/deploy_cloudrun.sh your-gcp-project-id asia-south1

set -e
PROJECT_ID=${1:-"your-gcp-project-id"}
REGION=${2:-"asia-south1"}
REGISTRY="$REGION-docker.pkg.dev/$PROJECT_ID/district-ai-platform"

echo "Deploying to Cloud Run in $REGION..."

# Deploy health MCP server
gcloud run deploy health-mcp-server \
  --image="$REGISTRY/health-mcp:latest" \
  --platform=managed \
  --region="$REGION" \
  --port=6271 \
  --memory=512Mi --cpu=1 \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=$PROJECT_ID,TRANSPORT=http" \
  --service-account="health-mcp-sa@$PROJECT_ID.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --quiet
HEALTH_URL=$(gcloud run services describe health-mcp-server --region=$REGION --format='value(status.url)')
echo "Health MCP: $HEALTH_URL"

# Deploy agriculture MCP server
gcloud run deploy agriculture-mcp-server \
  --image="$REGISTRY/agriculture-mcp:latest" \
  --platform=managed \
  --region="$REGION" \
  --port=6272 \
  --memory=512Mi --cpu=1 \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=$PROJECT_ID,TRANSPORT=http" \
  --service-account="agriculture-mcp-sa@$PROJECT_ID.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --quiet
AGRI_URL=$(gcloud run services describe agriculture-mcp-server --region=$REGION --format='value(status.url)')
echo "Agriculture MCP: $AGRI_URL"

# Deploy alerts MCP server
gcloud run deploy alerts-mcp-server \
  --image="$REGISTRY/alerts-mcp:latest" \
  --platform=managed \
  --region="$REGION" \
  --port=6273 \
  --memory=512Mi --cpu=1 \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=$PROJECT_ID,TRANSPORT=http" \
  --service-account="alerts-mcp-sa@$PROJECT_ID.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --quiet
ALERTS_URL=$(gcloud run services describe alerts-mcp-server --region=$REGION --format='value(status.url)')
echo "Alerts MCP: $ALERTS_URL"

# Deploy orchestrator (after MCP servers — it needs their URLs)
gcloud run deploy district-orchestrator \
  --image="$REGISTRY/orchestrator:latest" \
  --platform=managed \
  --region="$REGION" \
  --port=8001 \
  --memory=1Gi --cpu=2 \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=$PROJECT_ID,HEALTH_MCP_URL=${HEALTH_URL}/mcp,AGRICULTURE_MCP_URL=${AGRI_URL}/mcp,ALERTS_MCP_URL=${ALERTS_URL}/mcp" \
  --service-account="orchestrator-sa@$PROJECT_ID.iam.gserviceaccount.com" \
  --no-allow-unauthenticated \
  --quiet
ORCH_URL=$(gcloud run services describe district-orchestrator --region=$REGION --format='value(status.url)')
echo "Orchestrator: $ORCH_URL"

echo ""
echo "=== DEPLOYMENT COMPLETE ==="
echo "Health MCP:      $HEALTH_URL"
echo "Agriculture MCP: $AGRI_URL"
echo "Alerts MCP:      $ALERTS_URL"
echo "Orchestrator:    $ORCH_URL"
echo ""
echo "Update frontend: NEXT_PUBLIC_API_URL=$ORCH_URL"
