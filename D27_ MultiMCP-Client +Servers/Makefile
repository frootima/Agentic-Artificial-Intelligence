# district-ai-platform Makefile
.PHONY: dev build test deploy clean

dev:
	@echo "Starting all 3 MCP servers locally..."
	python services/health-mcp/health_mcp_server.py --transport http --port 6271 &
	python services/agriculture-mcp/agriculture_mcp_server.py --transport http --port 6272 &
	python services/alerts-mcp/alerts_mcp_server.py --transport http --port 6273 &
	@echo "Servers starting on ports 6271, 6272, 6273"
	@echo "Run orchestrator: python agents/langgraph/district_orchestrator.py --district Marathwada"
	@echo "Run autogen:      python agents/autogen/autogen_dc_agents.py --district Marathwada"

dev-docker:
	docker-compose -f deploy/docker-compose.local.yml up --build

test:
	pytest tests/ -v --tb=short

build:
	./deploy/build_and_push.sh $(PROJECT_ID) $(REGION)

deploy:
	./deploy/deploy_cloudrun.sh $(PROJECT_ID) $(REGION)

smoke:
	./tests/smoke_test_gcp.sh $(PROJECT_ID) $(REGION)

clean:
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true

# Usage:
#   make dev                             # local run (no Docker)
#   make test                            # run pytest
#   make build PROJECT_ID=my-gcp-proj   # build + push Docker images
#   make deploy PROJECT_ID=my-gcp-proj  # deploy to Cloud Run
