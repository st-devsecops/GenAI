# SRE AI Agent

An AI-assisted site reliability engineering investigation app. It combines
live metrics, logs, and (optionally) operational knowledge to return an
evidence-backed incident summary, likely causes, and recommended next steps.

## What it does

- Accepts natural-language investigation requests with environment, service,
  search-mode, and time-range filters.
- Uses a FastAPI and LangGraph backend to plan investigations and gather
  read-only evidence from Prometheus, Elasticsearch, and optionally Kubernetes
  MCP servers.
- Can retrieve runbooks and prior knowledge from Qdrant when RAG is enabled.
- Returns findings, evidence coverage, metric summaries, and native metric
  charts to the React UI.
- Keeps the backend API key in the UI's server-side Express proxy rather than
  exposing it in browser code.

An investigation can only use data available from the configured services. The
backend does not make changes to monitored systems.

## Repository layout

| Path | Purpose |
| --- | --- |
| [`ai-backend/`](./ai-backend/) | FastAPI investigation API, LangGraph workflow, MCP clients, and unit/integration tests |
| [`ai-ui/`](./ai-ui/) | React + TypeScript UI, Express proxy, and UI tests |
| [`elk-mcp/es-mcp/`](./elk-mcp/es-mcp/) | Elasticsearch MCP server source and container build |
| [`elk-mcp/es-mcp-1/`](./elk-mcp/es-mcp-1/) | Elasticsearch MCP Kubernetes manifests |
| [`prometheus-mcp/`](./prometheus-mcp/) | Prometheus MCP deployment values |
| [`k8-mcp/`](./k8-mcp/) | Kubernetes MCP deployment values and read-only RBAC |
| [`qdrant-vector/`](./qdrant-vector/) | Qdrant Helm chart and deployment values |

## Architecture

```text
Browser
  └── React UI + Express proxy
        └── FastAPI / LangGraph backend
              ├── Prometheus MCP ── metrics
              ├── Elasticsearch MCP ── logs
              ├── Kubernetes MCP ── current cluster state (optional)
              ├── Qdrant ── runbook retrieval (optional)
              └── LLM endpoint ── investigation analysis
```

The backend exposes `POST /api/v1/investigate`. Its authenticated companion
endpoint `GET /mcp/tools` reports discovered MCP tools. `GET /healthz` is a
liveness check; `GET /readyz` checks backend configuration and MCP readiness.
The UI is served at `http://localhost:5173` in development, with its local
proxy at `http://localhost:8787`.

## Run locally

### Prerequisites

- Python 3.12 and pip
- Node.js 20 or newer and npm
- Reachable Prometheus and Elasticsearch MCP endpoints and a configured
  OpenAI-compatible LLM endpoint
- Optional: a Kubernetes MCP endpoint and Qdrant/embedding service

### Start the backend

In a terminal, configure the required backend environment variables. Use real
endpoints and credentials from your approved secret manager or local
environment; do not commit credentials.

```sh
cd ai-backend
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

export API_AUTH_KEYS='{"local":"replace-with-a-random-key-at-least-32-characters"}'
export PROMETHEUS_MCP_URL="http://localhost:8081/mcp"
export ELASTICSEARCH_MCP_URL="http://localhost:8500/mcp"
export LLM_BASE_URL="https://your-approved-llm-endpoint"
export LLM_API_KEY="your-llm-api-key"
export LLM_MODEL="your-llm-model"

uvicorn app.main:app --host 0.0.0.0 --port 8080
```

`API_AUTH_KEYS` is a JSON object mapping client names to API keys; each key
must contain at least 32 characters. The Prometheus MCP URL must be an
absolute HTTP(S) URL ending in `/mcp`. The example MCP addresses assume the
services are already running locally or forwarded to those ports. Add
`KUBERNETES_MCP_URL` to enable Kubernetes investigations. RAG is disabled by
default; see the backend documentation for Qdrant and embedding configuration.

### Start the UI

In a second terminal:

```sh
cd ai-ui
npm ci
cp .env.example .env
```

Edit `.env` to set `BACKEND_BASE_URL` to the backend root (for example
`http://localhost:8080`) and `SRE_API_KEY` to the same API key configured in
`API_AUTH_KEYS`. Do not add `/api/v1/investigate` to `BACKEND_BASE_URL`.
Then start the UI and proxy:

```sh
npm run dev
```

Open <http://localhost:5173>. The proxy forwards investigations to the backend
and sends the API key server-side.

## Tests and builds

Backend tests use Python's built-in unittest runner and mock remote services:

```sh
cd ai-backend
python -m pip install -r requirements-core.txt
python -m unittest discover -s tests/unit -t . -v
python -m unittest discover -s tests/integration -t . -v
```

UI proxy tests and production build:

```sh
cd ai-ui
npm ci
npm test
npm run build
```

## Deployment and configuration

This repository includes Kubernetes resources and deployment values, but they
require environment-specific endpoints, image references, and secrets. Review
the component deployment guides before applying manifests:

- [Backend production guide](./ai-backend/README-PRODUCTION.md)
- [Backend MCP/API guide](./ai-backend/README.md)
- [UI setup and deployment guide](./ai-ui/README.md)
- [UI Kubernetes guide](./ai-ui/k8s/README.md)

Replace template values and provide credentials through your secret manager.
Do not commit real API keys, tokens, or passwords. Protect any externally
reachable UI/API with your organization's authenticated ingress and TLS.
