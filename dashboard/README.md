# ML Lifecycle Dashboard

React + Vite + Tailwind CSS dashboard for the ML Lifecycle Agent.

## Quick Start

```bash
# From project root — starts FastAPI (:8080) + React (:3000) together:
bash scripts/start_dashboard.sh
```

## Manual Setup

```bash
cd dashboard
npm install
npm run dev      # http://localhost:3000
```

FastAPI must be running separately on :8080:

```bash
bash scripts/serve.sh
```

## Pages

| Page | URL | Description |
|---|---|---|
| Pipeline | `/pipeline` | Select stages, pick dataset, run pipeline with live log stream |
| Datasets | `/datasets` | Drag-and-drop upload, schema profiling, null counts, sample rows |
| Experiments | `/experiments` | Sortable MLflow run table, metrics bar chart, param comparison |
| Monitoring | `/monitoring` | Feature drift scores chart, alerts, Evidently HTML reports |
| Predict | `/predict` | Auto-generated form from `feature_schema.json`, probability gauge |

## API Endpoints Added

| Method | Path | Description |
|---|---|---|
| POST | `/pipeline/run` | Start pipeline async, returns `run_id` |
| GET | `/pipeline/status/{run_id}` | Stage statuses and progress |
| WS | `/pipeline/logs/{run_id}` | Live log stream via WebSocket |
| POST | `/datasets/upload` | Upload file → profile summary |
| GET | `/datasets/list` | List files in `data/raw/` |
| GET | `/datasets/profile/{filename}` | Profile an existing file |
| GET | `/experiments` | List MLflow experiments |
| GET | `/experiments/runs` | List runs with metrics |
| GET | `/experiments/runs/{run_id}` | Full run detail |
| GET | `/monitoring/summary` | Latest drift scores |
| POST | `/monitoring/drift` | Run live drift check |
| GET | `/monitoring/alerts` | Active drift alerts |
| GET | `/monitoring/report` | List Evidently HTML reports |
| GET | `/schema` | Feature schema for Predict page |

## Tech Stack

- **Vite 5** + **React 18** + **Tailwind CSS 3**
- **recharts** — bar charts and radial gauge
- **axios** — API calls
- **react-router-dom v6** — client-side routing
