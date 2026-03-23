# ML Lifecycle Agent

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://python.org)
[![FastAPI](https://img.shields.io/badge/FastAPI-0.110%2B-009688?logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![React](https://img.shields.io/badge/React-18-61DAFB?logo=react&logoColor=black)](https://react.dev)
[![MLflow](https://img.shields.io/badge/MLflow-2.12%2B-0194E2?logo=mlflow&logoColor=white)](https://mlflow.org)
[![DVC](https://img.shields.io/badge/DVC-3.40%2B-945DD6?logo=dvc&logoColor=white)](https://dvc.org)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.x-337AB7)](https://xgboost.readthedocs.io)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A **production-grade, agentic ML platform** powered by Claude's tool-use API. One command takes you from raw CSV to a live prediction API — with experiment tracking, drift monitoring, and a React dashboard included.

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        ML Lifecycle Agent                           │
│                                                                     │
│  ┌───────────┐    ┌───────────┐    ┌───────────┐    ┌───────────┐  │
│  │  Stage 1  │    │  Stage 2  │    │  Stage 3  │    │  Stage 4  │  │
│  │  Ingest   │───▶│  Feature  │───▶│   Train   │───▶│  Deploy   │  │
│  │           │    │  Eng.     │    │   Tune    │    │  Monitor  │  │
│  └───────────┘    └───────────┘    └───────────┘    └───────────┘  │
│       │                │                │                │          │
│  data/raw/        data/processed/  models/trained/  models/serving/│
│  data/interim/    reports/eda/     mlruns/          FastAPI :8080  │
│                                    reports/models/                  │
└─────────────────────────────────────────────────────────────────────┘
         │                                              │
         ▼                                              ▼
   DVC (data & model                        React Dashboard :3000
   versioning + remote                      ├── Pipeline runner
   storage: S3/GCS/Azure)                   ├── Dataset profiler
                                            ├── MLflow experiments
         │                                  ├── Drift monitoring
         ▼                                  └── Live predictions
   MLflow (experiment
   tracking + model
   registry)
```

---

## Tech Stack

| Layer | Technology |
|---|---|
| Agent / Orchestration | [Claude API](https://docs.anthropic.com) (tool-use) + Python |
| Pipeline versioning | [DVC](https://dvc.org) |
| Experiment tracking | [MLflow](https://mlflow.org) |
| Hyperparameter tuning | [Optuna](https://optuna.org) |
| Model training | scikit-learn, XGBoost, LightGBM |
| Drift monitoring | [Evidently](https://evidentlyai.com) |
| API server | [FastAPI](https://fastapi.tiangolo.com) + Uvicorn |
| Dashboard | React 18, Vite, Tailwind CSS, Recharts |
| Cloud storage | AWS S3 / GCP GCS / Azure Blob |

---

## Quick Start

### 1. Clone and install

```bash
git clone https://github.com/spallepangi/ml-lifecycle-agent.git
cd ml-lifecycle-agent

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Configure environment

```bash
cp .env.example .env
# Edit .env — add your ANTHROPIC_API_KEY
```

### 3. Run the full pipeline (sample churn dataset)

```bash
# Using the CLI
python -m src.agent.cli run --source data/raw/sample.csv --target churn

# Or using DVC
dvc repro
```

### 4. Start the dashboard

```bash
bash scripts/start_dashboard.sh
# FastAPI  → http://localhost:8080
# Dashboard → http://localhost:3000
```

### 5. Serve predictions only

```bash
bash scripts/serve.sh
# API → http://localhost:8080
```

---

## Project Structure

```
ml-lifecycle-agent/
│
├── src/
│   ├── agent/
│   │   ├── orchestrator.py      # MLLifecycleAgent — chains all stages
│   │   ├── lifecycle_agent.py   # Claude tool-use agent
│   │   ├── cli.py               # Typer CLI entry point
│   │   └── tools/               # Tool schemas per stage
│   │
│   ├── data/
│   │   ├── ingester.py          # Load CSV/Parquet/JSON from local or cloud
│   │   ├── validator.py         # Schema + null threshold checks
│   │   └── preprocessor.py     # Scaling, encoding, train/val/test split
│   │
│   ├── features/
│   │   ├── eda.py               # Distributions, correlations, plots
│   │   ├── engineer.py          # Polynomial, datetime, interaction features
│   │   └── selector.py          # Mutual info / RFECV / variance filtering
│   │
│   ├── models/
│   │   ├── trainer.py           # Fit + cross-validate any adapter
│   │   ├── tuner.py             # Optuna hyperparameter search
│   │   ├── evaluator.py         # Metrics, confusion matrix, ROC, SHAP
│   │   └── _adapters.py         # sklearn / XGBoost / LightGBM wrappers
│   │
│   ├── deployment/
│   │   ├── packager.py          # Serialise bundle (model + schema + card)
│   │   ├── server.py            # FastAPI app (predict + dashboard routers)
│   │   ├── monitor.py           # Evidently drift checks + HTML reports
│   │   └── routers/
│   │       ├── pipeline.py      # POST /pipeline/run, WS /pipeline/logs
│   │       ├── datasets.py      # POST /datasets/upload, GET /datasets/profile
│   │       ├── experiments.py   # GET /experiments/runs (MLflow proxy)
│   │       └── monitoring.py    # GET /monitoring/summary, POST /monitoring/drift
│   │
│   ├── cloud/
│   │   ├── aws/s3_client.py
│   │   ├── gcp/gcs_client.py
│   │   └── azure/blob_client.py
│   │
│   └── utils/
│       ├── logging.py           # Loguru BoundLogger (text + JSON modes)
│       ├── config.py            # YAML config loader with env-var substitution
│       └── mlflow_utils.py      # start_run(), log_model(), get_best_run()
│
├── pipelines/                   # DVC stage entry points
│   ├── ingest.py
│   ├── features.py
│   ├── train.py
│   └── deploy.py
│
├── dashboard/                   # React + Vite + Tailwind frontend
│   ├── src/
│   │   ├── pages/               # Pipeline, Datasets, Experiments, Monitoring, Predict
│   │   ├── components/          # Sidebar, StatusBar
│   │   └── api/client.js        # Axios API wrappers
│   └── README.md
│
├── config/
│   ├── base.yaml                # Default configuration
│   ├── local.yaml               # Local overrides
│   ├── aws.yaml / gcp.yaml / azure.yaml
│
├── tests/
│   ├── unit/                    # Fast isolated tests
│   └── integration/             # Full pipeline smoke tests
│
├── scripts/
│   ├── setup_env.sh             # Bootstrap venv + install
│   ├── run_pipeline.sh          # dvc repro wrapper
│   ├── serve.sh                 # FastAPI only
│   ├── start_dashboard.sh       # FastAPI + React together
│   └── deploy.sh                # Cloud deploy helper
│
├── dvc.yaml                     # Pipeline DAG (4 stages)
├── params.yaml                  # All tunable parameters
└── .env.example                 # Environment variable template
```

---

## CLI Usage

```bash
# Run the full 4-stage pipeline
python -m src.agent.cli run \
  --source data/raw/mydata.csv \
  --target churn \
  --model xgboost \
  --trials 30

# Run individual stages
python -m src.agent.cli ingest  --source data/raw/mydata.csv --target churn
python -m src.agent.cli eda
python -m src.agent.cli train   --model lightgbm --trials 20
python -m src.agent.cli deploy

# Check pipeline artifact status
python -m src.agent.cli status

# Override any params.yaml key inline
python -m src.agent.cli run \
  --override training.model_type=xgboost \
  --override tuning.n_trials=50 \
  --override preprocessing.scale_method=minmax
```

---

## Dashboard

Start both servers with a single command:

```bash
bash scripts/start_dashboard.sh
```

| Page | URL | Description |
|---|---|---|
| **Pipeline** | `/pipeline` | Select stages, pick dataset, run with live WebSocket log stream |
| **Datasets** | `/datasets` | Drag-and-drop upload, schema profiling, null counts, sample rows |
| **Experiments** | `/experiments` | Sortable MLflow run table, metrics bar chart, param comparison |
| **Monitoring** | `/monitoring` | Feature drift scores, alert banners, Evidently HTML report links |
| **Predict** | `/predict` | Auto-generated form from feature schema, probability gauge |

---

## API Reference

### Model Serving

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness + model version info |
| `GET` | `/schema` | Feature names, dtypes, task type |
| `GET` | `/metrics` | Request counts, error rate, avg latency |
| `POST` | `/predict` | Single-record inference |
| `POST` | `/predict/batch` | Batch inference (list of records) |

**Predict request:**
```json
POST /predict
{
  "features": {
    "tenure_months": 24.0,
    "monthly_charges": 65.5,
    "contract_type": 1.0,
    "total_charges": 1572.0
  }
}
```

**Response:**
```json
{
  "prediction": "0",
  "probability": 0.937,
  "model_version": "20260323T232519Z",
  "model_type": "XGBoostAdapter"
}
```

### Pipeline

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/pipeline/run` | Start pipeline stages async, returns `run_id` |
| `GET` | `/pipeline/runs` | List all pipeline runs |
| `GET` | `/pipeline/status/{run_id}` | Stage-by-stage progress |
| `WS` | `/pipeline/logs/{run_id}` | Real-time log stream |

### Datasets

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/datasets/upload` | Upload CSV/Parquet/JSON → profile |
| `GET` | `/datasets/list` | List files in `data/raw/` |
| `GET` | `/datasets/profile/{filename}` | Shape, dtypes, nulls, sample rows |

### Experiments

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/experiments` | List MLflow experiments with run counts |
| `GET` | `/experiments/runs` | All runs with metrics and params |
| `GET` | `/experiments/runs/{run_id}` | Full run detail |

### Monitoring

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/monitoring/summary` | Latest drift scores per feature |
| `POST` | `/monitoring/drift` | Run live drift check (Evidently) |
| `GET` | `/monitoring/alerts` | Active drift alerts |
| `GET` | `/monitoring/report` | List Evidently HTML report files |

---

## Adding Your Own Dataset

1. Drop your CSV into `data/raw/mydataset.csv`

2. Update `params.yaml`:
   ```yaml
   data:
     source: data/raw/mydataset.csv
     target_column: my_target
   training:
     model_type: xgboost   # random_forest | xgboost | lightgbm | logistic_regression
     scoring_metric: f1_weighted
   ```

3. Run the pipeline:
   ```bash
   python -m src.agent.cli run \
     --source data/raw/mydataset.csv \
     --target my_target
   ```

4. Open the dashboard to explore results: `http://localhost:3000`

**Supported formats:** CSV, Parquet, JSON, Excel  
**Supported tasks:** Binary classification, multi-class classification, regression (auto-detected)  
**Supported models:** `random_forest`, `xgboost`, `lightgbm`, `logistic_regression`, `linear_regression`

---

## Configuration

All pipeline behaviour is controlled by `params.yaml`. Key sections:

```yaml
data:
  test_size: 0.2          # train/val/test split ratios
  val_size: 0.1
  random_state: 42

preprocessing:
  scale_method: standard  # standard | minmax | robust | none
  fill_strategy: median   # median | mean | most_frequent | none
  outlier_method: iqr     # iqr | zscore | none

features:
  selection_method: mutual_info   # mutual_info | rfecv | variance
  max_features: 50
  polynomial_degree: 1            # set to 2 for interaction features

training:
  model_type: xgboost
  cv_folds: 5
  scoring_metric: f1_weighted

tuning:
  enabled: true
  n_trials: 20            # Optuna trials

monitoring:
  drift_threshold: 0.1    # alert when >10% of features drift
```

Switch cloud environments with the `ENVIRONMENT` variable:
```bash
ENVIRONMENT=aws python -m src.agent.cli run ...
```

---

## Running Tests

```bash
# All tests
pytest tests/ -v

# Unit tests only (fast, no pipeline required)
pytest tests/unit/ -v

# Integration tests (runs full pipeline)
pytest tests/integration/ -v

# With coverage
pytest tests/ --cov=src --cov-report=html
open htmlcov/index.html
```

**Current status:** 239 passed, 2 skipped — 65% coverage

---

## Cloud Deployment

### AWS
```bash
export AWS_ACCESS_KEY_ID=...
export AWS_SECRET_ACCESS_KEY=...
export AWS_S3_BUCKET=my-bucket
dvc remote add -d myremote s3://$AWS_S3_BUCKET/dvc-store
ENVIRONMENT=aws python -m src.agent.cli run
```

### GCP
```bash
export GOOGLE_APPLICATION_CREDENTIALS=/path/to/service-account.json
export GCS_BUCKET=my-bucket
dvc remote add -d myremote gs://$GCS_BUCKET/dvc-store
ENVIRONMENT=gcp python -m src.agent.cli run
```

### Azure
```bash
export AZURE_STORAGE_ACCOUNT=myaccount
export AZURE_STORAGE_KEY=...
export AZURE_CONTAINER_NAME=ml-data
dvc remote add -d myremote azure://$AZURE_CONTAINER_NAME/dvc-store
ENVIRONMENT=azure python -m src.agent.cli run
```

---

## Contributing

1. Fork the repository
2. Create a feature branch: `git checkout -b feature/my-feature`
3. Make your changes, following the coding standards in [CLAUDE.md](CLAUDE.md)
4. Run tests: `pytest tests/ -v`
5. Commit: `git commit -m "feat: add my feature"`
6. Push and open a PR

**Coding standards** (enforced via mypy strict + ruff):
- Python 3.10+ with full type hints
- `get_logger(__name__)` from `src.utils.logging` — no `print()`, no stdlib `logging`
- All pipeline parameters via `params.yaml` — no hardcoded values
- Parquet for intermediate data, joblib for model serialisation

---

## License

MIT — see [LICENSE](LICENSE) for details.
