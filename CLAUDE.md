# CLAUDE.md — ML Lifecycle Agent

This file is loaded automatically by Claude Code at the start of every session.
It provides project context, conventions, and prompt templates for each lifecycle stage.

---

## Project purpose

This repository is an **agentic ML platform** built around Claude's tool-use API.
The agent (`src/agent/lifecycle_agent.py`) receives natural-language instructions from a
data scientist and translates them into concrete pipeline actions: loading data, engineering
features, training models, tuning hyperparameters, packaging, serving, and monitoring.

The project is **not a notebook** — it is production-grade Python designed to run locally
and on AWS, GCP, or Azure without code changes (only config/env var changes).

---

## Folder structure

```
src/
  agent/           # MLLifecycleAgent + tool schemas (one file per lifecycle stage)
  data/            # DataIngester, DataPreprocessor, DataValidator
  features/        # FeatureEngineer, FeatureSelector
  models/          # BaseModel, ModelTrainer, HyperparameterTuner, ModelEvaluator
  deployment/      # ModelPackager, ModelServer (FastAPI), DriftMonitor (Evidently)
  cloud/           # Thin wrappers: S3Client, GCSClient, AzureBlobClient
  utils/           # get_logger(), load_config(), MLflow helpers

pipelines/         # Entry points called by DVC stages (dvc.yaml)
config/            # base.yaml + per-env overrides (local/aws/gcp/azure)
data/              # raw/ → interim/ → processed/  (all DVC-tracked)
models/            # trained/ and deployed/ artifacts (DVC-tracked)
notebooks/         # Exploratory analysis, one subfolder per stage
tests/             # unit/ and integration/ test suites
scripts/           # setup_env.sh, run_pipeline.sh, deploy.sh
docs/              # architecture.md, api.md
```

Key config files:
- `params.yaml` — all pipeline parameters (edit this, not code)
- `dvc.yaml` — DVC pipeline DAG definition
- `config/base.yaml` + `config/{env}.yaml` — environment settings
- `.env` — secrets and credentials (never commit)

---

## How to use this agent — prompt templates by stage

Copy-paste these prompts into Claude Code to drive each lifecycle stage.
Fill in the `<angle bracket>` placeholders before sending.

### Stage 1 — Data ingestion & preprocessing

```
Implement the data ingestion stage for this project.

Data source: <local path or s3://bucket/key or gs://bucket/blob>
File format: <csv | parquet | json | excel>
Target column: <column_name>

Requirements:
- Use DataIngester in src/data/ingestion.py to load the data
- Use DataValidator in src/data/validation.py to check schema and missing value thresholds
- Use DataPreprocessor in src/data/preprocessing.py for cleaning and train/val/test splitting
- Write processed splits to data/interim/ as parquet files
- Log a summary (row count, column count, missing %, class balance) using the logger
- All parameters must come from params.yaml — do not hardcode values
```

### Stage 2 — EDA & feature engineering

```
Implement the EDA and feature engineering stage.

Input data: data/interim/train.parquet
Target column: <column_name>

Requirements:
- Profile distributions, correlations, and missing values
- Generate and save plots to notebooks/01_eda/ (matplotlib/seaborn, no display calls)
- Implement FeatureEngineer in src/features/engineering.py:
  - Polynomial features if params.features.polynomial_degree > 1
  - Datetime decomposition for any datetime columns detected
- Implement FeatureSelector in src/features/selection.py using params.features.selection_method
- Write selected feature sets to data/processed/ as parquet files
- Log selected feature names and importance scores
```

### Stage 3 — Model training & hyperparameter tuning

```
Implement model training and hyperparameter tuning.

Model type: <random_forest | xgboost | lightgbm | logistic_regression | linear_regression>
Scoring metric: <f1_weighted | roc_auc | accuracy | rmse | r2>

Requirements:
- Implement ModelTrainer in src/models/trainer.py
- Implement HyperparameterTuner in src/models/tuner.py using Optuna
  - Add a search space for <model_type> in SEARCH_SPACES dict
- Implement ModelEvaluator in src/models/evaluator.py:
  - Confusion matrix saved as CSV for DVC plots
  - ROC curve saved as CSV for DVC plots
  - metrics.json written to models/trained/
- Log all params, metrics, and the model artifact to MLflow
- Use the start_run() context manager from src/utils/mlflow_utils.py
- All CV folds and trial counts come from params.yaml
```

### Stage 4 — Deployment & monitoring

```
Implement model packaging, serving, and drift monitoring.

Requirements:
- Implement ModelPackager in src/deployment/packager.py:
  - Serialise model.pkl and preprocessor.pkl with joblib
  - Write feature_schema.json (column names + dtypes)
  - Write model_card.json (metrics, model_type, training timestamp, MLflow run ID)
- Implement ModelServer in src/deployment/serving.py as a FastAPI app:
  - GET /health — liveness
  - GET /info — model_card.json contents
  - POST /predict — single record
  - POST /predict/batch — list of records
  - Validate inputs against feature_schema.json
- Implement DriftMonitor in src/deployment/monitoring.py using Evidently:
  - DataDriftPreset + DataQualityPreset
  - Alert (log WARNING) when fraction of drifted features > config.monitoring.drift_threshold
  - Save HTML report to experiments/drift_reports/
```

### Utility / cross-cutting prompts

```
# Implement configuration loading
Implement load_config() in src/utils/config.py.
It must merge config/base.yaml with config/{env}.yaml using deep merge,
substitute ${VAR} placeholders from os.environ, and return a typed
Config object using Pydantic.

# Implement logging
Implement get_logger() and configure_logging() in src/utils/logging.py using Loguru.
In 'text' format: human-readable with colours.
In 'json' format: one JSON object per line (for cloud log aggregation).
Log level comes from config.logging.level.

# Write tests for <module>
Write pytest unit tests for src/<module>.py.
- Use fixtures for sample data
- Mock external dependencies (cloud clients, MLflow) with pytest-mock
- Cover the happy path and at least two edge cases per public method
- Tests live in tests/unit/test_<module>/test_<module>.py
```

---

## Coding standards

### Python
- **Python 3.10+** — use `match`, `X | Y` union types, `from __future__ import annotations`
- **Type hints on every function signature** — mypy strict mode must pass
- **No mutable default arguments**
- **No bare `except:`** — always catch specific exception types

### Naming conventions
| Kind | Convention | Example |
|---|---|---|
| Module | `snake_case` | `ingestion.py` |
| Class | `PascalCase` | `DataIngester` |
| Function / method | `snake_case` | `fit_transform()` |
| Constant | `UPPER_SNAKE` | `SEARCH_SPACES` |
| Private method | `_snake_case` | `_read_local()` |
| Config keys | `snake_case` | `fill_strategy` |

### Logging
- Use `get_logger(__name__)` from `src.utils.logging` — never use `print()` or the stdlib `logging` module directly
- Log at the start and end of every major operation with key metrics as keyword args:
  ```python
  logger.info("Preprocessing complete", rows=len(df), dropped=n_dropped)
  ```
- Use `logger.debug` for intermediate steps, `logger.warning` for non-fatal issues, `logger.error` before raising

### Error handling
- Raise domain-specific exceptions (define them in each module's `__init__.py` when implemented)
- Always log the error before re-raising
- Never swallow exceptions silently

### File I/O
- Always use `pathlib.Path`, never string concatenation for paths
- Write intermediate data as **Parquet** (not CSV) for type safety and compression
- Use `joblib.dump` / `joblib.load` for model serialisation

---

## Cloud and local environment notes

### Switching environments
Set the `ENVIRONMENT` env var (or edit `config/base.yaml`):
```bash
ENVIRONMENT=aws python -m pipelines.training_pipeline
```
The config loader merges `config/base.yaml` + `config/{ENVIRONMENT}.yaml` automatically.

### Local
- MLflow: `mlflow server --backend-store-uri sqlite:///experiments/mlflow.db`
- DVC remote: not required — artifacts stay in `data/` and `models/`
- No cloud credentials needed

### AWS
- Set `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_S3_BUCKET` in `.env`
- DVC remote: `dvc remote add -d myremote s3://$AWS_S3_BUCKET/dvc-store`
- MLflow can run on EC2 or be replaced with SageMaker Experiments

### GCP
- Set `GOOGLE_APPLICATION_CREDENTIALS` (path to service account JSON) and `GCS_BUCKET`
- DVC remote: `dvc remote add -d myremote gs://$GCS_BUCKET/dvc-store`
- MLflow can run on Cloud Run or be replaced with Vertex AI Experiments

### Azure
- Set `AZURE_STORAGE_ACCOUNT`, `AZURE_STORAGE_KEY`, `AZURE_CONTAINER_NAME`
- DVC remote: `dvc remote add -d myremote azure://$AZURE_CONTAINER_NAME/dvc-store`
- MLflow can run on Azure Container Instances or be replaced with Azure ML

### Adding a new cloud backend
1. Create `src/cloud/<provider>/` with a client class following the `S3Client` interface
2. Add a `config/<provider>.yaml` override file
3. Update `DataIngester._read_cloud()` to dispatch on the new URI scheme
4. Update `dvc remote add` docs in `scripts/setup_env.sh`

---

## DVC cheat sheet

```bash
dvc repro                  # run all stale stages
dvc repro train            # run only the train stage
dvc metrics show           # show metrics.json values
dvc metrics diff           # compare metrics to last commit
dvc plots show             # open confusion matrix / ROC in browser
dvc push                   # push cached artifacts to remote
dvc pull                   # fetch cached artifacts from remote
```

## MLflow cheat sheet

```bash
mlflow ui                               # open tracking UI at :5000
mlflow models serve -m "runs:/<id>/model" --port 8080   # quick serve
mlflow gc                               # clean up deleted runs
```

---

## Dashboard (added 2026-03-23)

A React + Vite + Tailwind CSS dashboard lives in `dashboard/`. It connects to the FastAPI server on `:8080`.

### Starting both servers

```bash
bash scripts/start_dashboard.sh   # FastAPI :8080 + React :3000
```

Or separately:
```bash
bash scripts/serve.sh             # FastAPI only
cd dashboard && npm run dev       # React only
```

### New API routers (src/deployment/routers/)

| Router | Key endpoints |
|---|---|
| `pipeline.py` | `POST /pipeline/run`, `GET /pipeline/status/{id}`, `WS /pipeline/logs/{id}` |
| `datasets.py` | `POST /datasets/upload`, `GET /datasets/list`, `GET /datasets/profile/{filename}` |
| `experiments.py` | `GET /experiments`, `GET /experiments/runs`, `GET /experiments/runs/{run_id}` |
| `monitoring.py` | `GET /monitoring/summary`, `POST /monitoring/drift`, `GET /monitoring/alerts`, `GET /monitoring/report` |

A `GET /schema` endpoint was also added to `server.py` — returns feature names, dtypes, and task type for the Predict page auto-form.

### Dashboard pages

| Page | Route | What it does |
|---|---|---|
| Pipeline | `/pipeline` | Stage selector, dataset picker, live WebSocket log stream, per-stage progress |
| Datasets | `/datasets` | Drag-and-drop upload, schema/null/dtype profiling, 5-row sample |
| Experiments | `/experiments` | Sortable MLflow run table, metrics bar chart, param detail panel |
| Monitoring | `/monitoring` | Horizontal drift score bar chart (drifted = amber), alerts, HTML report links |
| Predict | `/predict` | Auto-generated form from `/schema`, radial probability gauge |

### Current model state (after 2026-03-23 pipeline run)

- Model: **XGBoostAdapter** — 20 Optuna trials
- Features: 14 (mutual_info selection)
- Test F1: 0.7207 | Test ROC-AUC: 0.7036
- Drift: 7.1% (no alert, threshold=10%)
- Test suite: **239 passed, 2 skipped**

### CORS

CORS is enabled in `server.py` for `http://localhost:3000` and `http://127.0.0.1:3000`. The React frontend calls the API directly at `http://localhost:8080` (no proxy).

### Serve script fix

`scripts/serve.sh` had bash 3.2 incompatibility (`^^`/`,,` case expansion). Fixed using `tr '[:lower:]' '[:upper:]'`.
