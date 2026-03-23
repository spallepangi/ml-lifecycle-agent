# Architecture

## Overview

```
User prompt
    │
    ▼
MLLifecycleAgent  (src/agent/lifecycle_agent.py)
    │   Anthropic Claude API (tool_use)
    ├──► ingest_data   → src/data/{ingestion, preprocessing, validation}
    ├──► run_eda       → src/features/{engineering, selection}
    ├──► train_model   → src/models/{trainer, tuner, evaluator}  + MLflow
    └──► deploy_model  → src/deployment/{packager, serving, monitoring}
```

## Data Flow

```
Raw source (local / S3 / GCS / Azure)
    │  DataIngester
    ▼
data/raw/dataset.csv           ← DVC cached
    │  DataPreprocessor
    ▼
data/interim/{train,val,test}.parquet   ← DVC cached
    │  FeatureEngineer + FeatureSelector
    ▼
data/processed/{train,val,test}_features.parquet  ← DVC cached
    │  ModelTrainer + HyperparameterTuner
    ▼
models/trained/{model.pkl, metrics.json}  ← DVC cached, MLflow logged
    │  ModelPackager
    ▼
models/deployed/bundle/
    │  ModelServer (FastAPI)
    ▼
HTTP endpoint  /predict
    │  DriftMonitor (Evidently)
    ▼
experiments/drift_reports/
```

## Key Design Decisions

- **DVC stages** are the source of truth for the pipeline DAG. Edit `dvc.yaml` to add/remove stages.
- **params.yaml** is the single knob for pipeline parameters — no need to change code.
- **MLflow** tracks every training run. The best run can be promoted to the Model Registry.
- **Cloud storage** is abstracted behind thin client wrappers — swap backends by changing `config/{env}.yaml`.
- **The agent** (Claude) orchestrates stages via tool calls; each tool is a thin adapter over the pipeline code.
