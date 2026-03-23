# Model Serving API

Base URL: `http://<host>:<port>`  (default: `http://localhost:8080`)

## Endpoints

### `GET /health`
Liveness check.

**Response 200**
```json
{ "status": "ok", "model": "my-model", "version": "1.0.0" }
```

---

### `GET /info`
Return model metadata from `model_card.json`.

**Response 200**
```json
{
  "model_type": "random_forest",
  "trained_at": "2025-01-01T00:00:00Z",
  "metrics": { "f1_weighted": 0.92, "roc_auc": 0.96 },
  "features": ["age", "income", "..."],
  "mlflow_run_id": "abc123"
}
```

---

### `POST /predict`
Single-record inference.

**Request body**
```json
{
  "age": 35,
  "income": 75000,
  "...": "..."
}
```

**Response 200**
```json
{
  "prediction": 1,
  "probability": 0.87,
  "model_version": "1.0.0"
}
```

---

### `POST /predict/batch`
Batch inference (list of records).

**Request body**
```json
[
  { "age": 35, "income": 75000 },
  { "age": 28, "income": 52000 }
]
```

**Response 200**
```json
{
  "predictions": [1, 0],
  "probabilities": [0.87, 0.34],
  "model_version": "1.0.0"
}
```

---

## Error codes

| Code | Meaning |
|------|---------|
| 422  | Validation error — missing or wrong-type input field |
| 500  | Internal server error — check serving logs |
