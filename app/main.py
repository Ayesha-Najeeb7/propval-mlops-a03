"""
PropVal Analytics — FastAPI inference service (Milestone 2 / Milestone 3)
========================================================================
Serves the Airflow-promoted champion model with:

  * lifespan model loading (fail fast when the artifact is missing)
  * six contract endpoints: /health, /predict, /predict/batch, /model/info,
    /stats, /model/reload
  * Pydantic v2 validation (HTTP 422 on malformed / out-of-range input)
  * asynchronous audit logging via BackgroundTasks -> artifacts/prediction_log.jsonl
  * INFERENCE_MODE=local (in-process joblib) or sagemaker (boto3 endpoint proxy)

Run locally:
    uvicorn app.main:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import BackgroundTasks, FastAPI, HTTPException, status

from app.config import Settings, get_settings
from app.schemas import (
    FEATURE_NAMES,
    BatchPredictionRequest,
    BatchPredictionResponse,
    BatchSummary,
    HealthResponse,
    HousingFeatures,
    ModelInfoResponse,
    PredictionResponse,
    ReloadResponse,
    ServingStats,
    StatsResponse,
)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO"),
    format="%(asctime)s | %(levelname)-8s | %(name)s | %(message)s",
)
logger = logging.getLogger("propval.api")


# --------------------------------------------------------------------------- #
# Model registry held in memory (hot-reloadable)
# --------------------------------------------------------------------------- #
class ModelStore:
    """Thread-safe holder for the in-memory champion model + metadata."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._lock = threading.Lock()
        self.model: Any = None
        self.metadata: Dict[str, Any] = {}

    @property
    def model_version(self) -> str:
        return str(self.metadata.get("model_version", "unknown"))

    @property
    def is_loaded(self) -> bool:
        return self.model is not None or self.settings.is_sagemaker_mode

    def load(self) -> str:
        """(Re)load model.joblib + metrics.json from disk. Returns the version."""
        s = self.settings
        with self._lock:
            metadata: Dict[str, Any] = {}
            if s.metadata_path.exists():
                metadata = json.loads(s.metadata_path.read_text(encoding="utf-8"))
            else:
                logger.warning("Champion metadata '%s' not found.", s.metadata_path)

            if s.is_sagemaker_mode:
                # Remote inference: no local model object required.
                self.model = None
                metadata.setdefault("model_family", "SageMakerEndpoint")
                metadata.setdefault("model_version", "sagemaker")
                self.metadata = metadata
                logger.info(
                    "INFERENCE_MODE=sagemaker -> endpoint '%s' in region '%s'",
                    s.sagemaker_endpoint_name,
                    s.aws_region,
                )
                return self.model_version

            if not s.model_path.exists():
                msg = (
                    f"Champion model artifact not found at '{s.model_path}'. "
                    "Train the baseline first: python include/ml/train.py "
                    "--data-path data/baseline_train.csv --model-name ridge "
                    "--output-path artifacts/champion/model.joblib"
                )
                logger.error(msg)
                raise RuntimeError(msg)

            self.model = joblib.load(s.model_path)
            self.metadata = metadata or {"model_version": "unknown"}
            logger.info(
                "Loaded champion model v%s (%s) from '%s'",
                self.model_version,
                self.metadata.get("model_family", "unknown"),
                s.model_path,
            )
            return self.model_version

    # ---------------- inference ---------------- #
    def predict(self, rows: List[List[float]]) -> List[float]:
        if self.settings.is_sagemaker_mode:
            return self._predict_sagemaker(rows)
        if self.model is None:
            raise HTTPException(
                status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
                detail="Model is not loaded.",
            )
        frame = pd.DataFrame(rows, columns=FEATURE_NAMES)
        preds = self.model.predict(frame)
        return [float(p) for p in preds]

    def _predict_sagemaker(self, rows: List[List[float]]) -> List[float]:
        s = self.settings
        if not s.sagemaker_endpoint_name:
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail="INFERENCE_MODE=sagemaker but SAGEMAKER_ENDPOINT_NAME is unset.",
            )
        try:
            import boto3  # imported lazily so local mode needs no AWS SDK
        except ImportError as exc:  # pragma: no cover
            raise HTTPException(
                status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                detail=f"boto3 is required for sagemaker mode: {exc}",
            ) from exc

        client = boto3.client("sagemaker-runtime", region_name=s.aws_region)
        payload = json.dumps({"instances": rows})
        try:
            response = client.invoke_endpoint(
                EndpointName=s.sagemaker_endpoint_name,
                ContentType="application/json",
                Accept="application/json",
                Body=payload.encode("utf-8"),
            )
            body = json.loads(response["Body"].read().decode("utf-8"))
        except Exception as exc:  # pragma: no cover - network dependent
            logger.exception("SageMaker invocation failed")
            raise HTTPException(
                status_code=status.HTTP_502_BAD_GATEWAY,
                detail=f"SageMaker endpoint invocation failed: {exc}",
            ) from exc

        if isinstance(body, dict):
            body = body.get("predictions", body.get("prediction", []))
        if isinstance(body, (int, float)):
            body = [body]
        return [float(v) for v in body]


# --------------------------------------------------------------------------- #
# Audit logging (BackgroundTasks) + serving statistics
# --------------------------------------------------------------------------- #
_LOG_LOCK = threading.Lock()


def append_audit_log(log_path: Path, entry: Dict[str, Any]) -> None:
    """Append one JSON line to the prediction audit log (runs in background)."""
    try:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(entry)
        with _LOG_LOCK:
            with log_path.open("a", encoding="utf-8") as fh:
                fh.write(line + "\n")
    except Exception:  # never let logging break the API
        logger.exception("Failed to append prediction audit log entry")


def read_serving_stats(log_path: Path) -> ServingStats:
    """Derive total predictions served and mean latency from the audit log."""
    total_predictions = 0
    entries = 0
    latencies: List[float] = []
    if log_path.exists():
        with log_path.open("r", encoding="utf-8") as fh:
            for raw in fh:
                raw = raw.strip()
                if not raw:
                    continue
                try:
                    rec = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                entries += 1
                total_predictions += int(rec.get("batch_size", 1) or 1)
                if rec.get("latency_ms") is not None:
                    latencies.append(float(rec["latency_ms"]))
    mean_latency = round(sum(latencies) / len(latencies), 4) if latencies else 0.0
    return ServingStats(
        total_predictions_served=total_predictions,
        mean_latency_ms=mean_latency,
        log_entries=entries,
    )


# --------------------------------------------------------------------------- #
# App + lifespan
# --------------------------------------------------------------------------- #
SETTINGS = get_settings()
STORE = ModelStore(SETTINGS)
STARTED_AT = datetime.now(timezone.utc)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info(
        "Starting PropVal API | mode=%s | model=%s",
        SETTINGS.inference_mode,
        SETTINGS.model_path,
    )
    STORE.load()  # fail fast if the artifact is missing
    yield
    logger.info("Shutting down PropVal API")


app = FastAPI(
    title="PropVal Analytics — Housing Valuation API",
    description=(
        "Serves the Airflow-promoted champion model for California median "
        "house value estimation."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


def _predict_rows(rows: List[List[float]]) -> tuple[List[float], float]:
    start = time.perf_counter()
    preds = STORE.predict(rows)
    latency_ms = round((time.perf_counter() - start) * 1000.0, 4)
    return preds, latency_ms


# --------------------------------------------------------------------------- #
# Endpoints
# --------------------------------------------------------------------------- #
@app.get("/health", response_model=HealthResponse, tags=["ops"])
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        model_loaded=STORE.is_loaded,
        model_version=STORE.model_version,
    )


@app.post("/predict", response_model=PredictionResponse, tags=["inference"])
def predict(
    payload: HousingFeatures, background_tasks: BackgroundTasks
) -> PredictionResponse:
    preds, latency_ms = _predict_rows([payload.to_ordered_list()])
    value = round(float(preds[0]), 4)

    background_tasks.add_task(
        append_audit_log,
        SETTINGS.prediction_log_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict",
            "model_version": STORE.model_version,
            "latency_ms": latency_ms,
            "predicted_median_value": value,
            "batch_size": 1,
            "inference_source": SETTINGS.inference_mode,
        },
    )
    return PredictionResponse(
        predicted_median_value=value,
        model_version=STORE.model_version,
        latency_ms=latency_ms,
        inference_source=SETTINGS.inference_mode,
    )


@app.post("/predict/batch", response_model=BatchPredictionResponse, tags=["inference"])
def predict_batch(
    payload: BatchPredictionRequest, background_tasks: BackgroundTasks
) -> BatchPredictionResponse:
    rows = [record.to_ordered_list() for record in payload.records]
    preds, latency_ms = _predict_rows(rows)
    values = [round(float(p), 4) for p in preds]

    summary = BatchSummary(
        count=len(values),
        mean=round(sum(values) / len(values), 4),
        min=round(min(values), 4),
        max=round(max(values), 4),
    )

    background_tasks.add_task(
        append_audit_log,
        SETTINGS.prediction_log_path,
        {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "endpoint": "/predict/batch",
            "model_version": STORE.model_version,
            "latency_ms": latency_ms,
            "batch_size": len(values),
            "mean_prediction": summary.mean,
            "inference_source": SETTINGS.inference_mode,
        },
    )
    return BatchPredictionResponse(
        predictions=values,
        summary=summary,
        model_version=STORE.model_version,
        latency_ms=latency_ms,
        inference_source=SETTINGS.inference_mode,
    )


@app.get("/model/info", response_model=ModelInfoResponse, tags=["model"])
def model_info() -> ModelInfoResponse:
    md = STORE.metadata
    if not md:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Champion metadata not available at '{SETTINGS.metadata_path}'.",
        )
    return ModelInfoResponse(
        model_version=str(md.get("model_version", "unknown")),
        model_family=str(md.get("model_family", "unknown")),
        feature_names=list(md.get("feature_names", FEATURE_NAMES)),
        rmse=md.get("rmse"),
        mae=md.get("mae"),
        r2=md.get("r2"),
        promoted_at=md.get("promoted_at") or md.get("trained_at"),
        inference_mode=SETTINGS.inference_mode,
    )


@app.get("/stats", response_model=StatsResponse, tags=["ops"])
def stats() -> StatsResponse:
    serving = read_serving_stats(SETTINGS.prediction_log_path)
    batch: Optional[Dict[str, Any]] = None
    if SETTINGS.batch_stats_path.exists():
        try:
            batch = json.loads(SETTINGS.batch_stats_path.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            logger.warning("Could not parse '%s'", SETTINGS.batch_stats_path)
    return StatsResponse(
        serving=serving,
        batch_scoring=batch,
        model_version=STORE.model_version,
        inference_mode=SETTINGS.inference_mode,
    )


@app.post("/model/reload", response_model=ReloadResponse, tags=["model"])
def reload_model() -> ReloadResponse:
    previous = STORE.model_version
    try:
        new_version = STORE.load()
    except RuntimeError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)
        ) from exc
    return ReloadResponse(
        status="reloaded",
        previous_model_version=previous,
        new_model_version=new_version,
        reloaded_at=datetime.now(timezone.utc).isoformat(),
    )


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(
        "app.main:app",
        host=SETTINGS.api_host,
        port=SETTINGS.api_port,
        reload=False,
    )
