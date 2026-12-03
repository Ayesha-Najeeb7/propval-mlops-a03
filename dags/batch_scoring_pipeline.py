"""
DAG 2 — Scheduled Batch Inference and Monitoring Summary
========================================================
Operationally independent from DAG 1: runs every six hours on its own cron
schedule, scores data/incoming_scoring.csv with the active champion model and
produces the monitoring summary consumed by the FastAPI /stats endpoint.

Flow
----
    check_inputs_and_model --> run_batch_inference --+--> save_batch_predictions
                                                     |
                                                     +--> compute_monitoring_stats
                                                              (fan-out)

Failure / retry demo (see README "Failure and retry recovery"):
    rename data/incoming_scoring.csv -> trigger the DAG -> check_inputs_and_model
    fails and Airflow runs its 2 configured retries, then restore the file and
    trigger a clean recovery run.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pendulum

try:  # Airflow 3.x
    from airflow.sdk import dag, task
except ImportError:  # pragma: no cover - Airflow 2.x fallback
    from airflow.decorators import dag, task  # type: ignore

from include.ml.preprocess import FEATURE_COLUMNS, validate_dataframe

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_MODEL = ARTIFACTS_DIR / "champion" / "model.joblib"
CHAMPION_METRICS = ARTIFACTS_DIR / "champion" / "metrics.json"
INCOMING_CSV = DATA_DIR / "incoming_scoring.csv"
PREDICTIONS_DIR = ARTIFACTS_DIR / "predictions"
BATCH_STATS_PATH = ARTIFACTS_DIR / "batch_stats.json"
WORKING_PREDICTIONS = ARTIFACTS_DIR / "working" / "batch_predictions.csv"

EXTREME_LOW = 0.5
EXTREME_HIGH = 5.0


@dag(
    dag_id="batch_scoring_pipeline",
    description="Six-hourly batch scoring + monitoring statistics for PropVal",
    schedule="0 */6 * * *",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": pendulum.duration(minutes=1),
    },
    tags=["propval", "milestone-1", "batch-scoring", "monitoring"],
    doc_md=__doc__,
)
def batch_scoring_pipeline() -> None:
    # ----------------------------------------------------------------- #
    # 1. Pre-flight guard
    # ----------------------------------------------------------------- #
    @task
    def check_inputs_and_model() -> Dict[str, Any]:
        """Fail fast unless model, metadata and scoring input all exist + validate."""
        import pandas as pd

        missing = [
            str(p)
            for p in (CHAMPION_MODEL, CHAMPION_METRICS, INCOMING_CSV)
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Pre-flight check failed, missing required file(s): {missing}"
            )

        df = pd.read_csv(INCOMING_CSV)
        # Unlabeled scoring data -> schema/dtype/range checks without the target
        validate_dataframe(df, require_target=False)

        metadata = json.loads(CHAMPION_METRICS.read_text(encoding="utf-8"))
        payload = {
            "model_path": str(CHAMPION_MODEL),
            "model_version": metadata.get("model_version", "unknown"),
            "model_family": metadata.get("model_family", "unknown"),
            "scoring_path": str(INCOMING_CSV),
            "record_count": int(len(df)),
            "checks": "passed",
        }
        print(f"[pre-flight] {json.dumps(payload, indent=2)}")
        return payload

    # ----------------------------------------------------------------- #
    # 2. Batch inference
    # ----------------------------------------------------------------- #
    @task
    def run_batch_inference(preflight: Dict[str, Any]) -> Dict[str, Any]:
        """Load the champion pipeline and score every incoming record."""
        import joblib
        import pandas as pd

        model = joblib.load(preflight["model_path"])
        df = pd.read_csv(preflight["scoring_path"])
        X = df[FEATURE_COLUMNS].copy()

        preds = model.predict(X)
        scored = X.copy()
        scored["predicted_median_value"] = [round(float(p), 6) for p in preds]
        scored["model_version"] = preflight["model_version"]
        scored["scored_at"] = datetime.now(timezone.utc).isoformat()

        WORKING_PREDICTIONS.parent.mkdir(parents=True, exist_ok=True)
        scored.to_csv(WORKING_PREDICTIONS, index=False)

        payload = {
            "predictions_path": str(WORKING_PREDICTIONS),
            "record_count": int(len(scored)),
            "model_version": preflight["model_version"],
            "model_family": preflight["model_family"],
        }
        print(f"[inference] scored {payload['record_count']} records -> {WORKING_PREDICTIONS}")
        return payload  # path + counters only, never the DataFrame

    # ----------------------------------------------------------------- #
    # 3a. Fan-out: persist timestamped predictions
    # ----------------------------------------------------------------- #
    @task
    def save_batch_predictions(inference: Dict[str, Any], **context: Any) -> Dict[str, Any]:
        """Write artifacts/predictions/batch_<run_id>.csv."""
        import re
        import shutil

        run_id = str(
            context.get("run_id")
            or context.get("dag_run").run_id  # type: ignore[union-attr]
        )
        safe_run_id = re.sub(r"[^A-Za-z0-9_.-]", "_", run_id)
        # copyfile (not copy2) so bind-mounted volumes do not fail on utime.
        PREDICTIONS_DIR.mkdir(parents=True, exist_ok=True)
        out = PREDICTIONS_DIR / f"batch_{safe_run_id}.csv"
        shutil.copyfile(inference["predictions_path"], out)

        payload = {
            "output_path": str(out),
            "record_count": inference["record_count"],
            "run_id": run_id,
        }
        print(f"[save] predictions written -> {out}")
        return payload

    # ----------------------------------------------------------------- #
    # 3b. Fan-out: monitoring statistics for the API
    # ----------------------------------------------------------------- #
    @task
    def compute_monitoring_stats(inference: Dict[str, Any], **context: Any) -> Dict[str, Any]:
        """Write artifacts/batch_stats.json consumed by GET /stats."""
        import pandas as pd

        df = pd.read_csv(inference["predictions_path"])
        preds = df["predicted_median_value"]
        extreme = int(((preds < EXTREME_LOW) | (preds > EXTREME_HIGH)).sum())

        stats = {
            "record_count": int(len(preds)),
            "mean_prediction": round(float(preds.mean()), 6),
            "min_prediction": round(float(preds.min()), 6),
            "max_prediction": round(float(preds.max()), 6),
            "extreme_prediction_count": extreme,
            "extreme_bounds": {"low": EXTREME_LOW, "high": EXTREME_HIGH},
            "model_version": inference["model_version"],
            "model_family": inference["model_family"],
            "dag_run_id": str(context.get("run_id", "manual")),
            "generated_at": datetime.now(timezone.utc).isoformat(),
        }
        BATCH_STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
        BATCH_STATS_PATH.write_text(json.dumps(stats, indent=2), encoding="utf-8")
        print(f"[monitoring] {json.dumps(stats, indent=2)}")
        return stats

    preflight = check_inputs_and_model()
    inference = run_batch_inference(preflight)

    # Fan-out: both post-processing tasks depend only on run_batch_inference
    save_batch_predictions(inference)
    compute_monitoring_stats(inference)


batch_scoring_pipeline()
