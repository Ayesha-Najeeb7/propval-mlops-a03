"""
DAG 1 — Automated Retraining and Champion-Challenger Promotion
==============================================================
PropVal Analytics daily retraining pipeline.

Flow
----
    ingest_and_validate_data
            |
            +--> train_model_a (RandomForestRegressor) --> evaluate_model_a
            |                                                     |
            +--> train_model_b (HistGradientBoosting)  --> evaluate_model_b
                                                                  |
                                             decide_promotion (@task.branch)
                                                 /                 \\
                                   promote_challenger        keep_current_champion
                                                 \\                 /
                                              log_pipeline_summary
                                   (TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)

Promotion gate: best challenger held-out R2 >= 0.78 AND
                (challenger R2 - champion R2) >= 0.005

Only small JSON-serialisable dicts (metrics + artifact paths) travel through
XCom; models and DataFrames are written to disk instead.
"""

from __future__ import annotations

import json
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict

import pendulum

try:  # Airflow 3.x (Astro Runtime 3.x)
    from airflow.sdk import dag, task
    from airflow.sdk.bases.operator import BaseOperator  # noqa: F401  (import check)
except ImportError:  # pragma: no cover - Airflow 2.x fallback
    from airflow.decorators import dag, task  # type: ignore

from airflow.utils.trigger_rule import TriggerRule

from include.ml.evaluate import evaluate_model
from include.ml.preprocess import (
    FEATURE_COLUMNS,
    TARGET_COLUMN,
    summarize_dataframe,
    validate_dataframe,
)
from include.ml.train import train_model

# --------------------------------------------------------------------------- #
# Paths (inside the Astro container the repo root is /usr/local/airflow)
# --------------------------------------------------------------------------- #
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
CHAMPION_DIR = ARTIFACTS_DIR / "champion"
ARCHIVE_DIR = ARTIFACTS_DIR / "archive"
CANDIDATES_DIR = ARTIFACTS_DIR / "candidates"

BASELINE_CSV = DATA_DIR / "baseline_train.csv"
NEW_BATCH_CSV = DATA_DIR / "new_batch.csv"
EVAL_CSV = DATA_DIR / "eval_holdout.csv"
COMBINED_CSV = ARTIFACTS_DIR / "working" / "combined_train.csv"

CHAMPION_MODEL = CHAMPION_DIR / "model.joblib"
CHAMPION_METRICS = CHAMPION_DIR / "metrics.json"

RANDOM_STATE = 42
MIN_R2_ABSOLUTE = 0.78
MIN_R2_IMPROVEMENT = 0.005


def _bump_major(version: str) -> str:
    """1.0.0 -> 2.0.0 (major bump on every promotion)."""
    try:
        major, minor, patch = (version or "1.0.0").split(".")
        return f"{int(major) + 1}.0.0"
    except ValueError:
        return "2.0.0"


def _read_champion_metrics() -> Dict[str, Any]:
    if CHAMPION_METRICS.exists():
        return json.loads(CHAMPION_METRICS.read_text(encoding="utf-8"))
    return {}


@dag(
    dag_id="retrain_and_promote_pipeline",
    description="Daily retraining with champion-challenger gated promotion",
    schedule="@daily",
    start_date=pendulum.datetime(2026, 1, 1, tz="UTC"),
    catchup=False,
    max_active_runs=1,
    default_args={
        "owner": "propval-mlops",
        "retries": 2,
        "retry_delay": pendulum.duration(minutes=1),
    },
    tags=["propval", "milestone-1", "retraining", "champion-challenger"],
    doc_md=__doc__,
)
def retrain_and_promote_pipeline() -> None:
    # ----------------------------------------------------------------- #
    # 1. Data ingestion + validation
    # ----------------------------------------------------------------- #
    @task
    def ingest_and_validate_data() -> Dict[str, Any]:
        """Merge baseline + new batch, validate schema/nulls/ranges, persist table."""
        import pandas as pd

        for path in (BASELINE_CSV, NEW_BATCH_CSV, EVAL_CSV):
            if not path.exists():
                raise FileNotFoundError(
                    f"Required dataset '{path}' is missing. Run "
                    "`python include/ml/load_data.py --output-dir data --seed 42` first."
                )

        baseline = pd.read_csv(BASELINE_CSV)
        new_batch = pd.read_csv(NEW_BATCH_CSV)
        combined = pd.concat([baseline, new_batch], ignore_index=True)

        expected = FEATURE_COLUMNS + [TARGET_COLUMN]
        missing = [c for c in expected if c not in combined.columns]
        if missing:
            raise ValueError(f"Combined training table is missing columns: {missing}")

        null_total = int(combined[expected].isnull().sum().sum())
        if null_total:
            raise ValueError(f"Combined training table contains {null_total} nulls.")

        # Schema + dtype + domain-range gate (include/ml/preprocess.py)
        validate_dataframe(combined, require_target=True)

        COMBINED_CSV.parent.mkdir(parents=True, exist_ok=True)
        combined.to_csv(COMBINED_CSV, index=False)

        summary = {
            "combined_path": str(COMBINED_CSV),
            "baseline_rows": int(len(baseline)),
            "new_batch_rows": int(len(new_batch)),
            "null_count": null_total,
            "validation": "passed",
            **summarize_dataframe(combined),
        }
        print(f"[ingest] validated training table -> {json.dumps(summary, indent=2)}")
        return summary  # small dict -> XCom

    # ----------------------------------------------------------------- #
    # 2. Parallel candidate training
    # ----------------------------------------------------------------- #
    @task
    def train_model_a(ingest: Dict[str, Any]) -> Dict[str, Any]:
        """Model A — RandomForestRegressor challenger."""
        out = CANDIDATES_DIR / "model_a" / "model.joblib"
        train_model(
            data_path=ingest["combined_path"],
            output_path=out,
            model_name="random_forest",
            random_state=RANDOM_STATE,
        )
        return {
            "candidate": "model_a",
            "model_family": "RandomForestRegressor",
            "model_path": str(out),
            "train_rows": ingest["rows"],
        }

    @task
    def train_model_b(ingest: Dict[str, Any]) -> Dict[str, Any]:
        """Model B — HistGradientBoostingRegressor challenger."""
        out = CANDIDATES_DIR / "model_b" / "model.joblib"
        train_model(
            data_path=ingest["combined_path"],
            output_path=out,
            model_name="hist_gb",
            random_state=RANDOM_STATE,
        )
        return {
            "candidate": "model_b",
            "model_family": "HistGradientBoostingRegressor",
            "model_path": str(out),
            "train_rows": ingest["rows"],
        }

    # ----------------------------------------------------------------- #
    # 3. Evaluation on the fixed held-out set
    # ----------------------------------------------------------------- #
    @task
    def evaluate_candidate(candidate: Dict[str, Any]) -> Dict[str, Any]:
        """Score a candidate on data/eval_holdout.csv (RMSE / MAE / R2)."""
        metrics_path = Path(candidate["model_path"]).parent / "metrics.json"
        metadata = evaluate_model(
            model_path=candidate["model_path"],
            eval_path=EVAL_CSV,
            metrics_path=metrics_path,
            model_version="candidate",
            model_family=candidate["model_family"],
            random_state=RANDOM_STATE,
        )
        summary = {
            "candidate": candidate["candidate"],
            "model_family": candidate["model_family"],
            "model_path": candidate["model_path"],
            "metrics_path": str(metrics_path),
            "rmse": metadata["rmse"],
            "mae": metadata["mae"],
            "r2": metadata["r2"],
            "eval_rows": metadata["eval_rows"],
        }
        print(f"[evaluate] {json.dumps(summary, indent=2)}")
        return summary  # lightweight XCom payload

    # ----------------------------------------------------------------- #
    # 4. Champion-vs-challenger branching
    # ----------------------------------------------------------------- #
    @task.branch
    def decide_promotion(
        eval_a: Dict[str, Any], eval_b: Dict[str, Any]
    ) -> str:
        """Gate: R2 >= 0.78 and delta R2 >= 0.005 over the current champion."""
        champion = _read_champion_metrics()
        champion_r2 = float(champion.get("r2", float("-inf")))
        best = max([eval_a, eval_b], key=lambda e: e["r2"])
        delta = best["r2"] - champion_r2 if champion else float("inf")

        print(
            "[decide] champion_r2="
            f"{champion_r2 if champion else 'none'} "
            f"| best_challenger={best['candidate']} ({best['model_family']}) "
            f"r2={best['r2']} | delta={delta if champion else 'n/a'} "
            f"| gates: r2>={MIN_R2_ABSOLUTE}, delta>={MIN_R2_IMPROVEMENT}"
        )

        if best["r2"] >= MIN_R2_ABSOLUTE and delta >= MIN_R2_IMPROVEMENT:
            return "promote_challenger"
        return "keep_current_champion"

    @task
    def promote_challenger(
        eval_a: Dict[str, Any], eval_b: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Archive the old champion and install the winning challenger."""
        best = max([eval_a, eval_b], key=lambda e: e["r2"])
        champion = _read_champion_metrics()
        old_version = champion.get("model_version", "1.0.0")
        new_version = _bump_major(old_version)

        # Archive the existing champion -> artifacts/archive/v<old_version>/
        # copyfile (not copy2): copying mtime/permissions onto a bind-mounted
        # Windows volume raises PermissionError inside the Airflow container.
        archived_to = None
        if CHAMPION_MODEL.exists():
            archive_target = ARCHIVE_DIR / f"v{old_version}"
            archive_target.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(CHAMPION_MODEL, archive_target / "model.joblib")
            if CHAMPION_METRICS.exists():
                shutil.copyfile(CHAMPION_METRICS, archive_target / "metrics.json")
            archived_to = str(archive_target)
            print(f"[promote] archived champion v{old_version} -> {archived_to}")

        # Install the winner as the new champion
        CHAMPION_DIR.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(best["model_path"], CHAMPION_MODEL)

        metadata = {
            "model_version": new_version,
            "model_family": best["model_family"],
            "feature_names": FEATURE_COLUMNS,
            "eval_rows": best["eval_rows"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "r2": best["r2"],
            "random_state": RANDOM_STATE,
            "previous_version": old_version,
            "previous_r2": champion.get("r2"),
            "promoted_from": best["candidate"],
            "promoted_at": datetime.now(timezone.utc).isoformat(),
            "trained_at": datetime.now(timezone.utc).isoformat(),
        }
        CHAMPION_METRICS.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"[promote] new champion v{new_version}: {json.dumps(metadata, indent=2)}")

        return {
            "decision": "promoted",
            "new_version": new_version,
            "old_version": old_version,
            "winner": best["candidate"],
            "model_family": best["model_family"],
            "r2": best["r2"],
            "rmse": best["rmse"],
            "mae": best["mae"],
            "archived_to": archived_to,
        }

    @task
    def keep_current_champion(
        eval_a: Dict[str, Any], eval_b: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Log why promotion was skipped; artifacts/champion/ stays untouched."""
        champion = _read_champion_metrics()
        champion_r2 = float(champion.get("r2", float("-inf")))
        best = max([eval_a, eval_b], key=lambda e: e["r2"])
        delta = best["r2"] - champion_r2 if champion else None

        reasons = []
        if best["r2"] < MIN_R2_ABSOLUTE:
            reasons.append(
                f"best challenger R2 {best['r2']} < absolute gate {MIN_R2_ABSOLUTE}"
            )
        if delta is not None and delta < MIN_R2_IMPROVEMENT:
            reasons.append(
                f"improvement {delta:.6f} < required delta {MIN_R2_IMPROVEMENT}"
            )
        reason = "; ".join(reasons) or "promotion gates not satisfied"

        payload = {
            "decision": "kept_champion",
            "champion_version": champion.get("model_version"),
            "champion_r2": champion.get("r2"),
            "best_challenger": best["candidate"],
            "best_challenger_r2": best["r2"],
            "delta_r2": round(delta, 6) if delta is not None else None,
            "reason": reason,
        }
        print(f"[keep] {json.dumps(payload, indent=2)}")
        return payload

    # ----------------------------------------------------------------- #
    # 5. Join task — runs regardless of the chosen branch
    # ----------------------------------------------------------------- #
    @task(trigger_rule=TriggerRule.NONE_FAILED_MIN_ONE_SUCCESS)
    def log_pipeline_summary(
        ingest: Dict[str, Any],
        eval_a: Dict[str, Any],
        eval_b: Dict[str, Any],
    ) -> Dict[str, Any]:
        champion = _read_champion_metrics()
        summary = {
            "run_completed_at": datetime.now(timezone.utc).isoformat(),
            "training_rows": ingest["rows"],
            "candidates": [
                {k: eval_a[k] for k in ("candidate", "model_family", "rmse", "mae", "r2")},
                {k: eval_b[k] for k in ("candidate", "model_family", "rmse", "mae", "r2")},
            ],
            "active_champion": {
                "model_version": champion.get("model_version"),
                "model_family": champion.get("model_family"),
                "rmse": champion.get("rmse"),
                "mae": champion.get("mae"),
                "r2": champion.get("r2"),
            },
            "promotion_gates": {
                "min_r2": MIN_R2_ABSOLUTE,
                "min_delta_r2": MIN_R2_IMPROVEMENT,
            },
        }
        out = ARTIFACTS_DIR / "last_retrain_summary.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(f"[summary] {json.dumps(summary, indent=2)}")
        return summary

    # ----------------------------------------------------------------- #
    # Wiring
    # ----------------------------------------------------------------- #
    ingest = ingest_and_validate_data()

    cand_a = train_model_a(ingest)
    cand_b = train_model_b(ingest)

    eval_a = evaluate_candidate.override(task_id="evaluate_model_a")(cand_a)
    eval_b = evaluate_candidate.override(task_id="evaluate_model_b")(cand_b)

    branch = decide_promotion(eval_a, eval_b)
    promoted = promote_challenger(eval_a, eval_b)
    kept = keep_current_champion(eval_a, eval_b)

    joined = log_pipeline_summary(ingest, eval_a, eval_b)

    branch >> [promoted, kept] >> joined


retrain_and_promote_pipeline()
