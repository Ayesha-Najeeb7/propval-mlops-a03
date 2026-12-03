"""
PropVal Analytics — SageMaker training + inference entry point
==============================================================
Runs as the entry script of a SageMaker SKLearn Estimator (managed training
job) and is reused by the SageMaker SKLearn model server for inference via the
four handler functions: model_fn, input_fn, predict_fn, output_fn.

Training (inside SageMaker):
    SM_CHANNEL_TRAIN  -> directory holding the training CSV(s)
    SM_CHANNEL_EVAL   -> (optional) directory holding eval_holdout.csv
    SM_MODEL_DIR      -> where model.joblib is written and packed to model.tar.gz

Local smoke test:
    python aws/sagemaker_train.py --train ./data --eval ./data \
        --model-dir ./artifacts/sagemaker --model-name hist_gb
"""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS: List[str] = [
    "MedInc",
    "HouseAge",
    "AveRooms",
    "AveBedrms",
    "Population",
    "AveOccup",
    "Latitude",
    "Longitude",
]
TARGET_COLUMN = "MedHouseVal"
RANDOM_STATE = 42


# --------------------------------------------------------------------------- #
# Model definition (mirrors include/ml/train.py so the winner is reproducible)
# --------------------------------------------------------------------------- #
def build_pipeline(model_name: str = "hist_gb", random_state: int = RANDOM_STATE) -> Pipeline:
    name = model_name.lower().strip()
    if name == "ridge":
        estimator: Any = Ridge(alpha=1.0)
    elif name == "random_forest":
        estimator = RandomForestRegressor(
            n_estimators=300,
            max_depth=24,
            min_samples_leaf=2,
            min_samples_split=4,
            max_features=0.6,
            random_state=random_state,
            n_jobs=-1,
        )
    elif name == "hist_gb":
        estimator = HistGradientBoostingRegressor(
            max_iter=600,
            learning_rate=0.06,
            max_leaf_nodes=63,
            min_samples_leaf=15,
            l2_regularization=0.5,
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=30,
            random_state=random_state,
        )
    else:
        raise ValueError(f"Unsupported model_name '{model_name}'.")

    return Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", estimator),
        ]
    )


def _load_csv_dir(directory: str | Path, required_target: bool = True) -> pd.DataFrame:
    path = Path(directory)
    files = sorted(path.glob("*.csv")) if path.is_dir() else [path]
    if not files:
        raise FileNotFoundError(f"No CSV files found under '{path}'.")
    frames = [pd.read_csv(f) for f in files]
    df = pd.concat(frames, ignore_index=True)
    needed = FEATURE_COLUMNS + ([TARGET_COLUMN] if required_target else [])
    missing = [c for c in needed if c not in df.columns]
    if missing:
        raise ValueError(f"Columns {missing} missing in {[f.name for f in files]}")
    return df


# --------------------------------------------------------------------------- #
# Managed training
# --------------------------------------------------------------------------- #
def train(args: argparse.Namespace) -> Path:
    df = _load_csv_dir(args.train, required_target=True)
    X, y = df[FEATURE_COLUMNS], df[TARGET_COLUMN]

    pipeline = build_pipeline(args.model_name, args.seed)
    pipeline.fit(X, y)
    print(f"Trained '{args.model_name}' on {len(X):,} rows (random_state={args.seed}).")

    metrics: Dict[str, Any] = {
        "model_family": type(pipeline.named_steps["model"]).__name__,
        "feature_names": FEATURE_COLUMNS,
        "train_rows": int(len(X)),
        "random_state": args.seed,
        "trained_at": datetime.now(timezone.utc).isoformat(),
    }

    if args.eval:
        try:
            eval_df = _load_csv_dir(args.eval, required_target=True)
            # Guard against the training channel being passed as eval too
            eval_files = sorted(Path(args.eval).glob("eval_holdout.csv"))
            if eval_files:
                eval_df = pd.read_csv(eval_files[0])
            preds = pipeline.predict(eval_df[FEATURE_COLUMNS])
            metrics.update(
                {
                    "eval_rows": int(len(eval_df)),
                    "rmse": round(float(np.sqrt(mean_squared_error(eval_df[TARGET_COLUMN], preds))), 4),
                    "mae": round(float(mean_absolute_error(eval_df[TARGET_COLUMN], preds)), 4),
                    "r2": round(float(r2_score(eval_df[TARGET_COLUMN], preds)), 4),
                }
            )
            print(
                f"Eval -> RMSE {metrics['rmse']} | MAE {metrics['mae']} | R2 {metrics['r2']}"
            )
        except Exception as exc:  # evaluation is best-effort inside SageMaker
            print(f"[warn] evaluation skipped: {exc}")

    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    model_file = model_dir / "model.joblib"
    joblib.dump(pipeline, model_file)
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model -> {model_file}")
    return model_file


# --------------------------------------------------------------------------- #
# SageMaker inference handlers
# --------------------------------------------------------------------------- #
def model_fn(model_dir: str) -> Any:
    """Load the serialized pipeline from the extracted model.tar.gz directory."""
    return joblib.load(Path(model_dir) / "model.joblib")


def input_fn(request_body: str | bytes, request_content_type: str = "application/json") -> pd.DataFrame:
    """Accept {"instances": [[...8 floats...]]}, a bare list, or a feature dict."""
    if isinstance(request_body, (bytes, bytearray)):
        request_body = request_body.decode("utf-8")

    if "csv" in (request_content_type or ""):
        rows = [
            [float(v) for v in line.split(",")]
            for line in str(request_body).strip().splitlines()
            if line.strip()
        ]
        return pd.DataFrame(rows, columns=FEATURE_COLUMNS)

    payload = json.loads(request_body)
    if isinstance(payload, dict):
        if "instances" in payload:
            rows = payload["instances"]
        elif all(name in payload for name in FEATURE_COLUMNS):
            rows = [[float(payload[name]) for name in FEATURE_COLUMNS]]
        else:
            raise ValueError(
                "JSON body must be {'instances': [[...]]} or contain all 8 feature keys."
            )
    elif isinstance(payload, list):
        rows = payload if payload and isinstance(payload[0], list) else [payload]
    else:
        raise ValueError(f"Unsupported payload type: {type(payload)}")

    frame = pd.DataFrame(rows, columns=FEATURE_COLUMNS).astype(float)
    return frame


def predict_fn(input_data: pd.DataFrame, model: Any) -> List[float]:
    return [float(p) for p in model.predict(input_data)]


def output_fn(prediction: List[float], accept: str = "application/json") -> tuple[str, str]:
    body = json.dumps({"predictions": [round(float(p), 6) for p in prediction]})
    return body, "application/json"


# --------------------------------------------------------------------------- #
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="SageMaker training entry point.")
    parser.add_argument(
        "--train", type=str, default=os.environ.get("SM_CHANNEL_TRAIN", "data")
    )
    parser.add_argument(
        "--eval", type=str, default=os.environ.get("SM_CHANNEL_EVAL", "data")
    )
    parser.add_argument(
        "--model-dir", type=str, default=os.environ.get("SM_MODEL_DIR", "artifacts/sagemaker")
    )
    parser.add_argument("--model-name", type=str, default="hist_gb")
    parser.add_argument("--seed", type=int, default=RANDOM_STATE)
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
