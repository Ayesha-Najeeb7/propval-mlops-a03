"""Environment-driven configuration for the PropVal FastAPI service."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _path(env_var: str, default: str) -> Path:
    raw = os.getenv(env_var, default)
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass(frozen=True)
class Settings:
    model_path: Path = field(
        default_factory=lambda: _path("MODEL_PATH", "artifacts/champion/model.joblib")
    )
    metadata_path: Path = field(
        default_factory=lambda: _path("METADATA_PATH", "artifacts/champion/metrics.json")
    )
    batch_stats_path: Path = field(
        default_factory=lambda: _path("BATCH_STATS_PATH", "artifacts/batch_stats.json")
    )
    prediction_log_path: Path = field(
        default_factory=lambda: _path(
            "PREDICTION_LOG_PATH", "artifacts/prediction_log.jsonl"
        )
    )
    api_host: str = field(default_factory=lambda: os.getenv("API_HOST", "0.0.0.0"))
    api_port: int = field(default_factory=lambda: int(os.getenv("API_PORT", "8000")))
    inference_mode: str = field(
        default_factory=lambda: os.getenv("INFERENCE_MODE", "local").strip().lower()
    )
    sagemaker_endpoint_name: str | None = field(
        default_factory=lambda: os.getenv("SAGEMAKER_ENDPOINT_NAME") or None
    )
    aws_region: str = field(
        default_factory=lambda: os.getenv("AWS_REGION", "us-east-1")
    )

    @property
    def is_sagemaker_mode(self) -> bool:
        return self.inference_mode == "sagemaker"


def get_settings() -> Settings:
    """Read settings freshly from the environment (cheap dataclass)."""
    return Settings()
