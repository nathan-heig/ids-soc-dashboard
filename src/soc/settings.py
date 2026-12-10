"""Settings, from environment variables (see .env.example)."""

import os
from dataclasses import dataclass, field
from pathlib import Path


def _env(name, default):
    return os.environ.get(name, default)


@dataclass(frozen=True)
class Settings:
    # IDS inference API (BentoML service of mlops-project-2026)
    api_url: str = field(default_factory=lambda: _env("IDS_API_URL", "http://localhost:3000"))
    # Replayed flows, analyst decisions and monitoring results
    state_dir: Path = field(default_factory=lambda: Path(_env("SOC_STATE_DIR", "data/state")))
    # Traffic to replay, built by `soc traffic` from NF-CICIDS2018-v3:
    # a file, or gs://bucket/path/traffic.parquet
    traffic_uri: str = field(default_factory=lambda: _env("SOC_TRAFFIC", "data/traffic.parquet"))
    # Labelled days for retraining: a folder, or gs://bucket/path
    feedback_uri: str = field(default_factory=lambda: _env("SOC_FEEDBACK_URI", "data/feedback"))

    batch_size: int = 1000          # flows per /predict_batch request
    explain_sample: int = 400       # flows explained per window (attribution drift)
    label_delay_days: int = 1       # the SOC labels a day this many days later
    psi_alert: float = 0.25         # highest feature PSI vs the previous window
    attribution_alert: float = 0.10 # attribution drift vs the previous window (0 to 1)
