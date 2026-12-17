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
    # Received flows, labels, analyst decisions and monitoring results
    state_dir: Path = field(default_factory=lambda: Path(_env("SOC_STATE_DIR", "data/state")))
    # Labelled days for retraining: a folder, or gs://bucket/path
    feedback_uri: str = field(default_factory=lambda: _env("SOC_FEEDBACK_URI", "data/feedback"))

    # Model used by the console: deployed (the IDS API only), on_alert (a Random Forest
    # retrained the night after each drift alert replaces it), retrained (retrained every
    # night) or compare (the deployed model, with the one retrained every night next to it).
    # Base data of the retraining = training data of the deployed model,
    # e.g. ../mlops-project-2026/data/prepared
    mode: str = field(default_factory=lambda: _env("SOC_MODE", "deployed"))
    shadow_base: str = field(default_factory=lambda: _env("SOC_SHADOW_BASE", ""))
    # Model retrained by the console: random_forest, or a model of the ML repository
    # (src/models of SOC_ML_DIR, settings from its params.yaml), e.g. semi_autoencoder
    # (needs torch and captum)
    shadow_model: str = field(default_factory=lambda: _env("SOC_SHADOW_MODEL", "random_forest"))
    ml_dir: str = field(default_factory=lambda: _env("SOC_ML_DIR", "../mlops-project-2026"))

    batch_size: int = 1000          # flows per /predict request to the IDS
    explain_sample: int = 400       # flows explained per window (attribution drift)
    psi_alert: float = 0.25         # highest feature PSI vs the previous window
    attribution_alert: float = 0.10 # attribution drift vs the previous window (0 to 1)
