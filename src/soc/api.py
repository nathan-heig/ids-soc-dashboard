"""Client of the IDS API (BentoML service of mlops-project-2026):
POST /predict, /explain and /info."""

import math

import httpx
import pandas as pd


def _clean(value):
    """JSON has no NaN or infinity: missing values are sent as null."""
    value = float(value)
    return value if math.isfinite(value) else None


def to_records(flows: pd.DataFrame):
    return [
        {name: _clean(v) for name, v in zip(flows.columns, row, strict=True)}
        for row in flows.itertuples(index=False, name=None)
    ]


class IdsApiError(RuntimeError):
    pass


class IdsClient:

    def __init__(self, base_url, timeout=60.0, transport=None):
        self.http = httpx.Client(base_url=base_url, timeout=timeout, transport=transport)

    def _post(self, endpoint, body):
        try:
            response = self.http.post(f"/{endpoint}", json=body)
        except httpx.HTTPError as error:
            raise IdsApiError(f"IDS API unreachable ({self.http.base_url}): {error}") from error
        if response.status_code != 200:
            raise IdsApiError(f"/{endpoint}: HTTP {response.status_code} {response.text[:300]}")
        return response.json()

    def info(self):
        """model_version, model, features and reference (training profile)."""
        return self._post("info", {})

    def predict(self, flows: pd.DataFrame, batch_size=1000):
        """predicted_class, attack_probability and model_version per flow."""
        parts = []
        for start in range(0, len(flows), batch_size):
            batch = flows.iloc[start:start + batch_size]
            result = self._post("predict", {"flows": to_records(batch)})
            parts.append(pd.DataFrame({
                "predicted_class": result["attack"],
                "attack_probability": result["probability"],
                "model_version": result["model_version"],
            }, index=batch.index))
        return pd.concat(parts)

    def contributions(self, flows: pd.DataFrame, batch_size=200):
        """Contribution of each feature to the attack score of each flow."""
        parts = []
        for start in range(0, len(flows), batch_size):
            batch = flows.iloc[start:start + batch_size]
            result = self._post("explain", {"flows": to_records(batch)})
            parts.append(pd.DataFrame(result["contributions"], index=batch.index))
        return pd.concat(parts)[list(flows.columns)]
