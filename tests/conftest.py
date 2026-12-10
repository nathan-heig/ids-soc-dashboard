import json

import httpx
import numpy as np
import pandas as pd
import pytest

from soc.api import IdsClient
from soc.settings import Settings
from soc.store import Store

FEATURES = ["IN_PKTS", "OUT_PKTS", "TCP_FLAGS"]


def make_traffic(days=("2018-02-14", "2018-02-15", "2018-02-16"), n=300, seed=0):
    """Toy traffic: one day per entry, attacks have many IN_PKTS."""
    rng = np.random.default_rng(seed)
    frames = []
    for i, day in enumerate(days):
        y = (rng.random(n) < 0.2).astype(int)
        frames.append(pd.DataFrame({
            "IN_PKTS": rng.poisson(5 + 50 * y) + 20 * i,   # the traffic drifts each day
            "OUT_PKTS": rng.poisson(5, n),
            "TCP_FLAGS": np.where(y == 1, 2.0, np.nan),     # missing values happen
            "truth_label": y,
            "truth_family": np.where(y == 1, "DoS", "Benign"),
            "ts": pd.Timestamp(day) + pd.to_timedelta(np.arange(n), unit="s"),
            "day": day,
        }))
    traffic = pd.concat(frames, ignore_index=True)
    traffic.insert(0, "flow_id", np.arange(len(traffic)))
    return traffic


def fake_api(request: httpx.Request):
    """Stand-in for the BentoML service: attack when IN_PKTS > 30,
    contribution of a feature = its value (missing = 0)."""
    body = json.loads(request.content or b"{}")
    endpoint = request.url.path.strip("/")
    version = "network_intrusion_classifier:test"
    if endpoint == "info":
        return httpx.Response(200, json={
            "model_version": version, "model": "Random Forest", "features": FEATURES,
            "reference": {
                "features": {f: {"edges": [10.0], "shares": [0.5, 0.5]} for f in FEATURES},
                "flagged_%": 20.0,
                "attribution": {"IN_PKTS": 0.6, "OUT_PKTS": 0.4, "TCP_FLAGS": 0.0}}})
    flows = body["flows"]
    if endpoint == "predict":
        attack = [int((f["IN_PKTS"] or 0) > 30) for f in flows]
        return httpx.Response(200, json={"model_version": version, "attack": attack,
                                         "probability": [0.1 + 0.8 * a for a in attack]})
    if endpoint == "explain":
        return httpx.Response(200, json={"model_version": version, "contributions": [
            {k: float(v or 0) for k, v in f.items()} for f in flows]})
    return httpx.Response(404)


@pytest.fixture
def client():
    return IdsClient("http://ids.test", transport=httpx.MockTransport(fake_api))


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "state")


@pytest.fixture
def settings(tmp_path):
    return Settings(state_dir=tmp_path / "state", feedback_uri=str(tmp_path / "feedback"),
                    batch_size=128, explain_sample=50)


@pytest.fixture
def traffic():
    return make_traffic()
