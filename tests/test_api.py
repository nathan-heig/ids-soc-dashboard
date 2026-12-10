import httpx
import numpy as np
import pandas as pd
import pytest
from conftest import FEATURES

from soc.api import IdsApiError, IdsClient, to_records


def test_missing_and_infinite_values_are_sent_as_null():
    flows = pd.DataFrame({"a": [1.0, np.nan], "b": [np.inf, 2.0]})
    assert to_records(flows) == [{"a": 1.0, "b": None}, {"a": None, "b": 2.0}]


def test_predict_in_batches_keeps_the_index(client, traffic):
    flows = traffic[FEATURES].iloc[10:260]
    result = client.predict(flows, batch_size=100)
    assert list(result.index) == list(flows.index)
    assert set(result["predicted_class"]) <= {0, 1}
    assert (result["model_version"] == "network_intrusion_classifier:test").all()


def test_contributions_cover_every_feature(client, traffic):
    flows = traffic[FEATURES].iloc[3:8]
    contributions = client.contributions(flows, batch_size=2)
    assert list(contributions.columns) == FEATURES
    assert list(contributions.index) == list(flows.index)


def test_errors_are_readable():
    failing = IdsClient("http://ids.test", transport=httpx.MockTransport(
        lambda request: httpx.Response(422, text="Missing features")))
    with pytest.raises(IdsApiError, match="422"):
        failing.info()
