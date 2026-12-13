"""The console web API (FastAPI) on the fake IDS API."""

import httpx
import pytest
from conftest import fake_api, make_traffic
from fastapi.testclient import TestClient

from soc.api import IdsClient
from soc.server import create_app
from soc.settings import Settings


@pytest.fixture
def console(tmp_path):
    settings = Settings(state_dir=tmp_path / "state", feedback_uri=str(tmp_path / "feedback"),
                        batch_size=128, explain_sample=50)
    client = IdsClient("http://ids.test", transport=httpx.MockTransport(fake_api))
    return TestClient(create_app(settings, client))


def post_day(console, traffic, day):
    flows = traffic[traffic["day"] == day].drop(columns=["truth_label", "truth_family", "day"])
    flows["ts"] = flows["ts"].astype(str)
    records = flows.astype(object).where(flows.notna(), None).to_dict("records")
    for start in range(0, len(records), 100):
        r = console.post("/api/flows", json={"day": day, "flows": records[start:start + 100]})
        assert r.status_code == 200
    return console.post(f"/api/days/{day}/close").json()


def test_page_and_empty_state(console):
    assert "IDS SOC console" in console.get("/").text
    state = console.get("/api/state").json()
    assert state["model"] == "Random Forest" and state["days"] == [] and state["receiving"] is None


def test_flows_in_monitoring_and_labels(console):
    traffic = make_traffic()
    r = console.post("/api/flows", json={"day": "2018-02-14", "flows": [
        {"flow_id": 1, "IN_PKTS": 50, "OUT_PKTS": 3, "TCP_FLAGS": None}]})
    assert r.json()["flagged"] == 1
    assert console.get("/api/state").json()["receiving"] == {"day": "2018-02-14", "flows": 1}
    console.post("/api/reset")

    post_day(console, traffic, "2018-02-14")
    second = post_day(console, traffic, "2018-02-15")
    assert second["drift_alert"] and second["compared_with"] == "the day before"

    flows = traffic[traffic["day"] == "2018-02-14"]
    labels = [{"flow_id": int(i), "label": int(y), "family": f}
              for i, y, f in zip(flows["flow_id"], flows["truth_label"], flows["truth_family"],
                                 strict=True)]
    response = console.post("/api/labels", json={"day": "2018-02-14", "labels": labels})
    assert response.json()["attacks"] == ["DoS"]
    day = console.get("/api/state").json()["days"][0]
    assert day["labelled"] and day["mcc"] > 0
    assert console.post("/api/export").json()["days"] == 1


def test_bad_traffic_is_refused(console):
    r = console.post("/api/flows",
                     json={"day": "2018-02-14", "flows": [{"flow_id": 1, "IN_PKTS": 3}]})
    assert r.status_code == 422 and "Missing features" in r.json()["detail"]
    assert console.post("/api/days/2018-02-14/close").status_code == 409
    assert console.post("/api/labels", json={"day": "2018-02-20", "labels": []}).status_code == 404


def test_alert_explanation_and_decision(console):
    post_day(console, make_traffic(), "2018-02-14")
    alerts = console.get("/api/alerts", params={"day": "2018-02-14"}).json()
    flow = alerts["rows"][0]["flow_id"]
    why = console.get("/api/explain", params={"day": "2018-02-14", "flow_id": flow}).json()
    assert len(why["features"]) == 3 and why["features"][0]["feature"] == "IN_PKTS"
    body = {"day": "2018-02-14", "flow_id": flow, "status": "confirmed"}
    assert console.post("/api/decision", json=body).status_code == 200
    assert console.get("/api/alerts", params={"day": "2018-02-14"}).json()["confirmed"] == 1


def test_api_down_is_reported(tmp_path):
    app = create_app(Settings(state_dir=tmp_path / "state", api_url="http://127.0.0.1:9"))
    response = TestClient(app).get("/api/state")
    assert response.status_code == 503 and "unreachable" in response.json()["detail"]
