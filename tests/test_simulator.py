"""The simulator plays the traffic to a real console (fake IDS API behind it)."""

import time

import httpx
import pytest
from conftest import fake_api, make_traffic
from fastapi.testclient import TestClient

from simulator.app import create_app as simulator_app
from simulator.player import Player
from soc.api import IdsClient
from soc.server import create_app as console_app
from soc.settings import Settings


@pytest.fixture
def setup(tmp_path, request):
    settings = Settings(state_dir=tmp_path / "state", batch_size=128, explain_sample=50,
                        mode=request.param if hasattr(request, "param") else "compare")
    ids = IdsClient("http://ids.test", transport=httpx.MockTransport(fake_api))
    console = TestClient(console_app(settings, ids))
    return console, Player(make_traffic(), console, batch_size=100)


def test_days_then_labels_one_day_later(setup):
    console, player = setup
    player.run()
    state = console.get("/api/state").json()
    assert [d["day"] for d in state["days"]] == ["2018-02-14", "2018-02-15", "2018-02-16"]
    # the last day is labelled after the end
    assert [d["labelled"] for d in state["days"]] == [True, True, True]
    assert state["days"][0]["attacks"] == ["DoS"]
    assert player.labels_sent == ["2018-02-14", "2018-02-15", "2018-02-16"]


def test_page_play_and_restart(setup):
    console, player = setup
    sim = TestClient(simulator_app(player, "http://console.test"))
    assert "Network simulator" in sim.get("/").text
    state = sim.get("/api/state").json()
    assert state["console_ok"] and state["next_day"] == "2018-02-14"
    assert state["days"][0]["attacks"] == ["DoS"]          # the simulator knows the truth

    sim.post("/api/speed/fast")
    sim.post("/api/play")
    for _ in range(200):
        if sim.get("/api/state").json()["next_day"] is None and not player.playing:
            break
        time.sleep(0.05)
    assert len(console.get("/api/state").json()["days"]) == 3

    assert sim.post("/api/restart").status_code == 200
    assert console.get("/api/state").json()["days"] == []
    assert sim.get("/api/state").json()["next_day"] == "2018-02-14"


def test_challenger_retrained_each_night(setup):
    """Labels of a day arrive the night after: a challenger is retrained on them
    and runs next to the deployed model from the next day on."""
    console, player = setup
    player.run()
    days = console.get("/api/state").json()["days"]
    assert days[0]["shadow_flagged_pct"] is None            # no label yet on day one
    assert days[1]["shadow_flagged_pct"] is not None
    assert days[1]["shadow_mcc"] is not None                # scored with the labels of day two
    trained_on = console.get("/api/state").json()["shadow"]["trained_on"]
    assert trained_on[:2] == ["2018-02-14", "2018-02-15"]


@pytest.mark.parametrize("setup", ["retrained"], indirect=True)
def test_retrained_mode_scores_with_the_model_of_last_night(setup):
    """In retrained mode the model retrained each night replaces the deployed one
    from day two: predictions, monitoring and explanations."""
    console, player = setup
    player.run()
    state = console.get("/api/state").json()
    assert state["mode"] == "retrained"
    # retrained again with the last labels, after the end
    assert state["model_version"] == "random_forest:retrained-2018-02-16"
    alerts = console.get("/api/alerts", params={"day": "2018-02-16"}).json()
    flow = alerts["rows"][0]["flow_id"]
    why = console.get("/api/explain", params={"day": "2018-02-16", "flow_id": flow})
    assert why.status_code == 200 and len(why.json()["features"]) == 3
    assert state["days"][1]["shadow_flagged_pct"] is None   # no side-by-side in this mode


@pytest.mark.parametrize("setup", ["on_alert"], indirect=True)
def test_on_alert_mode_retrains_only_after_a_drift_alert(setup):
    console, player = setup
    player.run()
    state = console.get("/api/state").json()
    alerts = [d["day"] for d in state["days"] if d["drift_alert"]]
    assert state["retrains"] == len(alerts)          # one retraining the night after each alert
    assert state["model"] == "Random Forest, retrained after each drift alert"
