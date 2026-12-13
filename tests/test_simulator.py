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
def setup(tmp_path):
    settings = Settings(state_dir=tmp_path / "state", batch_size=128, explain_sample=50)
    ids = IdsClient("http://ids.test", transport=httpx.MockTransport(fake_api))
    console = TestClient(console_app(settings, ids))
    return console, Player(make_traffic(), console, batch_size=100)


def test_days_then_labels_one_day_later(setup):
    console, player = setup
    player.run()
    state = console.get("/api/state").json()
    assert [d["day"] for d in state["days"]] == ["2018-02-14", "2018-02-15", "2018-02-16"]
    assert [d["labelled"] for d in state["days"]] == [True, True, False]
    assert state["days"][0]["attacks"] == ["DoS"]
    assert player.labels_sent == ["2018-02-14", "2018-02-15"]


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
