"""Replay, monitoring and labels, end to end on the fake API."""

import pandas as pd
from conftest import FEATURES

from soc.labels import day_labels, export_feedback, release_labels
from soc.replay import next_day, run_day


def replay_all(client, store, traffic, settings):
    results = []
    while (day := next_day(store, traffic)) is not None:
        results.append(run_day(client, store, traffic, day, settings))
    return results


def test_replay_saves_every_flow_with_its_prediction(client, store, traffic, settings):
    run_day(client, store, traffic, "2018-02-14", settings)
    window = store.window("2018-02-14")
    assert len(window) == (traffic["day"] == "2018-02-14").sum()
    assert {"predicted_class", "attack_probability", "model_version"} <= set(window.columns)
    assert next_day(store, traffic) == "2018-02-15"


def test_monitoring_flags_the_drifting_traffic(client, store, traffic, settings):
    results = replay_all(client, store, traffic, settings)
    first, second = results[0][0], results[1][0]
    assert "psi_vs_previous" not in first          # nothing to compare with yet
    assert second["psi_vs_previous"] > settings.psi_alert
    assert second["drift_alert"]
    assert store.monitoring()["day"].tolist() == ["2018-02-14", "2018-02-15", "2018-02-16"]


def test_labels_arrive_one_day_later_and_are_scored(client, store, traffic, settings):
    results = replay_all(client, store, traffic, settings)
    assert [labelled for _, labelled in results] == [[], ["2018-02-14"], ["2018-02-15"]]
    labels = store.monitoring_of("2018-02-14")["labels"]
    assert 0 < labels["mcc"] <= 1


def test_analyst_decisions_override_the_ground_truth(client, store, traffic, settings):
    run_day(client, store, traffic, "2018-02-14", settings)
    window = store.window("2018-02-14")
    benign = int(window.loc[window["truth_label"] == 0, "flow_id"].iloc[0])
    store.decide(benign, "2018-02-14", "confirmed")
    _, y = day_labels(store, "2018-02-14")
    assert y[window["flow_id"].tolist().index(benign)] == 1
    assert y.sum() == window["truth_label"].sum() + 1


def test_export_writes_one_file_per_labelled_day(client, store, traffic, settings):
    replay_all(client, store, traffic, settings)
    paths = export_feedback(store, FEATURES, settings.feedback_uri)
    assert len(paths) == 2
    feedback = pd.read_parquet(paths[0])
    assert list(feedback.columns) == FEATURES + ["Label", "Attack", "day"]
    assert set(feedback["Attack"]) <= {"Benign", "DoS", "Unknown"}


def test_release_is_idempotent(client, store, traffic, settings):
    replay_all(client, store, traffic, settings)
    assert release_labels(store, settings.label_delay_days) == []
