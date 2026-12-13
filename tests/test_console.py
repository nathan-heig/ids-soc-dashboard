"""Console logic: traffic received, drift monitoring, labels, export (fake IDS API)."""

import pandas as pd
from conftest import FEATURES

from soc.ingest import Inbox
from soc.labels import day_labels, export_feedback, label_day


def receive_day(client, store, traffic, day, settings, inbox=None):
    inbox = inbox or Inbox()
    flows = traffic[traffic["day"] == day]
    for start in range(0, len(flows), 100):
        inbox.receive(client, day, flows.iloc[start:start + 100].drop(
            columns=["truth_label", "truth_family"]), FEATURES, settings.batch_size)
    info = client.info()
    return inbox.close(client, store, day, info["reference"], FEATURES, settings)


def labels_of(traffic, day):
    flows = traffic[traffic["day"] == day]
    return pd.DataFrame({"flow_id": flows["flow_id"], "label": flows["truth_label"],
                         "family": flows["truth_family"]})


def test_received_flows_are_saved_with_their_prediction(client, store, traffic, settings):
    receive_day(client, store, traffic, "2018-02-14", settings)
    window = store.window("2018-02-14")
    assert len(window) == (traffic["day"] == "2018-02-14").sum()
    assert {"predicted_class", "attack_probability", "model_version"} <= set(window.columns)
    assert "truth_label" not in window   # the ground truth never comes with the flows


def test_monitoring_flags_the_drifting_traffic(client, store, traffic, settings):
    first = receive_day(client, store, traffic, "2018-02-14", settings)
    second = receive_day(client, store, traffic, "2018-02-15", settings)
    assert "psi_vs_previous" not in first    # nothing to compare with yet
    assert second["psi_vs_previous"] > settings.psi_alert
    assert second["drift_alert"]


def test_labels_are_scored_and_name_the_attacks(client, store, traffic, settings):
    receive_day(client, store, traffic, "2018-02-14", settings)
    result = label_day(store, "2018-02-14", labels_of(traffic, "2018-02-14"))
    assert 0 < result["mcc"] <= 1 and result["attacks"] == ["DoS"]
    assert store.labelled_days() == ["2018-02-14"]


def test_analyst_decisions_override_the_labels(client, store, traffic, settings):
    receive_day(client, store, traffic, "2018-02-14", settings)
    labels = labels_of(traffic, "2018-02-14")
    label_day(store, "2018-02-14", labels)
    benign = int(labels.loc[labels["label"] == 0, "flow_id"].iloc[0])
    store.decide(benign, "2018-02-14", "confirmed")
    window, y, families = day_labels(store, "2018-02-14")
    i = window["flow_id"].tolist().index(benign)
    assert y[i] == 1 and families[i] == "Unknown"
    assert y.sum() == labels["label"].sum() + 1


def test_export_writes_one_file_per_labelled_day(client, store, traffic, settings):
    for day in ("2018-02-14", "2018-02-15"):
        receive_day(client, store, traffic, day, settings)
        label_day(store, day, labels_of(traffic, day))
    paths = export_feedback(store, FEATURES, settings.feedback_uri)
    assert len(paths) == 2
    feedback = pd.read_parquet(paths[0])
    assert list(feedback.columns) == FEATURES + ["Label", "Attack", "day"]
    assert set(feedback["Attack"]) <= {"Benign", "DoS"}
