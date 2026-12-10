"""Delayed labels. The SOC labels each replayed day `label_delay_days`
days later: the analyst decisions on alerts are kept, the other flows
take their ground truth (the simulated analysts). Labelled days are
exported for the retraining of the IDS (data/feedback/ of the ML
repository)."""

import fsspec
import numpy as np
import pandas as pd


def day_labels(store, day):
    """Label of each flow of a day: the analyst decision when there is
    one (confirmed = attack, false_positive = benign), otherwise the
    ground truth."""
    window = store.window(day)
    labels = pd.Series(window["truth_label"].astype(int).to_numpy(), index=window["flow_id"])
    decisions = store.decisions(day)
    if not decisions.empty:
        decided = decisions.set_index("flow_id")["status"].eq("confirmed").astype(int)
        labels.update(decided)
    return window, labels.to_numpy()


def mcc(y, pred):
    tp = float(np.sum((y == 1) & (pred == 1)))
    tn = float(np.sum((y == 0) & (pred == 0)))
    fp = float(np.sum((y == 0) & (pred == 1)))
    fn = float(np.sum((y == 1) & (pred == 0)))
    denominator = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    return (tp * tn - fp * fn) / denominator if denominator else 0.0


def scores(y, pred):
    """Metrics of a labelled window: MCC (main), recall, false positive rate."""
    attack, benign = y == 1, y == 0
    return {
        "mcc": float(mcc(y, pred)) if attack.any() and benign.any() else None,
        "recall": float(pred[attack].mean()) if attack.any() else None,
        "false_positive_%": float(100 * pred[benign].mean()) if benign.any() else None,
        "attack_%": float(100 * y.mean()),
    }


def release_labels(store, delay_days):
    """Label the days replayed at least delay_days days ago, and score
    the predictions the API made on them. Returns the labelled days."""
    days = store.days()
    labelled = set(store.labelled_days())
    released = []
    for i, day in enumerate(days):
        if day in labelled or i + delay_days >= len(days):
            continue
        window, y = day_labels(store, day)
        store.save_monitoring(day, {"labels": scores(y, window["predicted_class"].to_numpy())})
        store.mark_labelled(day)
        released.append(day)
    return released


def export_feedback(store, features, uri):
    """Write each labelled day to <uri>/<day>.parquet (the model
    features, Label, Attack): the retraining data of the ML repository.
    uri is a folder or gs://bucket/path."""
    written = []
    fs, root = fsspec.core.url_to_fs(uri)
    fs.makedirs(root, exist_ok=True)
    for day in store.labelled_days():
        window, y = day_labels(store, day)
        feedback = window[features].copy()
        feedback["Label"] = y
        feedback["Attack"] = np.where(y == 1, window["truth_family"].where(
            window["truth_label"] == 1, "Unknown"), "Benign")
        feedback["day"] = day
        path = f"{root.rstrip('/')}/{day}.parquet"
        with fs.open(path, "wb") as file:
            feedback.to_parquet(file, index=False)
        written.append(path)
    return written
