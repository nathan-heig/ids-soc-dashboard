"""Labels. The labels of a day reach the SOC one day later (POST
/api/labels, sent by the simulator in the demo): they stand for the
analysts and the investigations that find out what each flow was. The
analyst decisions on alerts take precedence over them. Labelled days are
exported for the retraining of the IDS (data/feedback/ of the ML
repository)."""

import fsspec
import numpy as np
import pandas as pd


def day_labels(store, day):
    """Window of a labelled day and the label of each of its flows: the
    analyst decision when there is one (confirmed = attack,
    false_positive = benign), otherwise the label received."""
    window = store.window(day)
    received = store.labels(day).set_index("flow_id")
    labels = window["flow_id"].map(received["label"]).fillna(0).astype(int)
    families = window["flow_id"].map(received["family"]).fillna("Benign")
    decisions = store.decisions(day)
    if not decisions.empty:
        decided = decisions.set_index("flow_id")["status"].eq("confirmed").astype(int)
        override = window["flow_id"].map(decided)
        labels = override.fillna(labels).astype(int)
        families = families.where(~((override == 1) & (families == "Benign")), "Unknown")
        families = families.where(override != 0, "Benign")
    return window, labels.to_numpy(), families.to_numpy()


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


def label_day(store, day, labels: pd.DataFrame):
    """Save the labels received for a day (flow_id, label, family) and
    score the predictions the API made on it."""
    labels = labels[["flow_id", "label", "family"]].copy()
    labels["label"] = labels["label"].astype(int)
    store.save_labels(day, labels)
    window, y, families = day_labels(store, day)
    result = scores(y, window["predicted_class"].to_numpy())
    if "shadow_class" in window and window["shadow_class"].notna().all():
        result["shadow"] = scores(y, window["shadow_class"].astype(int).to_numpy())
    attacks = pd.Series(families[y == 1]).value_counts()
    result["attacks"] = [str(f) for f in attacks.index[:2]]
    store.save_monitoring(day, {"labels": result})
    store.mark_labelled(day)
    return result


def export_feedback(store, features, uri):
    """Write each labelled day to <uri>/<day>.parquet (the model
    features, Label, Attack): the retraining data of the ML repository.
    uri is a folder or gs://bucket/path."""
    written = []
    fs, root = fsspec.core.url_to_fs(uri)
    fs.makedirs(root, exist_ok=True)
    for day in store.labelled_days():
        window, y, families = day_labels(store, day)
        feedback = window[features].copy()
        feedback["Label"] = y
        feedback["Attack"] = families
        feedback["day"] = day
        path = f"{root.rstrip('/')}/{day}.parquet"
        with fs.open(path, "wb") as file:
            feedback.to_parquet(file, index=False)
        written.append(path)
    return written
