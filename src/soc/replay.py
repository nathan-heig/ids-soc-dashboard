"""Accelerated replay: the flows of a day are sent to the IDS API in
batches, as the network sensor would, then the day is monitored and
the labels of older days are released."""

import pandas as pd

from .labels import release_labels
from .monitor import monitor_day

KEEP = ["flow_id", "ts", "truth_label", "truth_family"]


def next_day(store, traffic):
    """First day of the traffic not replayed yet, or None."""
    done = set(store.days())
    remaining = [d for d in sorted(traffic["day"].unique()) if d not in done]
    return remaining[0] if remaining else None


def replay_day(client, store, traffic, day, features, batch_size, progress=None):
    """Send the flows of a day to the API and save them with their prediction."""
    flows = traffic[traffic["day"] == day]
    predictions = []
    for start in range(0, len(flows), batch_size):
        batch = flows.iloc[start:start + batch_size]
        predictions.append(client.predict(batch[features], batch_size=batch_size))
        if progress:
            progress(min(1.0, (start + len(batch)) / len(flows)))
    window = flows[KEEP + features].join(pd.concat(predictions))
    store.save_window(day, window.reset_index(drop=True))
    return window


def run_day(client, store, traffic, day, settings, progress=None):
    """One day of production: replay, monitoring, delayed labels."""
    info = client.info()
    features = info["features"]
    replay_day(client, store, traffic, day, features, settings.batch_size, progress)
    result = monitor_day(client, store, day, info["reference"], features, settings)
    labelled = release_labels(store, settings.label_delay_days)
    return result, labelled
