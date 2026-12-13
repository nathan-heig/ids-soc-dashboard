"""Traffic received by the console: the network sensor (the simulator in
the demo) posts the flows of a day in batches; each batch is forwarded to
the IDS API, and the day is monitored when the sensor closes it."""

import pandas as pd

from .monitor import monitor_day


class Inbox:
    """Flows of the days still open, with their prediction."""

    def __init__(self):
        self.open = {}

    def receive(self, client, day, flows: pd.DataFrame, features, batch_size, shadow=None):
        """Forward a batch to /predict and keep it with the prediction."""
        missing = sorted(set(features) - set(flows.columns))
        if missing:
            raise ValueError(f"Missing features: {missing}")
        flows = flows.copy()
        flows[features] = flows[features].apply(pd.to_numeric, errors="coerce")  # null -> NaN
        predictions = client.predict(flows[features], batch_size=batch_size)
        keep = [c for c in ("flow_id", "ts") if c in flows.columns]
        batch = flows[keep + features].join(predictions)
        shadow_prediction = shadow.predict(batch[features]) if shadow else None
        if shadow_prediction is not None:
            batch["shadow_class"], batch["shadow_probability"] = shadow_prediction
        self.open.setdefault(day, []).append(batch)
        return batch

    def size(self, day):
        return sum(len(b) for b in self.open.get(day, []))

    def close(self, client, store, day, reference, features, settings):
        """End of a day: save its flows and monitor them (drift)."""
        batches = self.open.pop(day, None)
        if not batches:
            raise ValueError(f"No flow received for {day}.")
        window = pd.concat(batches, ignore_index=True)
        store.save_window(day, window)
        return monitor_day(client, store, day, reference, features, settings)
