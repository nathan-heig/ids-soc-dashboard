"""The player: sends the traffic of each day to the SOC console, as a
network sensor would, then the labels of the day before.

For each day:
    POST {console}/api/labels          labels of the day before (the night)
    POST {console}/api/flows           the flows, in batches (no ground truth)
    POST {console}/api/days/{day}/close
"""

import collections
import threading
import time

import numpy as np
import pandas as pd

from .traffic import family_name

TRUTH = ["truth_label", "truth_family", "day", "FLOW_START_MILLISECONDS",
         "FLOW_END_MILLISECONDS", "Label", "Attack"]
SPEEDS = {"slow": 5.0, "normal": 2.0, "fast": 0.3}


class ConsoleError(RuntimeError):
    pass


class Player:

    def __init__(self, traffic: pd.DataFrame, console, batch_size=1000, label_delay=1):
        self.traffic = traffic
        self.console = console            # httpx.Client with base_url = the console
        self.batch_size = batch_size
        self.label_delay = label_delay
        self.days = sorted(traffic["day"].unique())
        self.lock = threading.RLock()
        self.thread = None
        self.speed = "normal"
        self.reset_state()

    def reset_state(self):
        self.sent, self.labels_sent, self.results = [], [], {}
        self.current = None               # {"day", "sent", "total"} while sending
        self.playing = False
        self.log = collections.deque(maxlen=14)

    def say(self, text):
        self.log.appendleft(f"{time.strftime('%H:%M:%S')}  {text}")

    def post(self, path, content=None, json=None):
        try:
            if content is not None:
                response = self.console.post(path, content=content,
                                             headers={"Content-Type": "application/json"})
            else:
                response = self.console.post(path, json=json or {})
        except Exception as error:     # connection refused, timeout…
            raise ConsoleError(f"SOC console unreachable: {error}") from error
        if response.status_code != 200:
            raise ConsoleError(f"{path}: HTTP {response.status_code} {response.text[:200]}")
        return response.json()

    # ---------- one day ----------

    def next_day(self):
        remaining = [d for d in self.days if d not in self.sent]
        return remaining[0] if remaining else None

    def send_day(self, day):
        self.send_labels()        # the night: labels of the day before, then the new day
        flows = self.traffic[self.traffic["day"] == day]
        columns = [c for c in flows.columns if c not in TRUTH]
        with self.lock:
            self.current = {"day": day, "sent": 0, "total": len(flows)}
        for start in range(0, len(flows), self.batch_size):
            batch = flows.iloc[start:start + self.batch_size][columns]
            batch = batch.replace([np.inf, -np.inf], np.nan)
            records = batch.to_json(orient="records", date_format="iso")
            self.post("/api/flows", content=f'{{"day": "{day}", "flows": {records}}}')
            with self.lock:
                self.current["sent"] = start + len(batch)
        self.say(f"{day}: {len(flows):,} flows sent to the console (POST /api/flows)")
        result = self.post(f"/api/days/{day}/close")
        with self.lock:
            self.sent.append(day)
            self.current = None
            self.results[day] = result
        drift = "drift alert" if result.get("drift_alert") else "no drift"
        flagged = result.get("flagged_pct") or 0
        self.say(f"{day}: day closed, the model flagged {flagged:.0f} %, {drift}")

    def send_labels(self, final=False):
        """Labels of the days sent at least label_delay days ago (called each night,
        before the next day; final: also the last days, after the end)."""
        for i, day in enumerate(self.sent):
            if day in self.labels_sent or (not final and i + self.label_delay > len(self.sent)):
                continue
            flows = self.traffic[self.traffic["day"] == day]
            labels = pd.DataFrame({
                "flow_id": flows["flow_id"].astype(int),
                "label": flows["truth_label"].astype(int),
                "family": [family_name(f) if y == 1 else "Benign" for f, y in
                           zip(flows["truth_family"], flows["truth_label"], strict=True)],
            })
            result = self.post("/api/labels", content=(
                f'{{"day": "{day}", "labels": {labels.to_json(orient="records")}}}'))
            with self.lock:
                self.labels_sent.append(day)
            what = ", ".join(result.get("attacks") or []) or "no attack"
            self.say(f"{day}: labels sent (POST /api/labels): {what}")

    # ---------- play / pause ----------

    def _loop(self):
        try:
            while self.playing and (day := self.next_day()) is not None:
                self.send_day(day)
                if self.playing and self.next_day() is not None:
                    time.sleep(SPEEDS[self.speed])
            if self.next_day() is None:
                self.send_labels(final=True)
                self.say("Every day has been sent.")
        except ConsoleError as error:
            self.say(str(error))
        finally:
            with self.lock:
                self.playing = False
                self.current = None

    def play(self):
        with self.lock:
            if self.playing or self.next_day() is None:
                return
            self.playing = True
            self.thread = threading.Thread(target=self._loop, daemon=True)
            self.thread.start()

    def pause(self):
        self.playing = False

    def step(self):
        """Send one day (when not playing)."""
        if self.playing or (self.thread and self.thread.is_alive()):
            return
        day = self.next_day()
        if day is not None:
            self.playing = False
            self.thread = threading.Thread(target=lambda: self._send_one(day), daemon=True)
            self.thread.start()

    def _send_one(self, day):
        try:
            self.send_day(day)
            if self.next_day() is None:
                self.send_labels(final=True)
        except ConsoleError as error:
            self.say(str(error))
            with self.lock:
                self.current = None

    def restart(self):
        self.playing = False
        if self.thread and self.thread.is_alive():
            self.thread.join(timeout=120)
        self.post("/api/reset")
        with self.lock:
            speed = self.speed
            self.reset_state()
            self.speed = speed
        self.say("Restarted: the console was reset.")

    def run(self, days=None):
        """Headless: send the next `days` days (all when None) right away."""
        count = len(self.days) if days is None else days
        for _ in range(count):
            day = self.next_day()
            if day is None:
                break
            self.send_day(day)
            print(self.log[0] if self.log else day)
        if self.next_day() is None:
            self.send_labels(final=True)
