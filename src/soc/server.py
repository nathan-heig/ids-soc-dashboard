"""SOC console: one HTML page (static/index.html) and a JSON API. Run with
`soc serve` (http://localhost:8501).

Traffic comes in (from the network sensor, the simulator in the demo):
    POST /api/flows               {"day", "flows": [...]}: forwarded to the IDS API
    POST /api/days/{day}/close    end of the day: drift monitoring
    POST /api/labels              {"day", "labels": [...]}: labels, one day later
    POST /api/reset               forget everything (new demo)
What the page reads:
    GET  /api/state               received days, monitoring, labels, model
    GET  /api/alerts, /api/explain, POST /api/decision, POST /api/export
"""

import threading
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel

from .api import IdsApiError, IdsClient
from .ingest import Inbox
from .labels import export_feedback, label_day
from .settings import Settings
from .shadow import Shadow
from .store import Store

STATIC = Path(__file__).parent / "static"


class Flows(BaseModel):
    day: str
    flows: list[dict[str, Any]]


class Labels(BaseModel):
    day: str
    labels: list[dict[str, Any]]   # flow_id, label (0/1), family


class Decision(BaseModel):
    day: str
    flow_id: int
    status: Literal["confirmed", "false_positive"]


def number(value):
    """JSON-safe float (None for missing or NaN)."""
    return None if value is None or pd.isna(value) else float(value)


def create_app(settings=None, client=None):
    settings = settings or Settings()
    client = client or IdsClient(settings.api_url)
    store = Store(settings.state_dir)
    inbox = Inbox()
    modes = ("deployed", "on_alert", "retrained", "compare")
    if settings.mode not in modes:
        raise ValueError(f"SOC_MODE: one of {modes}, not {settings.mode!r}")
    # the retrained model scores the traffic
    replaces = settings.mode in ("on_alert", "retrained")
    shadow = (Shadow(settings.shadow_base, model=settings.shadow_model, ml_dir=settings.ml_dir)
              if settings.mode != "deployed" else None)

    def model_now():
        """The model that scores the traffic: the last retrained one in on_alert and
        retrained modes (once there is one), otherwise the IDS API."""
        if replaces and shadow.current is not None:
            return shadow.current
        return client
    lock = threading.Lock()

    def info():
        try:
            return client.info()
        except IdsApiError as error:
            raise HTTPException(503, str(error)) from error

    def describe(day, m):
        """Monitoring and labels of a received day, flattened for the page."""
        first = "psi_vs_previous" not in m      # the first day is compared with training
        psi = m.get("psi_vs_reference" if first else "psi_vs_previous")
        attribution = m.get("attribution_drift_vs_reference" if first
                            else "attribution_drift_vs_previous")
        labels = m.get("labels") or {}
        shadow_labels = labels.get("shadow") or {}
        return {
            "day": day,
            "flows": m.get("flows"),
            "flagged_pct": number(m.get("flagged_%")),
            "psi": number(psi),
            "psi_feature": m.get("psi_top_feature_reference" if first
                                 else "psi_top_feature_previous"),
            "attribution": number(attribution),
            "compared_with": "training data" if first else "the day before",
            "drift_alert": bool(m.get("drift_alert")),
            "psi_alert": psi is not None and psi > settings.psi_alert,
            "attribution_alert": (attribution is not None
                                  and attribution > settings.attribution_alert),
            "labelled": bool(labels),
            "attacks": labels.get("attacks"),
            "attack_pct": number(labels.get("attack_%")),
            "mcc": number(labels.get("mcc")),
            "recall": number(labels.get("recall")),
            "false_positive_pct": number(labels.get("false_positive_%")),
            "shadow_flagged_pct": number(m.get("shadow_flagged_%")),
            "shadow_mcc": number(shadow_labels.get("mcc")),
        }

    app = FastAPI(title="IDS SOC console")

    @app.get("/", include_in_schema=False)
    def page():
        return FileResponse(STATIC / "index.html")

    @app.get("/api/health")
    def health():
        return {"ok": True}

    # ---------- traffic in ----------

    @app.post("/api/flows")
    def flows(body: Flows):
        model = info()
        if body.day in store.days():
            raise HTTPException(409, f"{body.day} is already closed.")
        frame = pd.DataFrame(body.flows)
        try:
            batch = inbox.receive(model_now(), body.day, frame, model["features"],
                                  settings.batch_size,
                                  shadow if settings.mode == "compare" else None)
        except ValueError as error:
            raise HTTPException(422, str(error)) from error
        except IdsApiError as error:
            raise HTTPException(503, str(error)) from error
        return {"day": body.day, "received": len(batch),
                "flagged": int(batch["predicted_class"].sum()),
                "total": inbox.size(body.day)}

    @app.post("/api/days/{day}/close")
    def close(day: str):
        model = info()
        with lock:
            try:
                result = inbox.close(model_now(), store, day, model["reference"],
                                     model["features"], settings)
            except ValueError as error:
                raise HTTPException(409, str(error)) from error
            except IdsApiError as error:
                raise HTTPException(503, str(error)) from error
        return describe(day, result)

    @app.post("/api/labels")
    def labels(body: Labels):
        if body.day not in store.days():
            raise HTTPException(404, f"{body.day} has not been received.")
        with lock:
            result = label_day(store, body.day, pd.DataFrame(body.labels))
            # The night: retrain on the labels, every night or only after a drift alert
            alert = bool((store.monitoring_of(body.day) or {}).get("drift_alert"))
            if shadow is not None and (settings.mode != "on_alert" or alert):
                shadow.retrain(store, info()["features"])
        return {"day": body.day, "mcc": number(result.get("mcc")),
                "attacks": result["attacks"]}

    @app.post("/api/reset")
    def reset():
        with lock:
            inbox.open.clear()
            store.reset()
            if shadow is not None:
                shadow.reset()
        return {"ok": True}

    # ---------- what the page reads ----------

    @app.get("/api/state")
    def state():
        model = info()
        days = [describe(d, store.monitoring_of(d) or {}) for d in store.days()]
        retrained = replaces and shadow.current is not None
        how = "after each drift alert" if settings.mode == "on_alert" else "each night"
        receiving = [{"day": d, "flows": inbox.size(d)} for d in sorted(inbox.open)]
        return {
            "mode": settings.mode,
            "model": f"{shadow.display_name}, retrained {how}" if retrained else model.get("model"),
            "retrains": shadow.retrains if shadow is not None else 0,
            "model_version": shadow.current.version if retrained else model.get("model_version"),
            "deployed_model": model.get("model_version"),
            "api_url": settings.api_url,
            "days": days,
            "receiving": receiving[0] if receiving else None,
            "thresholds": {"psi": settings.psi_alert, "attribution": settings.attribution_alert},
            "shadow": None if shadow is None else {"trained_on": shadow.trained_on},
        }

    @app.get("/api/alerts")
    def alerts(day: str, limit: int = 300):
        if day not in store.days():
            raise HTTPException(404, f"{day} has not been received.")
        window = store.window(day)
        flagged = window[window["predicted_class"] == 1].copy()
        decided = store.decisions(day).set_index("flow_id")["status"]
        flagged["status"] = flagged["flow_id"].map(decided).astype(object).fillna("open")
        shown = flagged.sort_values("attack_probability", ascending=False).head(limit)
        return {
            "flows": int(len(window)),
            "alerts": int(len(flagged)),
            "confirmed": int((flagged["status"] == "confirmed").sum()),
            "false_positives": int((flagged["status"] == "false_positive").sum()),
            "rows": [{"flow_id": int(r.flow_id), "ts": str(getattr(r, "ts", "")),
                      "probability": float(r.attack_probability), "status": r.status}
                     for r in shown.itertuples()],
        }

    @app.get("/api/explain")
    def explain(day: str, flow_id: int):
        if day not in store.days():
            raise HTTPException(404, f"{day} has not been received.")
        features = info()["features"]
        window = store.window(day)
        flow = window.loc[window["flow_id"] == flow_id, features]
        if flow.empty:
            raise HTTPException(404, f"No flow {flow_id} on {day}.")
        version = str(window.loc[window["flow_id"] == flow_id, "model_version"].iloc[0])
        explainer = shadow.versions.get(version, client) if shadow is not None else client
        try:
            contributions = explainer.contributions(flow).iloc[0]
        except IdsApiError as error:
            raise HTTPException(503, str(error)) from error
        top = contributions.nlargest(3)
        return {"flow_id": flow_id, "method": getattr(explainer, "method", "SHAP"), "features": [
            {"feature": f, "contribution": float(c), "value": number(flow.iloc[0][f])}
            for f, c in top.items()]}

    @app.post("/api/decision")
    def decision(body: Decision):
        store.decide(body.flow_id, body.day, body.status)
        return {"ok": True}

    @app.post("/api/export")
    def export():
        paths = export_feedback(store, info()["features"], settings.feedback_uri)
        return {"days": len(paths), "uri": settings.feedback_uri}

    return app


def serve(host="127.0.0.1", port=8501):
    import uvicorn

    uvicorn.run(create_app(), host=host, port=port, log_level="warning")
