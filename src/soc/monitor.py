"""Monitoring of one replayed window (a day), without labels:

    flagged_%                share of flows the API flags as attacks
    psi_vs_reference         highest feature PSI vs the training data
    psi_vs_previous          highest feature PSI vs the previous window
    attribution_drift_*      change of what the deployed model looks
                             at (SHAP), vs the training data and vs the
                             previous window explained by the same model

Drift alert: attribution drift or PSI vs the previous window above its
threshold (vs the training data for the first window). Thresholds and
signals are the ones of iteration 2 of the replay experiment.
"""

from . import drift


def attribution_profile(client, flows, n, seed=0):
    sample = flows.sample(min(n, len(flows)), random_state=seed)
    return client.contributions(sample).abs().mean()


def monitor_day(client, store, day, reference, features, settings):
    window = store.window(day)
    X = window[features]
    result = {
        "model_version": str(window["model_version"].iloc[-1]),
        "flows": int(len(window)),
        "flagged_%": float(100 * window["predicted_class"].mean()),
    }

    psi_reference = {
        f: drift.psi_from_bins(reference["features"][f]["edges"],
                               reference["features"][f]["shares"], X[f])
        for f in features if f in reference["features"]
    }
    result["psi_vs_reference"], result["psi_top_feature_reference"] = drift.max_psi(psi_reference)

    profile = attribution_profile(client, X, settings.explain_sample)
    result["attribution_drift_vs_reference"] = drift.attribution_drift(
        profile, reference["attribution"])
    result["attribution"] = drift.shares(profile).round(4).to_dict()

    previous_day = store.previous_day(day)
    if previous_day is None:
        attribution, psi = (result["attribution_drift_vs_reference"],
                            result["psi_vs_reference"])
    else:
        previous = store.window(previous_day)[features]
        result["psi_vs_previous"], result["psi_top_feature_previous"] = drift.max_psi(
            {f: drift.psi(previous[f], X[f]) for f in features})
        # The model deployed now, on the previous window: only the
        # data changed between the two profiles.
        result["attribution_drift_vs_previous"] = drift.attribution_drift(
            profile, attribution_profile(client, previous, settings.explain_sample))
        attribution, psi = (result["attribution_drift_vs_previous"],
                            result["psi_vs_previous"])

    if "shadow_class" in window and window["shadow_class"].notna().all():
        result["shadow_flagged_%"] = float(100 * window["shadow_class"].mean())

    result["drift_alert"] = bool(
        attribution > settings.attribution_alert or psi > settings.psi_alert)
    store.save_monitoring(day, result)
    return result
