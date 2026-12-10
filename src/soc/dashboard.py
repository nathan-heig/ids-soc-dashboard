"""SOC console (Streamlit): streamlit run src/soc/dashboard.py

    Alerts       flows flagged by the IDS, why (3 features with the
                 highest SHAP contribution, asked to the API on
                 demand) and the analyst decision
    Monitoring   drift signals per day, drift alerts, MCC once the
                 labels arrive
    Retraining   labelled days, exported for the ML repository
"""

import altair as alt
import pandas as pd
import streamlit as st

from soc.api import IdsApiError, IdsClient
from soc.labels import export_feedback
from soc.replay import next_day, run_day
from soc.settings import Settings
from soc.store import Store
from soc.traffic import load_traffic, traffic_exists

st.set_page_config(page_title="IDS SOC console", page_icon="🛡️", layout="wide")
settings = Settings()


@st.cache_resource
def resources():
    return IdsClient(settings.api_url), Store(settings.state_dir)


@st.cache_data
def traffic():
    return load_traffic(settings.traffic_uri)


def threshold_chart(data, column, threshold, title):
    line = alt.Chart(data).mark_line(point=True).encode(
        x=alt.X("day:N", title=None),
        y=alt.Y(f"{column}:Q", title=title),
        tooltip=["day", alt.Tooltip(f"{column}:Q", format=".3f")],
    )
    if threshold is None:
        return line.properties(height=220)
    rule = alt.Chart(pd.DataFrame({"t": [threshold]})).mark_rule(
        color="#d1495b", strokeDash=[4, 4]).encode(y="t:Q")
    return (line + rule).properties(height=220)


client, store = resources()

# ============================================================
# SIDEBAR: API STATUS AND REPLAY
# ============================================================

with st.sidebar:
    st.title("🛡️ IDS SOC console")
    try:
        info = client.info()
    except IdsApiError as error:
        st.error(str(error))
        st.stop()
    st.success(f"API up: **{info['model']}**")
    st.caption(f"`{info['model_version']}`")

    st.subheader("Traffic replay")
    if not traffic_exists(settings.traffic_uri):
        st.warning(f"No traffic file ({settings.traffic_uri}): run `soc traffic` first.")
    else:
        upcoming = next_day(store, traffic())
        if upcoming is None:
            st.info("Every day has been replayed.")
        elif st.button(f"Replay {upcoming}", type="primary", width="stretch"):
            bar = st.progress(0.0, text=f"Sending {upcoming} to the API…")
            result, labelled = run_day(client, store, traffic(), upcoming, settings,
                                       progress=bar.progress)
            if result["drift_alert"]:
                st.toast(f"Drift alert on {upcoming}", icon="🚨")
            st.rerun()
    if st.button("Reset", width="stretch"):
        store.reset()
        st.rerun()

days = store.days()
if not days:
    st.info("Nothing replayed yet: replay a day from the sidebar (or `soc replay`).")
    st.stop()

alerts_tab, monitoring_tab, retraining_tab = st.tabs(
    ["🚨 Alerts", "📈 Monitoring", "🔁 Retraining"])

# ============================================================
# ALERTS
# ============================================================

with alerts_tab:
    day = st.selectbox("Day", days, index=len(days) - 1)
    window = store.window(day)
    alerts = window[window["predicted_class"] == 1].copy()
    alerts["status"] = alerts["flow_id"].map(
        store.decisions(day).set_index("flow_id")["status"]).fillna("open")

    k = st.columns(4)
    k[0].metric("Flows", f"{len(window):,}")
    k[1].metric("Alerts", f"{len(alerts):,}")
    k[2].metric("Confirmed", int((alerts["status"] == "confirmed").sum()))
    k[3].metric("False positives", int((alerts["status"] == "false_positive").sum()))

    shown = alerts.sort_values("attack_probability", ascending=False).head(500)
    left, right = st.columns([3, 2])
    selection = left.dataframe(
        shown[["flow_id", "ts", "attack_probability", "status"]],
        hide_index=True, width="stretch", height=420,
        on_select="rerun", selection_mode="single-row",
        column_config={"attack_probability": st.column_config.ProgressColumn(
            "Attack probability", min_value=0.0, max_value=1.0, format="%.2f")},
    )
    with right:
        if not selection.selection.rows:
            st.caption("Select an alert to see why the IDS flagged it.")
        else:
            alert = shown.iloc[selection.selection.rows[0]]
            flow_id = int(alert["flow_id"])
            flow = window.loc[window["flow_id"] == flow_id, info["features"]]
            contributions = client.contributions(flow).iloc[0]
            top = contributions.nlargest(3).rename("contribution").to_frame()
            top["value"] = flow.iloc[0][top.index]
            st.markdown(f"#### Flow {flow_id} · {alert['status']}")
            st.markdown("**Why it was flagged**: features that raised its attack score most")
            st.dataframe(top, width="stretch")
            b1, b2 = st.columns(2)
            if b1.button("✅ Confirm attack", width="stretch"):
                store.decide(flow_id, day, "confirmed")
                st.rerun()
            if b2.button("❌ False positive", width="stretch"):
                store.decide(flow_id, day, "false_positive")
                st.rerun()

# ============================================================
# MONITORING
# ============================================================

with monitoring_tab:
    records = [{k: v for k, v in r.items() if k != "attribution"}
               for r in store.monitoring().to_dict("records")]
    monitoring = pd.json_normalize(records, max_level=1)
    monitoring.columns = [c.replace(".", "_").replace("%", "pct") for c in monitoring.columns]

    last = monitoring.iloc[-1]
    if last["drift_alert"]:
        st.error(f"🚨 Drift alert on {last['day']}: the traffic changed for the model.")
    else:
        st.success(f"No drift alert on {last['day']}.")

    c1, c2 = st.columns(2)
    if "attribution_drift_vs_previous" in monitoring:
        c1.altair_chart(threshold_chart(monitoring, "attribution_drift_vs_previous",
                                        settings.attribution_alert,
                                        "Attribution drift vs previous day"),
                        width="stretch")
        c2.altair_chart(threshold_chart(monitoring, "psi_vs_previous", settings.psi_alert,
                                        "Highest feature PSI vs previous day"),
                        width="stretch")
    c3, c4 = st.columns(2)
    c3.altair_chart(threshold_chart(monitoring, "flagged_pct", None, "Flows flagged (%)"),
                    width="stretch")
    if "labels_mcc" in monitoring:
        c4.altair_chart(threshold_chart(monitoring.dropna(subset=["labels_mcc"]),
                                        "labels_mcc", None, "MCC once labelled"),
                        width="stretch")

    with st.expander("All results"):
        st.dataframe(monitoring, hide_index=True, width="stretch")

# ============================================================
# RETRAINING
# ============================================================

with retraining_tab:
    labelled = store.labelled_days()
    st.markdown(
        f"Labels arrive {settings.label_delay_days} day(s) after the replay. Labelled days: "
        f"**{', '.join(labelled) or 'none yet'}**.\n\n"
        "Export them, then in mlops-project-2026: copy them to `data/feedback/` and run "
        "`make retrain`. The challenger is compared with the champion; merging its pull "
        "request with a release label deploys it."
    )
    if st.button("Export labelled days", type="primary", disabled=not labelled):
        paths = export_feedback(store, info["features"], settings.feedback_uri)
        st.success(f"{len(paths)} day(s) exported to `{settings.feedback_uri}`")
