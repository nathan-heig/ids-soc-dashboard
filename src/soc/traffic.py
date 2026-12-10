"""Traffic to replay: a sample of NF-CICIDS2018-v3 (NetFlow v3, the
same 53 features as the training data of the IDS), one window per
day. The ground truth is kept as truth_label / truth_family: only the
simulated SOC and the delayed evaluation read it, never the IDS."""

from pathlib import Path

import fsspec
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

IDENTIFIERS = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR"]


def build_traffic(source, out, fraction=0.01, min_flows=500, seed=42):
    """Sample `fraction` of the flows of each day and save them sorted
    by start time. Days with fewer than min_flows sampled flows are
    dropped (27 Feb 2018 has almost no traffic)."""
    rng = np.random.default_rng(seed)
    parts = []
    for batch in pq.ParquetFile(source).iter_batches(batch_size=1_000_000):
        part = batch.to_pandas()
        parts.append(part[rng.random(len(part)) < fraction])
    df = pd.concat(parts, ignore_index=True).drop(columns=IDENTIFIERS, errors="ignore")

    df = df.rename(columns={"Label": "truth_label", "Attack": "truth_family"})
    df["ts"] = pd.to_datetime(df["FLOW_START_MILLISECONDS"], unit="ms")
    df["day"] = df["ts"].dt.strftime("%Y-%m-%d")
    df = df.sort_values("ts", kind="stable")
    sizes = df["day"].value_counts()
    df = df[df["day"].isin(sizes.index[sizes >= min_flows])].reset_index(drop=True)
    df.insert(0, "flow_id", np.arange(len(df)))

    Path(out).parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out, index=False)
    return df.groupby("day").agg(flows=("flow_id", "size"), attack_share=("truth_label", "mean"))


def traffic_exists(uri):
    fs, path = fsspec.core.url_to_fs(uri)
    return fs.exists(path)


def load_traffic(uri):
    return pd.read_parquet(uri)
