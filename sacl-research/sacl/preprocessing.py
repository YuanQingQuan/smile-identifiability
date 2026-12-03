"""Preprocessing: raw ESA-Mission folder -> compact compressed npz for selected channels.

Replicates the essential steps of the official ESA-ADB preparation
(kplabs-pl/ESA-ADB notebooks/data-prep) but only for the channels the continual
learning study uses, and as numeric arrays instead of giant CSVs:
  - zero-order-hold resampling to 30 s over the union time range
  - per-channel binary labels from labels.csv + anomaly_types.csv categories
  - derivative channels (4-11) handling is irrelevant for channels 41-46 / 18-28,
    but kept as a parameter for completeness.

Output: mission_dir/processed_<tag>.npz with arrays values (T,C) float32,
labels (T,C) uint8, ts int64 epoch seconds, plus meta json.
"""
import json
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd

LABEL_CODES = {"Anomaly": 1, "Rare Event": 2}


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def preprocess_mission(mission_dir, channels, out_path, resample_seconds=30):
    mission_dir = Path(mission_dir)
    labels = pd.read_csv(mission_dir / "labels.csv", parse_dates=["StartTime", "EndTime"])
    types = pd.read_csv(mission_dir / "anomaly_types.csv")
    for c in ["StartTime", "EndTime"]:
        labels[c] = pd.to_datetime(labels[c], utc=True).dt.tz_localize(None)
    cat_map = dict(zip(types["ID"], types["Category"]))
    labels["Category"] = labels["ID"].map(cat_map)

    checksums = {}
    series = {}
    for ch in channels:
        p = mission_dir / "channels" / f"{ch}.zip"
        checksums[ch] = sha256_file(p)
        df = pd.read_pickle(p)
        df = df.rename(columns={ch: "value"})
        df.index = pd.to_datetime(df.index)
        if df.index.tz is not None:
            df.index = df.index.tz_localize(None)
        series[ch] = df
    # unified time range
    start = min(df.index[0] for df in series.values()).floor(f"{resample_seconds}s")
    end = max(df.index[-1] for df in series.values()).ceil(f"{resample_seconds}s")
    idx = pd.date_range(start, end, freq=f"{resample_seconds}s")
    T = len(idx)
    C = len(channels)
    values = np.zeros((T, C), dtype=np.float32)
    lab = np.zeros((T, C), dtype=np.uint8)
    for ci, ch in enumerate(channels):
        df = series[ch]
        rs = df["value"].reindex(idx, method="ffill")
        rs.iloc[0] = df["value"].iloc[0]
        rs = rs.ffill().bfill()
        values[:, ci] = rs.values.astype(np.float32)
        # labels
        sub = labels[labels["Channel"] == ch]
        arr = np.zeros(T, dtype=np.uint8)
        for _, row in sub.iterrows():
            m = (idx >= row["StartTime"]) & (idx <= row["EndTime"])
            arr[m] = LABEL_CODES.get(row["Category"], 3)
        lab[:, ci] = arr
    ts = idx.values.astype("datetime64[s]").astype(np.int64)
    meta = dict(channels=channels, start=str(start), end=str(end), n_points=T,
                resample_seconds=resample_seconds, checksums=checksums,
                source=str(mission_dir))
    np.savez_compressed(out_path, values=values, labels=lab, ts=ts, meta=json.dumps(meta))
    print(f"saved {out_path}: {T} points x {C} channels, {T*C*4/1e9:.2f} GB values")
    return meta


def load_processed(path):
    z = np.load(path, allow_pickle=False)
    meta = json.loads(str(z["meta"]))
    return dict(values=z["values"], labels=z["labels"], ts=z["ts"], meta=meta)
