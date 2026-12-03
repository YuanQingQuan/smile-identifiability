"""Evaluation: event-wise ESA-ADB metrics plus safety-specific operational metrics.

The evaluation program is independent: it reads only the run's saved outputs and the
held-out ground truth. Nothing here is ever visible to the training system.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .metrics.ESA_ADB_metrics import ESAScores

NANOS = 1e9


def events_for_channels(events: pd.DataFrame, channels):
    ev = events[events["Channel"].isin(channels)].copy()
    ev["StartTime"] = pd.to_datetime(ev["StartTime"])
    ev["EndTime"] = pd.to_datetime(ev["EndTime"])
    return ev


def binary_series_to_events(ts_epoch: np.ndarray, binary: np.ndarray):
    """Convert per-timestamp binary series to list of (start,end) epoch pairs."""
    evs = []
    start = None
    for i, b in enumerate(binary):
        if b and start is None:
            start = ts_epoch[i]
        elif not b and start is not None:
            evs.append((start, ts_epoch[i]))
            start = None
    if start is not None:
        evs.append((start, ts_epoch[-1]))
    return evs


def esa_event_metrics(alarm_bin: np.ndarray, ts_epoch: np.ndarray, events_df: pd.DataFrame,
                      categories=("Anomaly", "Rare Event")) -> dict:
    """Event-wise precision/recall/F0.5 with the official ESA-ADB correction."""
    sel = events_df[events_df["Category"].isin(categories)]
    if sel.empty:
        return dict(EW_precision=np.nan, EW_recall=np.nan, EW_F_0_5=np.nan, alarming_precision=np.nan)
    dts = pd.to_datetime(ts_epoch, unit="s")
    y_pred = np.empty((len(dts), 2), dtype=object)
    y_pred[:, 0] = dts
    y_pred[:, 1] = alarm_bin.astype(int)
    full_range = (pd.to_datetime(ts_epoch[0], unit="s"), pd.to_datetime(ts_epoch[-1], unit="s"))
    metric = ESAScores(betas=0.5, full_range=full_range,
                       select_labels={"Category": list(categories)})
    y_true = sel.drop(columns=[c for c in ["Channel"] if c in sel.columns])
    # ESAScores expects a df with ID/StartTime/EndTime + category columns
    score_input = y_true.copy()
    try:
        res = metric.score(score_input, y_pred)
    except Exception:
        # fall back: drop extra non-required columns
        keep = ["ID", "StartTime", "EndTime", "Category"]
        res = metric.score(score_input[[c for c in keep if c in score_input.columns]], y_pred)
    return {k.replace("EW_F_0.50", "EW_F_0_5").replace(".", "_"): float(v) for k, v in res.items()}


def operational_metrics(alarm_bin, ts_epoch, events_df, categories=("Anomaly",)):
    """Safety metrics computed directly from intervals (no dependency on ESA code)."""
    sel = events_df[events_df["Category"].isin(categories)]
    ev_pred = binary_series_to_events(ts_epoch, alarm_bin)
    detected, delays, missed = 0, [], 0
    for _, row in sel.iterrows():
        s = pd.to_datetime(row["StartTime"]).timestamp()
        e = pd.to_datetime(row["EndTime"]).timestamp()
        hit = None
        for ps, pe in ev_pred:
            if pe >= s and ps <= e:
                hit = max(ps, s)
                break
        if hit is not None:
            detected += 1
            delays.append((hit - s) / 3600.0)  # hours
        else:
            missed += 1
    total = len(sel)
    # false alarms: predicted events not overlapping any true event of these categories
    true_iv = [(pd.to_datetime(r["StartTime"]).timestamp(), pd.to_datetime(r["EndTime"]).timestamp())
               for _, r in events_df.iterrows()]
    fp_events = 0
    fp_seconds = 0.0
    for ps, pe in ev_pred:
        if not any(pe >= s and ps <= e for s, e in true_iv):
            fp_events += 1
            fp_seconds += pe - ps
    span = ts_epoch[-1] - ts_epoch[0]
    return dict(
        events_total=total, events_detected=detected, events_missed=missed,
        miss_rate=missed / total if total else np.nan,
        mean_detection_delay_h=float(np.mean(delays)) if delays else np.nan,
        max_detection_delay_h=float(np.max(delays)) if delays else np.nan,
        fp_events=fp_events, fp_hours=fp_seconds / 3600.0,
        fp_hours_per_year=fp_seconds / 3600.0 / (span / (365.25 * 86400)),
    )


def trimmed_mae(err: np.ndarray, cutoff_pct=95.0):
    """Trimmed MAE: mean absolute smoothed error after removing the top (100-cutoff)%."""
    out = []
    for c in range(err.shape[1]):
        e = err[:, c]
        e = e[np.isfinite(e)]
        if len(e) == 0:
            continue
        thr = np.percentile(e, cutoff_pct)
        out.append(e[e <= thr].mean())
    return float(np.mean(out)) if out else np.nan


def evaluate_run(run_dir, events_df, channels, stage_len=322560, sample_seconds=30):
    run_dir = Path(run_dir)
    z = np.load(run_dir / "stream_output.npz")
    alarm = z["alarm"].max(axis=1).astype(np.uint8)  # combined across channels like vgcl
    ts = z["ts"]
    err = z["err"].astype(np.float32)
    meta = json.load(open(run_dir / "run_meta.json"))

    res = {"run": str(run_dir), "method": meta["method"], "seed": meta["seed"]}
    sel = events_for_channels(events_df, channels)
    # restrict events to the actually-evaluated range: err is NaN beyond the last simulated stage
    finite = np.isfinite(err).any(axis=1)
    last_eval = int(np.max(np.flatnonzero(finite))) if finite.any() else len(ts) - 1
    t0 = pd.to_datetime(ts[0], unit="s")
    t1 = pd.to_datetime(ts[last_eval], unit="s")
    sel = sel[(sel["EndTime"] >= t0) & (sel["StartTime"] <= t1)]

    for cats, tag in [(("Anomaly", "Rare Event"), "all"), (("Anomaly",), "anomaly"), (("Rare Event",), "rare")]:
        m = esa_event_metrics(alarm, ts, sel, categories=cats)
        for k, v in m.items():
            res[f"{tag}_{k}"] = v
        op = operational_metrics(alarm, ts, sel, categories=cats)
        for k, v in op.items():
            res[f"{tag}_{k}"] = v

    res["trimmed_mae"] = trimmed_mae(err)
    res["n_updates"] = len(meta["updates"])
    res["n_accepted"] = sum(1 for u in meta["updates"] if u.get("accepted"))
    res["update_time_total"] = sum(u.get("train_time", 0) for u in meta["updates"])
    res["init_train_time"] = meta.get("init_train_time")
    res["infer_time"] = meta.get("infer_time")
    res["total_time"] = meta.get("total_time")
    res["gpu_peak_mb_max"] = max([u.get("gpu_peak_mb", 0) for u in meta["updates"]] or [0])

    # per-stage event metrics
    T = len(ts)
    n_stages = T // stage_len
    per_stage = []
    for st in range(n_stages):
        s0, s1 = st * stage_len, (st + 1) * stage_len
        st_sel = sel[(sel["StartTime"] >= pd.to_datetime(ts[s0], unit="s")) &
                     (sel["StartTime"] < pd.to_datetime(ts[s1 - 1], unit="s"))]
        m = esa_event_metrics(alarm[s0:s1], ts[s0:s1], st_sel, categories=("Anomaly", "Rare Event"))
        per_stage.append(dict(stage=st, f05=m.get("EW_F_0_5", np.nan),
                              recall=m.get("EW_recall", np.nan), precision=m.get("EW_precision", np.nan),
                              n_events=len(st_sel[st_sel["Category"] == "Anomaly"])))
    res["per_stage"] = per_stage
    return res
