"""Synthetic mission generator with ESA-like structure - ONLY for pipeline smoke tests,
never reported as experimental evidence."""
import numpy as np
import pandas as pd


def make_synth_mission(n_channels=6, days=120, sample_seconds=30, seed=0,
                       drift=True, n_anomalies=12):
    rng = np.random.default_rng(seed)
    T = int(days * 86400 / sample_seconds)
    ts = pd.date_range("2007-01-01", periods=T, freq=f"{sample_seconds}s")
    t = np.arange(T)
    values = np.zeros((T, n_channels), dtype=np.float32)
    for c in range(n_channels):
        daily = np.sin(2 * np.pi * t / (2880) + rng.uniform(0, 6))
        slow = np.sin(2 * np.pi * t / (2880 * 14) + rng.uniform(0, 6))
        noise = rng.normal(0, 0.05, T)
        base = daily * rng.uniform(0.5, 1.5) + slow * rng.uniform(0.3, 1.0) + noise + rng.uniform(-1, 1)
        if drift and c in (0, 3):
            # slow operational drift (normal state change) halfway through
            ramp = np.clip((t - T * 0.45) / (T * 0.1), 0, 1) * rng.uniform(0.8, 1.5)
            base = base + ramp
        values[:, c] = base.astype(np.float32)
    labels = np.zeros((T, n_channels), dtype=np.uint8)
    events = []
    for i in range(n_anomalies):
        ch = rng.integers(0, n_channels)
        s = int(rng.uniform(T * 0.35, T * 0.98))
        dur = int(rng.uniform(50, 800))
        e = min(T, s + dur)
        kind = rng.choice(["spike", "levelshift", "noisy"])
        if kind == "spike":
            values[s:e, ch] += rng.uniform(2, 4) * np.sign(rng.normal())
        elif kind == "levelshift":
            values[s:e, ch] += rng.uniform(1.0, 2.0)
        else:
            values[s:e, ch] += rng.normal(0, 0.6, e - s)
        labels[s:e, ch] = 1
        events.append(dict(ID=f"synth_{i}", Channel=f"channel_{ch+41}",
                           StartTime=str(ts[s]), EndTime=str(ts[min(e, T - 1)]),
                           Category="Anomaly"))
    # a couple of rare events
    for i in range(2):
        ch = rng.integers(0, n_channels)
        s = int(rng.uniform(T * 0.5, T * 0.95))
        e = min(T, s + 100)
        values[s:e, ch] += 1.5
        labels[s:e, ch] = 2
        events.append(dict(ID=f"rare_{i}", Channel=f"channel_{ch+41}",
                           StartTime=str(ts[s]), EndTime=str(ts[e]), Category="Rare Event"))
    channels = [f"channel_{i+41}" for i in range(n_channels)]
    return dict(values=values, labels=labels, ts=ts.values.astype("datetime64[s]").astype(np.int64),
                channels=channels, events=pd.DataFrame(events))
