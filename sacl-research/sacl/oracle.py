"""Supervision oracle: the independent entity holding ground-truth anomaly labels.

The training system may only use labels that the oracle has *released* by time t,
according to a configurable confirmation-delay policy. Final evaluation always uses
the full truth, which the training system never sees.

Label encoding per timestamp/channel (ESA-ADB AnnotationLabel):
  0 nominal, 1 anomaly, 2 rare event, 3 communication gap, 4 invalid
Availability encoding: True once the event's confirmation has arrived.
"""
import numpy as np
import pandas as pd


class Oracle:
    def __init__(self, events: pd.DataFrame, delay_seconds: float = 0.0,
                 initial_cutoff: pd.Timestamp = None):
        """events: DataFrame with columns [ID, Channel, StartTime, EndTime, Category]
        delay_seconds: confirmation delay after event EndTime (np.inf = never).
        initial_cutoff: events ending before this timestamp are pre-deployment knowledge
        and always available."""
        self.events = events.copy()
        self.delay = delay_seconds
        self.initial_cutoff = initial_cutoff

    @classmethod
    def from_csv(cls, labels_csv: str, types_csv: str, channels, delay_seconds=0.0,
                 initial_cutoff=None):
        labels = pd.read_csv(labels_csv, parse_dates=["StartTime", "EndTime"])
        types = pd.read_csv(types_csv)
        cat_map = dict(zip(types["ID"], types["Category"]))
        labels["Category"] = labels["ID"].map(cat_map)
        labels = labels[labels["Channel"].isin(channels)]
        for c in ["StartTime", "EndTime"]:
            labels[c] = labels[c].apply(lambda t: t.tz_localize(None) if getattr(t, "tzinfo", None) else t)
        return cls(labels, delay_seconds, initial_cutoff)

    def availability_mask(self, now: pd.Timestamp) -> pd.Series:
        """Which events have confirmed labels visible at time `now`?"""
        ev = self.events
        end = ev["EndTime"]
        if np.isinf(self.delay):
            released = pd.Series(False, index=ev.index)
        else:
            released = end + pd.Timedelta(seconds=self.delay) <= now
        if self.initial_cutoff is not None:
            released = released | (end <= self.initial_cutoff)
        return released

    def label_matrix(self, timestamps: np.ndarray, channels, now: pd.Timestamp = None):
        """Return (truth, avail) int8 arrays of shape (T, len(channels)).

        truth: ESA label codes for every timestamp (the independent evaluation truth).
        avail: 1 where the label is confirmed-visible at `now`, else 0.
        """
        T = len(timestamps)
        truth = np.zeros((T, len(channels)), dtype=np.uint8)
        avail = np.zeros_like(truth)
        ts = pd.DatetimeIndex(timestamps)
        if np.issubdtype(np.asarray(timestamps).dtype, np.integer):
            ts = pd.to_datetime(pd.Series(timestamps), unit="s")
        vis = self.availability_mask(now) if now is not None else pd.Series(True, index=self.events.index)
        code = {"Anomaly": 1, "Rare Event": 2}
        for (eid, ch), grp in self.events.groupby(["ID", "Channel"]):
            if ch not in channels:
                continue
            ci = channels.index(ch)
            cat = grp["Category"].iloc[0]
            lbl = code.get(cat, 3)  # unknown category treated as gap/invalid, excluded from training
            released = bool(vis.loc[grp.index].all())
            for _, row in grp.iterrows():
                m = (ts >= row["StartTime"]) & (ts <= row["EndTime"])
                truth[m, ci] = lbl
                if released:
                    avail[m, ci] = 1
        return truth, avail
