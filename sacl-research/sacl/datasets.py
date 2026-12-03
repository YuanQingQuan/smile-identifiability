"""Mission data assembly following the deployment protocol of Kuhn et al. 2026.

Initial model training uses the last `init_weeks` BEFORE deployment start
(default 16 weeks; experiments vary 2/4/8/16). Deployment stream = everything
after the mission's test split date, in strict time order. No shuffling ever.
"""
import numpy as np
import pandas as pd

from .preprocessing import load_processed

MISSION_SPLITS = {
    "ESA-Mission1": dict(deploy_start="2007-01-01", sample_seconds=30, stage_points=322560),
    "ESA-Mission2": dict(deploy_start="2001-10-01", sample_seconds=18, stage_points=537600),
}


def build_mission_data(processed_path: str, mission: str, init_weeks: int = 16):
    d = load_processed(processed_path)
    spec = MISSION_SPLITS[mission]
    ts = pd.to_datetime(d["ts"], unit="s")
    dep0 = int(np.searchsorted(ts.values, np.datetime64(spec["deploy_start"])))
    init_n = int(init_weeks * 7 * 86400 / spec["sample_seconds"])
    i0 = max(0, dep0 - init_n)
    return dict(
        init_values=d["values"][i0:dep0], init_ts=d["ts"][i0:dep0], init_truth=d["labels"][i0:dep0],
        stream_values=d["values"][dep0:], stream_ts=d["ts"][dep0:], stream_truth=d["labels"][dep0:],
        channels=d["meta"]["channels"],
    ), pd.Timestamp(spec["deploy_start"]), d["meta"]
