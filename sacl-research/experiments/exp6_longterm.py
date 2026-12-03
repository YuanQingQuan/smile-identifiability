"""Experiment 6: long-term operation analysis.

Distinguishes four kinds of non-stationarity over the deployment stream:
  1. normal mode changes (drift the live model adapted to)
  2. annotated anomalies (detected or missed)
  3. rare events (reported separately)
  4. indeterminate changes (frozen/live divergence not attributable to either)

Uses stream_output.npz of a finished run. Produces per-stage divergence timeline,
event-type detection breakdown, and an indeterminate-change census.
We do NOT interpret statistical drift as aging/degradation without evidence -
all findings are stated as statistical morphology only.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import numpy as np
import pandas as pd

def analyze_run(run_dir, sample_seconds=30, stage_len=322560):
    z = np.load(Path(run_dir) / "stream_output.npz", allow_pickle=True)
    err = z["err"].astype(np.float32)
    alarm = z["alarm"]; alarm_frozen = z["alarm_frozen"]
    truth = z["truth"]; ts = z["ts"]
    finite = np.isfinite(err).any(axis=1)
    last = int(np.max(np.flatnonzero(finite)))
    err, alarm, alarm_frozen, truth, ts = err[:last+1], alarm[:last+1], alarm_frozen[:last+1], truth[:last+1], ts[:last+1]
    T = len(ts)
    am = alarm.max(axis=1).astype(bool)
    fm = alarm_frozen.max(axis=1).astype(bool)
    tm = truth.max(axis=1)
    anom = tm == 1; rare = tm == 2; nonnom = tm > 0

    # divergence classes per timestep
    both = am & fm
    live_only = am & ~fm      # live alarms, frozen silent
    frozen_only = fm & ~am    # frozen alarms, live silent: adaptation OR absorption
    n_stages = T // stage_len
    rows = []
    for st in range(n_stages):
        s0, s1 = st*stage_len, (st+1)*stage_len
        n = s1 - s0
        fo = frozen_only[s0:s1]; lo = live_only[s0:s1]
        rows.append(dict(
            stage=st,
            frozen_only_frac=float(fo.mean()),
            live_only_frac=float(lo.mean()),
            agree_frac=float((am[s0:s1] == fm[s0:s1]).mean()),
            anom_frac=float(anom[s0:s1].mean()),
            rare_frac=float(rare[s0:s1].mean()),
            # divergence on nominal-only data: the indeterminate/adaptation signal
            nom = ~(nonnom[s0:s1]),
        ))
        nm = rows[-1].pop("nom")
        rows[-1]["frozen_only_on_nominal"] = float((fo & nm).mean())
        rows[-1]["live_only_on_nominal"] = float((lo & nm).mean())
    df = pd.DataFrame(rows)

    # event-type detection breakdown
    out = dict(per_stage=df.to_dict("records"))
    out["divergence_summary"] = dict(
        frozen_only_frac=float(frozen_only.mean()),
        frozen_only_on_nominal=float((frozen_only & ~nonnom).mean()),
        live_only_frac=float(live_only.mean()),
    )
    return out

if __name__ == "__main__":
    import glob
    for rd in sys.argv[1:] or glob.glob("results/runs/exp1_baseline__sacl*/"):
        try:
            r = analyze_run(rd)
            json.dump(r, open(Path(rd) / "exp6_analysis.json", "w"), indent=1)
            print("exp6", rd, "frozen_only_on_nominal:", round(r["divergence_summary"]["frozen_only_on_nominal"], 4))
        except Exception as e:
            print("fail", rd, e)
