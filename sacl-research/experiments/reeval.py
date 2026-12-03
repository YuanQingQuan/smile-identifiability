"""Recompute eval.json for all finished runs (post-hoc, deterministic)."""
import sys, json, glob
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))
import pandas as pd
from sacl.evaluate import evaluate_run
from sacl.datasets import MISSION_SPLITS

ROOT = Path(__file__).parent.parent
cache = {}
for d in sorted(glob.glob(str(ROOT / "results/runs/*/"))):
    rd = Path(d)
    if not (rd / "stream_output.npz").exists() or not (rd / "run_meta.json").exists():
        continue
    meta = json.load(open(rd / "run_meta.json"))
    mission = meta.get("mission", "ESA-Mission1")
    if mission not in cache:
        mdir = ROOT / "data" / "raw" / mission
        events = pd.read_csv(mdir / "labels.csv", parse_dates=["StartTime", "EndTime"])
        types = pd.read_csv(mdir / "anomaly_types.csv")
        events["Category"] = events["ID"].map(dict(zip(types["ID"], types["Category"])))
        for c in ["StartTime", "EndTime"]:
            events[c] = pd.to_datetime(events[c], utc=True).dt.tz_localize(None)
        zmeta = json.loads(__import__("numpy").load(ROOT / "data" / f"{mission}_processed.npz")["meta"])
        cache[mission] = (events, zmeta["channels"])
    events, channels = cache[mission]
    spec = MISSION_SPLITS[mission]
    try:
        res = evaluate_run(rd, events, channels, stage_len=spec["stage_points"],
                           sample_seconds=spec["sample_seconds"])
        with open(rd / "eval.json", "w") as f:
            json.dump(res, f, indent=1, default=str)
        print("reeval", rd.name, "F0.5", round(res.get("all_EW_F_0_5", float("nan")), 3))
    except Exception as e:
        print("FAIL", rd.name, e)
