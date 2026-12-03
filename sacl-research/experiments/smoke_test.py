"""End-to-end smoke test on synthetic data: static, naive finetune, oracle ER, SACL."""
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from sacl.core import Config
from sacl.synth import make_synth_mission
from sacl.oracle import Oracle
from sacl.methods import StaticMethod, NaiveFinetune, OracleER, SACL
from sacl.runner import run_deployment
from sacl.evaluate import evaluate_run

OUT = Path(__file__).parent.parent / "results" / "smoke"
OUT.mkdir(parents=True, exist_ok=True)


def build_data(synth, deploy_frac=0.35, init_weeks=4, sample_seconds=30):
    T = len(synth["values"])
    dep0 = int(T * deploy_frac)
    init_n = int(init_weeks * 7 * 86400 / sample_seconds)
    i0 = max(0, dep0 - init_n)
    return dict(
        init_values=synth["values"][i0:dep0], init_ts=synth["ts"][i0:dep0],
        init_truth=synth["labels"][i0:dep0],
        stream_values=synth["values"][dep0:], stream_ts=synth["ts"][dep0:],
        stream_truth=synth["labels"][dep0:],
        channels=synth["channels"],
    ), pd.Timestamp(synth["ts"][dep0], unit="s")


def main():
    t0 = time.time()
    synth = make_synth_mission(days=120, seed=0)
    # small stages for a quick test: 2 weeks per stage instead of 16
    cfg = Config(stage_points=int(14 * 86400 / 30), init_weeks=4, num_epochs=15,
                 cl_epochs=6, cl_patience=2, early_stopping_patience=4,
                 max_steps_per_epoch=60, cl_max_steps=60)
    data, cutoff = build_data(synth)
    events = synth["events"].copy()
    events["StartTime"] = pd.to_datetime(events["StartTime"])
    events["EndTime"] = pd.to_datetime(events["EndTime"])

    results = []
    for name, mk in [
        ("static", lambda c: StaticMethod(c)),
        ("naive_finetune", lambda c: NaiveFinetune(c)),
        ("oracle_er", lambda c: OracleER(c)),
        ("sacl", lambda c: SACL(c, use_trigger=False)),
    ]:
        oracle = Oracle(events, delay_seconds=0.0, initial_cutoff=cutoff)
        run_dir = OUT / name
        meta = run_deployment(cfg, data, mk(cfg), oracle, run_dir, max_stages=3, seed=42)
        res = evaluate_run(run_dir, events, synth["channels"], stage_len=cfg.stage_points)
        results.append(res)
        print(f"[{name}] F0.5(all)={res.get('all_EW_F_0_5'):.3f} recall={res.get('all_EW_recall'):.3f} "
              f"prec={res.get('all_EW_precision'):.3f} tMAE={res['trimmed_mae']:.4f} "
              f"miss={res['anomaly_miss_rate']:.2f} upd={res['n_updates']}")
    print(f"smoke test ok in {time.time()-t0:.0f}s")
    import json
    json.dump([{k: v for k, v in r.items() if k != "per_stage"} for r in results],
              open(OUT / "summary.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()
