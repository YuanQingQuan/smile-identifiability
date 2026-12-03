"""Resumable experiment matrix runner.

All runs of every experiment live under results/runs/<run_name> so the initial-model
cache (results/runs/_init_cache) is shared across methods that share seed/init_weeks.

Usage:
  python experiments/run_matrix.py --list              # show matrix
  python experiments/run_matrix.py --only exp1 --max-stages 4
  python experiments/run_matrix.py --all
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent.parent))
from sacl.core import Config
from sacl.oracle import Oracle
from sacl.methods import StaticMethod, NaiveFinetune, OracleER, OracleUpperBound, SACL
from sacl.runner import run_deployment
from sacl.evaluate import evaluate_run
from sacl.datasets import build_mission_data, MISSION_SPLITS

ROOT = Path(__file__).parent.parent
RUNS = ROOT / "results" / "runs"

STAGE_SECONDS_M1 = 16 * 7 * 86400  # one full deployment stage (16 weeks)
DELAY = dict(none=0.0, h24=86400.0, d7=7 * 86400.0, d30=30 * 86400.0,
             stage=float(STAGE_SECONDS_M1), never=np.inf)


def method_factory(kind, cfg, **kw):
    if kind == "static":
        return StaticMethod(cfg)
    if kind == "naive":
        return NaiveFinetune(cfg)
    if kind == "oracle_er":
        return OracleER(cfg, buffer_points=kw.get("buffer_points", 70000))
    if kind == "oracle_full":
        return OracleUpperBound(cfg)
    if kind == "sacl":
        return SACL(cfg, use_trigger=kw.get("use_trigger", False),
                    buffer_points=kw.get("buffer_points", 70000))
    if kind.startswith("sacl_abl"):
        # ablations: sacl_abl_{canary,trimmed,quarantine,trigger,refmon}
        what = kind.split("_abl_")[1]
        flags = dict(use_canary=True, use_trimmed=True, use_trigger=False,
                     use_quarantine=True, use_reference_monitor=True)
        key = {"canary": "use_canary", "trimmed": "use_trimmed", "quarantine": "use_quarantine",
               "trigger": "use_trigger", "refmon": "use_reference_monitor"}[what]
        flags[key] = False
        return SACL(cfg, **flags)
    raise ValueError(kind)


def build_matrix():
    """Every entry: dict(name, mission, method, delay, init_weeks, seeds, max_stages, group, kw)"""
    M = []

    def add(group, method, delay="none", init_weeks=16, seeds=(42, 43, 44), mission="ESA-Mission1",
            max_stages=None, kw=None, name=None):
        M.append(dict(group=group, method=method, delay=delay, init_weeks=init_weeks,
                      seeds=list(seeds), mission=mission, max_stages=max_stages, kw=kw or {},
                      name=name or f"{group}__{method}__{delay}__w{init_weeks}__{mission[-1]}"))
    # exp1: baselines under ideal labels
    for m in ["static", "naive", "oracle_er", "oracle_full", "sacl"]:
        add("exp1_baseline", m)
    # exp2: label delay
    for d in ["h24", "d7", "d30", "stage", "never"]:
        for m in ["oracle_er", "naive", "sacl"]:
            add("exp2_delay", m, delay=d)
    # exp3: no new labels at all (delay never, incl. static reference) - covered partly by exp2/never
    add("exp3_nolabel", "static", delay="never")
    # exp4: controlled contamination = fraction of anomaly labels permanently hidden
    for frac in [0.25, 0.5, 0.75, 1.0]:
        for m in ["oracle_er", "sacl", "naive"]:
            add("exp4_contam", m, delay="none", kw=dict(hide_frac=frac), name=f"exp4_contam__{m}__hide{frac}")
    # exp5: initial data scarcity
    for w in [2, 4, 8]:
        for m in ["oracle_er", "sacl", "static"]:
            add("exp5_scarce", m, init_weeks=w)
    # exp7: cross-mission (frozen hyperparams)
    for m in ["static", "oracle_er", "sacl"]:
        add("exp7_mission2", m, mission="ESA-Mission2")
    # exp8: storage budgets
    for bp in [14000, 70000, 210000]:
        for m in ["oracle_er", "sacl"]:
            add("exp8_storage", m, kw=dict(buffer_points=bp), name=f"exp8_storage__{m}__buf{bp}")
    # ablations
    for abl in ["canary", "trimmed", "quarantine", "refmon"]:
        add("exp_ablation", f"sacl_abl_{abl}", delay="never")
    add("exp_ablation", "sacl", delay="never", name="exp_ablation__sacl_full__never__w16__1")
    # problem C: drift-triggered vs fixed schedule
    add("exp_trigger", "sacl", delay="never", kw=dict(use_trigger=True), name="exp_trigger__sacl_trig__never__w16__1")
    add("exp_trigger", "sacl", delay="none", kw=dict(use_trigger=True), name="exp_trigger__sacl_trig__none__w16__1")
    return M


def run_one(entry, seed, datacache, max_stages_override=None, sample_seconds=30):
    name = f"{entry['name']}__s{seed}"
    out_dir = RUNS / name
    done_marker = out_dir / "run_meta.json"
    if done_marker.exists():
        print(f"skip {name} (done)")
        return dict(run=name, skipped=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    mission = entry["mission"]
    if mission not in datacache:
        path = ROOT / "data" / f"{mission}_processed.npz"
        datacache[mission] = build_mission_data(path, mission, init_weeks=16)
    data_full, dep_start, meta = datacache[mission]
    # rebuild for init_weeks if needed (data built with 16 weeks covers all smaller)
    spec = MISSION_SPLITS[mission]
    cfg = Config(mission=mission, channels=data_full["channels"],
                 stage_points=spec["stage_points"], sample_seconds=spec["sample_seconds"],
                 init_weeks=entry["init_weeks"], seed=seed)
    if entry["init_weeks"] != 16:
        data, dep_start, _ = build_mission_data(ROOT / "data" / f"{mission}_processed.npz",
                                                mission, init_weeks=entry["init_weeks"])
    else:
        data = data_full

    # events dataframe from raw mission dir
    mdir = ROOT / "data" / "raw" / mission
    events = pd.read_csv(mdir / "labels.csv", parse_dates=["StartTime", "EndTime"])
    types = pd.read_csv(mdir / "anomaly_types.csv")
    events["Category"] = events["ID"].map(dict(zip(types["ID"], types["Category"])))
    for c in ["StartTime", "EndTime"]:
        events[c] = pd.to_datetime(events[c], utc=True).dt.tz_localize(None)

    delay = DELAY[entry["delay"]]
    hide_frac = entry["kw"].get("hide_frac", 0.0)
    oracle = Oracle(events, delay_seconds=delay, initial_cutoff=dep_start)
    if hide_frac > 0:
        # controlled contamination: permanently hide a fraction of deployment-period anomaly events
        rng = np.random.default_rng(123)
        ev = oracle.events
        anom_mask = (ev["Category"] == "Anomaly") & (ev["EndTime"] > pd.Timestamp(dep_start))
        hide_ids = rng.choice(ev.loc[anom_mask, "ID"].unique(),
                              size=int(hide_frac * ev.loc[anom_mask, "ID"].nunique()), replace=False)
        oracle.events.loc[oracle.events["ID"].isin(hide_ids) & (oracle.events["Category"] == "Anomaly"),
                          "Category"] = "Hidden"
        # hidden events never become available and are excluded from oracle filtering,
        # but the truth matrix (evaluation) still uses the original labels in stream_truth.

    method = method_factory(entry["method"], cfg, **entry["kw"])
    max_stages = max_stages_override or entry["max_stages"]
    t0 = time.time()
    try:
        run_meta = run_deployment(cfg, data, method, oracle, out_dir, max_stages=max_stages, seed=seed)
        res = evaluate_run(out_dir, events, data["channels"], stage_len=cfg.stage_points)
        res.update(dict(group=entry["group"], name=name, seed=seed, delay=entry["delay"],
                        init_weeks=entry["init_weeks"], mission=mission,
                        walltime=time.time() - t0))
        with open(out_dir / "eval.json", "w") as f:
            json.dump(res, f, indent=1, default=str)
        return res
    except Exception as e:
        traceback.print_exc()
        with open(out_dir / "FAILED.txt", "w") as f:
            f.write(traceback.format_exc())
        return dict(run=name, error=str(e))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", type=str, default=None, help="group prefix filter")
    ap.add_argument("--max-stages", type=int, default=None)
    ap.add_argument("--seeds", type=str, default=None, help="override seeds e.g. 42,43")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--jobs-file", type=str, default=None,
                    help="file with lines 'config_name<TAB>seed'; runs exactly those")
    args = ap.parse_args()
    matrix = build_matrix()
    if args.jobs_file:
        want = []
        for line in open(args.jobs_file):
            line = line.strip()
            if not line:
                continue
            nm, sd = line.rsplit("	", 1)
            want.append((nm, int(sd)))
        byname = {e["name"]: e for e in matrix}
        results = []
        datacache = {}
        summary_path = RUNS / "summary.jsonl"
        done_runs = set()
        if summary_path.exists():
            for line in open(summary_path):
                try:
                    done_runs.add(json.loads(line).get("name"))
                except Exception:
                    pass
        for nm, seed in want:
            full = f"{nm}__s{seed}"
            if full in done_runs:
                print(f"skip {full} (in summary)")
                continue
            entry = byname[nm]
            print(f"=== running {full} ===", flush=True)
            res = run_one(entry, seed, datacache, max_stages_override=args.max_stages)
            res["name"] = full
            with open(summary_path, "a") as f:
                f.write(json.dumps(res, default=str) + "\n")
            results.append(res)
            print(f"done {full} in {res.get('walltime', 0)/60:.1f}min", flush=True)
        print(f"completed {len(results)} runs")
        return
    if args.only:
        matrix = [e for e in matrix if e["group"].startswith(args.only) or args.only in e["name"]]
    if args.list:
        for e in matrix:
            print(e["name"], e["seeds"])
        print(f"{len(matrix)} configs")
        return
    results = []
    datacache = {}
    summary_path = RUNS / "summary.jsonl"
    done_runs = set()
    if summary_path.exists():
        for line in open(summary_path):
            try:
                r = json.loads(line)
                done_runs.add(r.get("name"))
            except Exception:
                pass
    for entry in matrix:
        seeds = [int(s) for s in args.seeds.split(",")] if args.seeds else entry["seeds"]
        for seed in seeds:
            nm = f"{entry['name']}__s{seed}"
            if nm in done_runs:
                print(f"skip {nm} (in summary)")
                continue
            print(f"=== running {nm} ===", flush=True)
            res = run_one(entry, seed, datacache, max_stages_override=args.max_stages)
            res["name"] = nm
            with open(summary_path, "a") as f:
                f.write(json.dumps(res, default=str) + "\n")
            results.append(res)
            print(f"done {nm}: F0.5={res.get('all_EW_F_0_5')} in {res.get('walltime', 0)/60:.1f}min", flush=True)
    print(f"completed {len(results)} runs")


if __name__ == "__main__":
    main()
