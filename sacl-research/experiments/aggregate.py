"""Aggregate all run eval.json files into tables + paper figures."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def load_all(results_dir="results/runs"):
    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*", "eval.json"))):
        try:
            with open(p) as f:
                d = json.load(f)
        except Exception:
            continue
        name = d.get("run_name", os.path.basename(os.path.dirname(p)))
        rows.append((name, d))
    return rows


def flat(d):
    """Flatten an eval dict into scalar columns."""
    out = {}
    for k in ["EW_Precision", "EW_Recall", "EW_Precision_corrected", "EW_F_0_5",
              "anomaly_miss_rate", "fp_hours_per_year", "trimmed_mae",
              "mean_detection_delay_h", "contamination_ratio", "update_accept_ratio",
              "update_time_total_s", "train_time_total_s", "infer_time_total_s",
              "n_updates", "n_rejected"]:
        if k in d:
            out[k] = d[k]
    return out


def main():
    rows = load_all()
    print(f"loaded {len(rows)} evals")
    recs = {}
    for name, d in rows:
        recs[name] = flat(d)
    with open("results/aggregate.json", "w") as f:
        json.dump(recs, f, indent=1)

    # group by experiment prefix and print compact tables
    groups = {}
    for name in recs:
        exp = name.split("_s")[0] if "_s" in name else name
        # strip seed suffix _s0/_s1...
        base = name
        for i in range(10):
            if base.endswith(f"_s{i}"):
                base = base[: -len(f"_s{i}")]
        groups.setdefault(base, []).append((name, recs[name]))

    lines = []
    lines.append("| config | n | EW_F0.5 | corr-P | recall | miss rate | fp h/yr | tMAE | contam | accept |")
    lines.append("|---|---|---|---|---|---|---|---|---|---|")
    for base in sorted(groups):
        vals = groups[base]
        def m(k):
            xs = [v[k] for _, v in vals if k in v and v[k] is not None]
            return f"{np.mean(xs):.3f}±{np.std(xs):.3f}" if len(xs) > 1 else (f"{xs[0]:.3f}" if xs else "-")
        lines.append(f"| {base} | {len(vals)} | {m('EW_F_0_5')} | {m('EW_Precision_corrected')} | {m('EW_Recall')} | {m('anomaly_miss_rate')} | {m('fp_hours_per_year')} | {m('trimmed_mae')} | {m('contamination_ratio')} | {m('update_accept_ratio')} |")
    table = "\n".join(lines)
    print(table)
    with open("results/summary_table.md", "w") as f:
        f.write(table + "\n")


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    main()
