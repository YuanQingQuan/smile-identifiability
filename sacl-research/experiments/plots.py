"""Paper-level figures from aggregated results + raw stream outputs."""
import os, sys, json, glob
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = "results/figures"
os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.size": 9, "figure.dpi": 150, "savefig.bbox": "tight"})


def load_agg(path="results/aggregate.json"):
    with open(path) as f:
        return json.load(f)


def series(recs, prefix, key):
    """mean±std over seeds for configs whose name starts with prefix."""
    xs = [v[key] for n, v in recs.items() if n.startswith(prefix) and key in v and v[key] is not None]
    return (np.mean(xs), np.std(xs), len(xs)) if xs else None


def fig_delay(recs):
    """Exp2: F0.5 vs label delay for each method."""
    delays = ["h24", "d7", "d30", "stage", "never"]
    xlabels = ["24h", "7d", "30d", "1 stage", "never"]
    methods = {"oracle_er": "oracle ER", "naive": "naive finetune", "sacl": "SACL (ours)"}
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for mkey, mlabel in methods.items():
        ys, es = [], []
        for d in delays:
            r = series(recs, f"exp2_delay_{d}_{mkey}", "EW_F_0_5")
            ys.append(r[0] if r else np.nan); es.append(r[1] if r else 0)
        ax.errorbar(range(len(delays)), ys, yerr=es, marker="o", label=mlabel, capsize=2)
    st = series(recs, "exp1_baseline_static", "EW_F_0_5")
    if st:
        ax.axhline(st[0], ls=":", c="gray", label="static")
    ax.set_xticks(range(len(delays))); ax.set_xticklabels(xlabels)
    ax.set_xlabel("label confirmation delay"); ax.set_ylabel("event-wise $F_{0.5}$")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig_delay.png"); plt.close(fig)


def fig_contamination(recs):
    fracs = ["025", "05", "075", "100"]
    xlabels = ["25%", "50%", "75%", "100%"]
    methods = {"oracle_er": "oracle ER", "naive": "naive finetune", "sacl": "SACL (ours)"}
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for mkey, mlabel in methods.items():
        ys, es = [], []
        for fr in fracs:
            r = series(recs, f"exp4_contam_{fr}_{mkey}", "EW_F_0_5")
            ys.append(r[0] if r else np.nan); es.append(r[1] if r else 0)
        ax.errorbar(range(len(fracs)), ys, yerr=es, marker="s", label=mlabel, capsize=2)
    ax.set_xticks(range(len(fracs))); ax.set_xticklabels(xlabels)
    ax.set_xlabel("contamination ratio (hidden anomaly labels)")
    ax.set_ylabel("event-wise $F_{0.5}$")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig_contamination.png"); plt.close(fig)


def fig_scarce(recs):
    weeks = ["w2", "w4", "w8", "w16"]
    xs = [2, 4, 8, 16]
    fig, ax = plt.subplots(figsize=(4.5, 3))
    for mkey, mlabel in {"static": "static", "sacl": "SACL (ours)"}.items():
        ys, es, xsv = [], [], []
        for wk, x in zip(weeks, xs):
            if wk == "w16":
                pref = "exp1_baseline_static" if mkey == "static" else "exp1_baseline_sacl"
            else:
                pref = f"exp5_scarce_{wk}_{mkey}"
            r = series(recs, pref, "EW_F_0_5")
            if r:
                ys.append(r[0]); es.append(r[1]); xsv.append(x)
        if xsv:
            ax.errorbar(xsv, ys, yerr=es, marker="o", label=mlabel, capsize=2)
    ax.set_xscale("log", base=2); ax.set_xticks(xs); ax.set_xticklabels(xs)
    ax.set_xlabel("initial training weeks"); ax.set_ylabel("event-wise $F_{0.5}$")
    ax.legend(fontsize=7); ax.grid(alpha=0.3)
    fig.savefig(f"{OUT}/fig_scarce.png"); plt.close(fig)


def fig_stream(run_dir, outname):
    """Error stream with threshold, alarms, truth events for one run."""
    npz = os.path.join(run_dir, "stream_output.npz")
    if not os.path.exists(npz):
        return
    d = np.load(npz, allow_pickle=True)
    err = d["err"].astype(np.float32); thr = d["thr"].astype(np.float32)
    alarm = d["alarm"]; truth = d["truth"]
    T = err.shape[0]
    step = max(1, T // 4000)
    err = err[::step]; thr = thr[::step]; alarm = alarm[::step]; truth = truth[::step]
    emax = err.max(axis=1) if err.ndim == 2 else err
    tmax = thr.max(axis=1) if thr.ndim == 2 else thr
    am = alarm.max(axis=1) if alarm.ndim == 2 else alarm
    tm = truth.max(axis=1) if truth.ndim == 2 else truth
    fig, axes = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True,
                             gridspec_kw={"height_ratios": [3, 1]})
    x = np.arange(len(emax))
    axes[0].plot(x, emax, lw=0.3, c="steelblue", label="smoothed err (max ch)")
    axes[0].plot(x, tmax, lw=0.6, c="orange", label="causal threshold")
    axes[0].set_yscale("log"); axes[0].legend(fontsize=7, loc="upper right")
    axes[0].set_ylabel("error")
    axes[1].fill_between(x, 0, (tm > 0).astype(float), color="red", alpha=0.35, label="true events", step="mid")
    axes[1].fill_between(x, 0, -am.astype(float), color="green", alpha=0.35, label="alarms", step="mid")
    axes[1].set_yticks([]); axes[1].legend(fontsize=7, loc="upper right", ncol=2)
    axes[1].set_xlabel("time step (subsampled)")
    fig.savefig(f"{OUT}/{outname}"); plt.close(fig)


def fig_crossmission(recs):
    fig, ax = plt.subplots(figsize=(4, 3))
    cats, vals, errs = [], [], []
    for pref, lab in [("exp1_baseline_static", "M1 static"), ("exp1_baseline_sacl", "M1 SACL"),
                      ("exp7_mission2_static", "M2 static"), ("exp7_mission2_sacl", "M2 SACL")]:
        r = series(recs, pref, "EW_F_0_5")
        if r:
            cats.append(lab); vals.append(r[0]); errs.append(r[1])
    ax.bar(cats, vals, yerr=errs, capsize=3, color=["gray", "seagreen", "gray", "seagreen"][:len(cats)])
    ax.set_ylabel("event-wise $F_{0.5}$"); ax.grid(alpha=0.3, axis="y")
    plt.setp(ax.get_xticklabels(), rotation=20, ha="right")
    fig.savefig(f"{OUT}/fig_crossmission.png"); plt.close(fig)


def main():
    recs = load_agg()
    fig_delay(recs); fig_contamination(recs); fig_scarce(recs); fig_crossmission(recs)
    # stream figures for a few canonical runs
    for pref in ["exp1_baseline_static", "exp1_baseline_sacl", "exp2_delay_d30_sacl"]:
        for d in sorted(glob.glob(f"results/runs/{pref}*")):
            fig_stream(d, f"fig_stream_{os.path.basename(d)}.png")
            break
    print("figures written to", OUT)


if __name__ == "__main__":
    main()
