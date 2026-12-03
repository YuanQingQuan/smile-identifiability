# Safe Autonomous Continual Learning (SACL) for Spacecraft Health Monitoring

Reproduction package for the study: *safe autonomous lifelong learning for spacecraft
health monitoring without timely human supervision*, built on the ESA-ADB benchmark
and reproducing/extending Kuhn et al. (Acta Astronautica 249:971-985, 2026,
doi:10.1016/j.actaastro.2026.07.065).

## Layout

- `sacl/` — core library
  - `core.py` — config, Telemanom-style LSTM, lazy windowed dataset, training loop
  - `runner.py` — strict-time-order streaming deployment simulator (causal inference,
    causal adaptive thresholds, oracle visibility at stage boundaries)
  - `oracle.py` — supervision oracle holding ground truth; releases labels only after
    a configurable confirmation delay
  - `methods.py` — static / naive finetune / validation-gated ER (paper family) /
    oracle full-retrain upper bound / SACL (ours) + ablations
  - `evaluate.py` — ESA event-wise metrics (corrected precision, F0.5), operational
    metrics (detection delay, miss rate, false alarms/year), trimmed MAE
  - `preprocessing.py` — raw ESA-ADB zips → processed npz (time-ordered, checksummed)
  - `datasets.py` — mission split protocol (deploy start, stage length, init weeks)
  - `metrics/` — vendored ESA-ADB scoring code (upstream, assert-fixed for py3.10)
- `experiments/` — `run_matrix.py` (58-config experiment matrix, resumable),
  `dispatch.py` (parallel sharding), `aggregate.py`, `plots.py`, `smoke_test.py`
- `report/` — theory (math derivations) and final report
- `results/` — all run artifacts: `runs/<name>/stream_output.npz` + `eval.json`,
  `summary.jsonl`, figures, aggregate tables

## Data acquisition

ESA-ADB is hosted on Zenodo (record 12528696). Zenodo blocks cloud IPs; we relayed the
download through GitHub Actions (`.github/workflows` in the relay repo) and pulled the
selectively-extracted channels as artifacts. To reproduce manually:

1. Download `ESA-Mission1.zip` (md5 80750189d171f5f398fb3d96c49df12b) and
   `ESA-Mission2.zip` (md5 0b7505b7f0731ca037ee889ca2a520ce) from
   https://zenodo.org/records/12528696
2. Extract into `data/raw/ESA-Mission1` and `data/raw/ESA-Mission2` (only the channels
   listed in `sacl/datasets.py` plus `labels.csv`/`anomaly_types.csv` are needed)
3. `python sacl/preprocessing.py` → writes `data/ESA-Mission1_processed.npz` etc.

## Running

```
python experiments/smoke_test.py                 # synthetic end-to-end validation
python experiments/run_matrix.py --list          # show the 58-config matrix
python experiments/dispatch.py 6                 # write shard job files
python experiments/run_matrix.py --jobs-file results/shards/shard0.txt
python experiments/aggregate.py && python experiments/plots.py
```

Every run writes `stream_output.npz` (full error/threshold/alarm/truth streams) and
`eval.json`; `results/runs/summary.jsonl` makes the matrix resumable — re-running skips
completed jobs, so parallel workers and restarts are safe.

## Protocol guarantees

- strict time order everywhere; no shuffled splits (only the window order *within* a
  training epoch is shuffled, never the train/test timeline)
- at simulated time t the learner only sees data ≤ t and labels the oracle has released
- evaluation truth is held by an independent path (`stream_truth` from preprocessing),
  never exposed to training
- cross-mission validation freezes all hyperparameters tuned on Mission1
- all reported numbers are produced by these runs; the paper's published numbers are
  cited only as external reference points and never mixed in
