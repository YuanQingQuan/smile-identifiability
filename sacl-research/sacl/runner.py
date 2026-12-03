"""Deployment simulator: strict time-ordered streaming with a supervision oracle.

The runner owns the stream, the model lifecycle and all logging. Methods only see
information available at the current time. Ground truth is used exclusively for
post-hoc evaluation, never exposed to methods.
"""
import copy
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from .core import Config, Telemanom, WindowDataset, train_model, predict_stream, compute_errors, set_seed
from .methods import Method, segments_from_mask


class DeploymentState:
    pass


def causal_rolling_thresholds(es: np.ndarray, cfg: Config, stride: int = 70) -> np.ndarray:
    """Causal trailing-window adaptive thresholds for smoothed errors es (T,C).

    threshold(t) = thr_mean*mean + thr_std*std over the lowest roll_q fraction of the
    trailing roll_window errors. Computed at blocks of `stride`, vectorized per block.
    """
    T, C = es.shape
    th = np.full((T, C), np.nan, dtype=np.float32)
    starts = list(range(0, T, stride))
    for s in starts:
        w0 = max(0, s - cfg.roll_window + 1)
        w = es[w0:s + stride]
        if len(w) < 100:
            th[s:s + stride] = np.nan
            continue
        k = max(2, int(len(w) * cfg.roll_q))
        part = np.partition(w, k, axis=0)[:k]  # lowest roll_q fraction per channel
        m = part.mean(axis=0)
        sd = part.std(axis=0)
        th[s:s + stride] = cfg.thr_mean * m + cfg.thr_std * sd
    return th


def causal_pad_alarms(alarm: np.ndarray, hold: int) -> np.ndarray:
    """Causal alarm persistence: once exceeded, keep alarming for `hold` steps. Vectorized."""
    T, C = alarm.shape
    out = np.zeros_like(alarm)
    pos = np.arange(T)
    for c in range(C):
        col = alarm[:, c]
        idx = np.where(col)[0]
        if len(idx) == 0:
            continue
        j = np.searchsorted(idx, pos, side="right") - 1
        valid = j >= 0
        last = np.where(valid, idx[np.clip(j, 0, None)], -10**9)
        out[:, c] = valid & (pos - last < hold)
    return out


def run_deployment(cfg: Config, data: dict, method: Method, oracle,
                   out_dir: Path, max_stages: int = None, seed: int = 42) -> dict:
    """data: dict with keys init_values, init_ts, stream_values, stream_ts, channels,
    init_truth (T0,C uint8), stream_truth (T,C uint8). Values are RAW (unscaled)."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    set_seed(seed)
    t_start = time.time()
    log = logging.getLogger()
    for h in list(log.handlers):
        log.removeHandler(h)
    logging.basicConfig(filename=str(out_dir / "run.log"), filemode="w",
                        format="%(asctime)s %(levelname)s %(message)s", level=logging.INFO)
    logging.info(f"config: {json.dumps(cfg.to_dict())}")

    stream_raw = data["stream_values"].astype(np.float32)
    init_raw = data["init_values"].astype(np.float32)
    channels = data["channels"]
    C = len(channels)
    min_len = cfg.window_size + cfg.pred_window

    # ---- scaling from initial oracle-clean training data only ----
    init_clean = (data["init_truth"] == 0).all(axis=1)
    segs = segments_from_mask(init_raw, init_clean, min_len)
    if not segs:
        raise ValueError("no clean initial segments")
    allinit = np.concatenate(segs)
    mean = allinit.mean(axis=0)
    std = allinit.std(axis=0)
    std[std == 0] = 1.0
    init_scaled = ((init_raw - mean) / std).astype(np.float32)
    stream_scaled = ((stream_raw - mean) / std).astype(np.float32)

    # ---- initial training (initial period fully labeled pre-deployment) ----
    segs_scaled = segments_from_mask(init_scaled, init_clean, min_len)
    cut = int(sum(len(s) for s in segs_scaled) * (1 - cfg.val_ratio))
    tr, vl_segs, acc = [], [], 0
    for s in segs_scaled:
        if acc + len(s) <= cut:
            tr.append(s)
        elif acc >= cut:
            vl_segs.append(s)
        else:
            m = cut - acc
            tr.append(s[:m]); vl_segs.append(s[m:])
        acc += len(s)
    model = Telemanom(C, cfg).to(cfg.device)
    import hashlib, os
    cache_key = hashlib.sha256(
        f"{seed}|{cfg.init_weeks}|{','.join(channels)}|{len(init_raw)}|{cfg.window_size}|{cfg.lstm_layers}".encode()
    ).hexdigest()[:16]
    cache_dir = out_dir.parent / "_init_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"init_{cache_key}.pth"
    meta_cache = cache_dir / f"init_{cache_key}.json"
    if cache_file.exists():
        model.load_state_dict(torch.load(cache_file, map_location=cfg.device))
        init_secs = 0.0
        if meta_cache.exists():
            best_vl = json.load(open(meta_cache)).get("best_val", float("nan"))
        else:
            best_vl = float("nan")
        logging.info(f"initial model loaded from cache {cache_file}")
    else:
        init_t0 = time.time()
        best_vl, init_secs, init_steps = train_model(
            model, WindowDataset(tr, cfg), WindowDataset(vl_segs, cfg), cfg,
            cfg.num_epochs, cfg.early_stopping_patience, cfg.max_steps_per_epoch, log_prefix="initial")
        import tempfile, os as _os
        _fd, _tmp = tempfile.mkstemp(dir=str(cache_dir), suffix=".tmp")
        _os.close(_fd)
        torch.save(model.state_dict(), _tmp)
        _os.replace(_tmp, cache_file)
        json.dump(dict(best_val=best_vl, train_time=init_secs, steps=init_steps, seed=seed,
                       init_weeks=cfg.init_weeks), open(meta_cache, "w"))
        logging.info(f"initial training done in {init_secs:.1f}s val={best_vl:.5f} (cached)")
    initial_weights = copy.deepcopy(model.state_dict())

    # ---- canary construction: initial-period confirmed anomalies ----
    canary_ds = None
    init_anom = ((data["init_truth"] == 1) | (data["init_truth"] == 2)).any(axis=1)
    if init_anom.sum() >= min_len:
        anom_segs = []
        idx = np.flatnonzero(init_anom)
        # windows centered on anomalous points, clipped small
        for a in idx[::max(1, len(idx) // 50)][:50]:
            s = max(0, a - cfg.window_size // 2)
            e = min(len(init_scaled), s + min_len)
            if e - s == min_len:
                anom_segs.append(init_scaled[s:e])
        if anom_segs:
            canary_ds = WindowDataset(anom_segs, cfg)
    if (canary_ds is None or len(canary_ds) == 0) and len(vl_segs):
        # fallback pseudo-canaries: highest-error validation windows of the initial model
        vds = WindowDataset(vl_segs, cfg)
        if len(vds) > 100:
            errs = []
            model.eval()
            ld = torch.utils.data.DataLoader(vds, batch_size=512)
            with torch.no_grad():
                for xb, yb in ld:
                    xb, yb = xb.to(cfg.device), yb.to(cfg.device)
                    errs.append(torch.mean((model(xb) - yb) ** 2, dim=(1, 2)).cpu().numpy())
            errs = np.concatenate(errs)
            k = max(20, int(0.01 * len(errs)))
            top = np.argsort(errs)[-k:]
            segs_c = []
            for i in top:
                si, st = vds.indices[i]
                segs_c.append(vds.segments[si][st:st + vds.sample_len].copy())
            canary_ds = WindowDataset(segs_c, cfg)
            logging.info(f"canary: using {len(segs_c)} pseudo-canaries (no initial anomalies)")
    if canary_ds is not None:
        logging.info(f"canary set size: {len(canary_ds)}")

    frozen = Telemanom(C, cfg).to(cfg.device)
    frozen.load_state_dict(copy.deepcopy(model.state_dict()))
    frozen.eval()

    # ---- streaming deployment ----
    T = len(stream_scaled)
    stage_len = cfg.stage_points
    n_stages = T // stage_len
    if max_stages:
        n_stages = min(n_stages, max_stages)
    logging.info(f"deployment: {n_stages} stages of {stage_len} points ({T} total)")

    err_full = np.full((T, C), np.nan, dtype=np.float32)   # smoothed errors per stream time
    alarm_live = np.zeros((T, C), dtype=bool)
    alarm_frozen = np.zeros((T, C), dtype=bool)
    thr_full = np.full((T, C), np.nan, dtype=np.float32)
    model_version = np.zeros(T, dtype=np.int32)
    update_records = []
    version = 0
    infer_time = 0.0

    # oracle truth/availability: truth fixed once (evaluation only); availability per stage
    stream_truth = data["stream_truth"]
    stream_ts = data["stream_ts"]

    for stage in range(n_stages):
        s0 = stage * stage_len
        s1 = s0 + stage_len
        # causal inference: include lookback context, then crop
        lb = min_len + 1
        c0 = max(0, s0 - lb)
        ti = time.time()
        ctx = stream_scaled[c0:s1]
        pred = predict_stream(model, ctx, cfg)  # pred row i ~ time c0+i+window
        pf = predict_stream(frozen, ctx, cfg)
        infer_time += time.time() - ti
        # align: predictions valid for ctx index i -> time index c0 + i + window_size
        base = c0 + cfg.window_size
        n_pred = len(pred)
        times_idx = np.arange(base, base + n_pred)
        valid = (times_idx >= s0) & (times_idx < s1 - cfg.pred_window + 1) & (times_idx < T)
        sel = times_idx[valid]
        if len(sel) == 0:
            continue
        act = stream_scaled[sel]
        es = compute_errors(pred[valid], act, cfg)
        esf = compute_errors(pf[valid], act, cfg)
        err_full[sel] = es
        # causal thresholding on the concatenated error history so far
        hist_end = sel[-1] + 1
        hstart = max(0, sel[0] - cfg.roll_window - 1)
        hist = err_full[hstart:hist_end]
        fill = np.nanmean(hist[:min(len(hist), 5000)], axis=0)
        th_sl = causal_rolling_thresholds(np.nan_to_num(hist, nan=fill), cfg)
        th_stage = th_sl[sel - hstart]
        thr_full[sel] = th_stage
        ex = es > th_stage
        alarm_live[sel] = ex
        exf = esf > th_stage
        alarm_frozen[sel] = exf

        # oracle visibility at end of stage
        now = pd.to_datetime(int(stream_ts[s1 - 1]), unit='s')
        truth_upto = stream_truth[:s1]
        _, avail = oracle.label_matrix(stream_ts[:s1], channels, now=now)
        nonnom = (truth_upto > 0) & (avail == 1)

        state = DeploymentState()
        state.stage_idx = stage
        state.at_stage_boundary = True
        state.enough_new_data = True
        state.stream_values = stream_scaled[:s1]
        state.stream_err_max = np.nanmax(np.nan_to_num(err_full[:s1], nan=-1), axis=1).astype(np.float32)
        state.stream_err_max[state.stream_err_max < 0] = np.nan
        state.oracle_confirmed_nonnominal = nonnom.any(axis=1)
        state.stage_values = stream_scaled[s0:s1]
        state.stage_oracle_confirmed_anomaly = nonnom.any(axis=1)[s0:s1]
        state.oracle_confirmed_nonnominal_stage = state.stage_oracle_confirmed_anomaly
        state.init_train_segments = tr
        state.stream_truth = stream_truth[:s1]  # post-hoc analysis only; methods must not use
        state.canary_ds = canary_ds
        state.initial_weights = initial_weights

        # drift-trigger observation (chunked means over admitted-low-error regions)
        finite = es[np.isfinite(es)]
        if len(finite):
            method.observe_batch_error(float(np.quantile(finite, 0.5))) if hasattr(method, "observe_batch_error") else None

        if method.should_update(state):
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            rec = method.update(model, state)
            rec["stage"] = stage
            rec["time_end"] = str(now)
            rec["gpu_peak_mb"] = torch.cuda.max_memory_allocated() / 1e6 if torch.cuda.is_available() else 0
            # post-hoc contamination measurement (evaluation side only, never visible to method)
            km = getattr(method, "_last_keep_mask", None)
            koff = getattr(method, "_last_keep_offset", 0) or 0
            if km is not None:
                truth_seg = stream_truth[koff:koff + len(km)]
                st_anom = ((truth_seg == 1) | (truth_seg == 2)).any(axis=1)[:len(km)]
                kept_anom = int((km & st_anom).sum())
                rec["contaminated_points"] = kept_anom
                rec["contamination_frac"] = kept_anom / max(1, int(km.sum()))
                method._last_keep_mask = None
            update_records.append(rec)
            if rec.get("accepted"):
                version += 1
            logging.info(f"stage {stage}: update record {rec}")
        model_version[s0:s1] = version

    # causal alarm padding (persistence) applied at the end using only past info
    alarm_padded = causal_pad_alarms(alarm_live, cfg.det_buffer)
    alarm_frozen_padded = causal_pad_alarms(alarm_frozen, cfg.det_buffer)

    np.savez_compressed(out_dir / "stream_output.npz",
                        err=err_full.astype(np.float16), thr=thr_full.astype(np.float16),
                        alarm=alarm_padded, alarm_raw=alarm_live,
                        alarm_frozen=alarm_frozen_padded,
                        model_version=model_version,
                        truth=stream_truth,
                        ts=stream_ts.astype("datetime64[s]").astype(np.int64))
    meta = dict(n_stages=n_stages, total_time=time.time() - t_start, init_train_time=init_secs,
                infer_time=infer_time, updates=update_records, method=method.name,
                seed=seed, config=cfg.to_dict())
    with open(out_dir / "run_meta.json", "w") as f:
        json.dump(meta, f, indent=1, default=str)
    logging.info(f"deployment finished in {time.time()-t_start:.1f}s")
    return meta
