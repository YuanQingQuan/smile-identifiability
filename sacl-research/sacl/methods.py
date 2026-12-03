"""Continual learning update methods (baselines and the proposed SACL method).

All methods share one interface used by the deployment runner:

    should_update(state) -> bool        called at each stage boundary (and, for
                                        triggered methods, at each batch)
    update(model, state) -> dict        perform the update; returns a log record

`state` (a DeploymentState) gives access to everything visible at the current
time: the raw scaled stream, timestamps, oracle visibility, error history,
canaries and the frozen reference model. Ground truth labels are ONLY accessible
through oracle availability masks - methods can never see unreleased labels.
"""
import copy
import logging
import time
import numpy as np
import torch

from .core import Config, WindowDataset, train_model


def segments_from_mask(values: np.ndarray, keep: np.ndarray, min_len: int):
    """Split `values` into contiguous segments wherever keep is False; drop short pieces."""
    segs, start = [], None
    for i, k in enumerate(keep):
        if k and start is None:
            start = i
        elif not k and start is not None:
            if i - start >= min_len:
                segs.append(values[start:i])
            start = None
    if start is not None and len(keep) - start >= min_len:
        segs.append(values[start:])
    return segs


class Method:
    name = "base"
    uses_oracle_labels = False  # documentation flag: does the method exploit confirmed labels?

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.logs = []

    def should_update(self, state) -> bool:
        return False

    def update(self, model, state) -> dict:
        return {}

    # ---- helpers ----
    def _train_val_split(self, segments, cfg):
        """Chronological 80/20 split of concatenated window count per segment."""
        if not segments:
            return [], []
        total = sum(len(s) for s in segments)
        cut = int(total * (1 - cfg.val_ratio))
        train, val, acc = [], [], 0
        for s in segments:
            if acc + len(s) <= cut:
                train.append(s)
            elif acc >= cut:
                val.append(s)
            else:
                m = cut - acc
                if m > 0:
                    train.append(s[:m])
                if len(s) - m > 0:
                    val.append(s[m:])
            acc += len(s)
        return train, val


class StaticMethod(Method):
    name = "static"


class ScheduledUpdate(Method):
    """Base for methods that update at the end of every deployment stage."""

    def should_update(self, state) -> bool:
        return state.at_stage_boundary


class NaiveFinetune(ScheduledUpdate):
    """Regular fine-tuning on the new stage data with no quality control:
    every unconfirmed or nominal point is treated as normal (contamination passes through)."""
    name = "naive_finetune"

    def update(self, model, state) -> dict:
        cfg = self.cfg
        seg = state.stage_values  # raw scaled values of the finished stage
        min_len = cfg.window_size + cfg.pred_window
        # engineering default: everything is treated as normal, no quality control at all
        keep = np.ones(len(seg), dtype=bool)
        self._last_keep_mask = keep
        self._last_keep_offset = state.stage_idx * cfg.stage_points
        segs = segments_from_mask(seg, keep, min_len)
        train, val = self._train_val_split(segs, cfg)
        t0 = time.time()
        vl, secs, steps = train_model(model, WindowDataset(train, cfg),
                                      WindowDataset(val, cfg), cfg,
                                      cfg.cl_epochs, cfg.cl_patience, cfg.cl_max_steps,
                                      log_prefix=self.name)
        rec = dict(method=self.name, stage=state.stage_idx, val_loss=vl, train_time=secs,
                   steps=steps, accepted=True, train_segments=len(train),
                   train_points=int(sum(len(s) for s in train)))
        self.logs.append(rec)
        return rec


class OracleER(ScheduledUpdate):
    """Validation-gated experience replay following Kuhn et al. 2026 (their best family).

    Training data = initial clean data + all past stages, with points excluded ONLY where
    the oracle has already confirmed an anomaly/rare event. Unconfirmed points pass through
    as if normal - so label delay directly controls contamination. This reproduces the
    information conditions of the original paper when delay=0."""
    name = "oracle_er"
    uses_oracle_labels = True

    def __init__(self, cfg: Config, buffer_points: int = 70000):
        super().__init__(cfg)
        self.buffer_points = buffer_points
        self.buffer = []  # list of np arrays (segments), FIFO trimmed to buffer_points windows

    def update(self, model, state) -> dict:
        cfg = self.cfg
        min_len = cfg.window_size + cfg.pred_window
        # exclude only oracle-confirmed non-nominal points in the NEW stage;
        # unconfirmed points pass through as if normal (label delay -> contamination)
        keep = ~state.oracle_confirmed_nonnominal_stage
        segs = segments_from_mask(state.stage_values, keep, min_len)
        train, val = self._train_val_split(segs, cfg)
        if not self.buffer and getattr(state, "init_train_segments", None):
            self.buffer.extend([s.copy() for s in state.init_train_segments])
        self._last_train_segs = train
        self._last_keep_mask = keep
        self._last_keep_offset = state.stage_idx * cfg.stage_points
        train_ds = WindowDataset(train, cfg)
        val_ds = WindowDataset(val, cfg)
        replay_ds = WindowDataset(self.buffer, cfg) if self.buffer else None
        vl, secs, steps = train_model(model, train_ds, val_ds, cfg,
                                      cfg.cl_epochs, cfg.cl_patience, cfg.cl_max_steps,
                                      log_prefix=self.name,
                                      replay_ds=replay_ds, replay_ratio=4.0 if replay_ds else 0.0)
        # update replay buffer with newest stage segments (FIFO trimmed)
        self.buffer.extend(train)
        tot = sum(len(s) for s in self.buffer)
        while tot > self.buffer_points and len(self.buffer) > 1:
            tot -= len(self.buffer.pop(0))
        rec = dict(method=self.name, stage=state.stage_idx, val_loss=vl, train_time=secs,
                   steps=steps, accepted=True, train_points=int(sum(len(s) for s in train)),
                   buffer_points=int(tot))
        self.logs.append(rec)
        return rec


class OracleUpperBound(ScheduledUpdate):
    """Full retraining from scratch on all accumulated oracle-cleaned data (ideal supervision)."""
    name = "oracle_full_retrain"
    uses_oracle_labels = True

    def update(self, model, state) -> dict:
        cfg = self.cfg
        min_len = cfg.window_size + cfg.pred_window
        keep = ~state.oracle_confirmed_nonnominal
        segs = segments_from_mask(state.stream_values, keep, min_len)
        train, val = self._train_val_split(segs, cfg)
        fresh = type(model)(model.n_channels, cfg).to(cfg.device)
        fresh.load_state_dict(copy.deepcopy(state.initial_weights))
        vl, secs, steps = train_model(fresh, WindowDataset(train, cfg), WindowDataset(val, cfg),
                                      cfg, cfg.num_epochs // 4, cfg.early_stopping_patience,
                                      cfg.max_steps_per_epoch, log_prefix=self.name)
        model.load_state_dict(fresh.state_dict())
        rec = dict(method=self.name, stage=state.stage_idx, val_loss=vl, train_time=secs,
                   steps=steps, accepted=True)
        self.logs.append(rec)
        return rec


class SACL(Method):
    """Proposed method: Safe Autonomous Continual Learning.

    Components (each ablatable):
      A. Quarantine admission: self-diagnosed high-error windows never enter training;
         a middle band is abstained from (neither trained nor validated).
      B. Robust training: per-batch trimmed loss drops the highest-loss fraction rho.
      C. Canary gate: update rejected if the candidate model's error on archived anomaly
         exemplars drops (sign of anomaly absorption), or if confirmed-normal validation
         degrades.
      D. Drift-triggered scheduling: update only when error statistics on admitted clean
         data shift significantly (Page-Hinkley) - otherwise skip and save compute.
      E. Frozen reference monitor: divergence between the live detector and a frozen copy
         of the initial detector raises an absorption alert and freezes learning.
    """
    name = "sacl"

    def __init__(self, cfg: Config, use_canary=True, use_trimmed=True, use_trigger=True,
                 use_quarantine=True, use_reference_monitor=True, trim_frac=0.1,
                 canary_tol=0.15, val_tol=0.05, buffer_points=70000):
        super().__init__(cfg)
        self.use_canary = use_canary
        self.use_trimmed = use_trimmed
        self.use_trigger = use_trigger
        self.use_quarantine = use_quarantine
        self.use_reference_monitor = use_reference_monitor
        self.trim_frac = trim_frac
        self.canary_tol = canary_tol
        self.val_tol = val_tol
        self.buffer_points = buffer_points
        self.buffer = []
        self.ph_mean = None      # Page-Hinkley running baseline of clean error mean
        self.ph_cum = 0.0
        self.triggered = False
        self.alert_frozen = False
        self.absorption_alerts = 0

    # --- drift trigger, evaluated per batch ---
    def observe_batch_error(self, clean_err_mean: float):
        if not self.use_trigger or clean_err_mean is None or np.isnan(clean_err_mean):
            return
        if self.ph_mean is None:
            self.ph_mean = clean_err_mean
            return
        delta = 0.02 * self.ph_mean  # slack: ignore fluctuations within 2% of baseline
        self.ph_mean = 0.995 * self.ph_mean + 0.005 * clean_err_mean
        self.ph_cum = max(0.0, self.ph_cum + (clean_err_mean - self.ph_mean) - delta)
        if self.ph_cum > 0.5 * self.ph_mean:
            self.triggered = True

    def should_update(self, state) -> bool:
        if self.alert_frozen:
            return False
        if not self.use_trigger:
            return state.at_stage_boundary
        if self.triggered and state.enough_new_data:
            self.triggered = False
            self.ph_cum = 0.0
            return True
        return False

    def update(self, model, state) -> dict:
        cfg = self.cfg
        min_len = cfg.window_size + cfg.pred_window
        # --- admission control (A) ---
        err = state.stream_err_max  # per-point max-channel smoothed error so far (nan-padded)
        if self.use_quarantine and np.isfinite(err).sum() > 1000:
            finite = err[np.isfinite(err)]
            q_hi = np.quantile(finite, 0.995)
            q_lo = np.quantile(finite, 0.95)
            admit = (err <= q_lo) | ~np.isfinite(err)
            # never train on oracle-confirmed anomalies if labels exist (delay experiments)
            admit &= ~state.oracle_confirmed_nonnominal
        else:
            q_hi = q_lo = np.nan
            admit = ~state.oracle_confirmed_nonnominal
        self._last_keep_mask = admit.copy()
        self._last_keep_offset = 0
        segs = segments_from_mask(state.stream_values, admit, min_len)
        train, val = self._train_val_split(segs, cfg)
        train_ds = WindowDataset(train, cfg)
        val_ds = WindowDataset(val, cfg)
        if len(train_ds) == 0:
            rec = dict(method=self.name, stage=state.stage_idx, skipped="no_admitted_data", accepted=False)
            self.logs.append(rec)
            return rec

        # --- candidate training (B) ---
        if not self.buffer and getattr(state, "init_train_segments", None):
            self.buffer.extend([s.copy() for s in state.init_train_segments])
        candidate = type(model)(model.n_channels, cfg).to(cfg.device)
        candidate.load_state_dict(copy.deepcopy(model.state_dict()))
        replay_ds = WindowDataset(self.buffer, cfg) if self.buffer else None
        vl, secs, steps = train_model(
            candidate, train_ds, val_ds, cfg, cfg.cl_epochs, cfg.cl_patience, cfg.cl_max_steps,
            trimmed_frac=self.trim_frac if self.use_trimmed else 0.0,
            log_prefix=self.name, replay_ds=replay_ds, replay_ratio=4.0 if replay_ds else 0.0)

        # --- gates (C) ---
        accepted, reasons = True, []
        # validation gate: candidate must not be worse than current model on admitted val
        cur_val = evaluate_loss(model, val_ds, cfg)
        if vl > cur_val * (1 + self.val_tol):
            accepted = False; reasons.append("val_gate")
        # canary gate
        can_before = can_after = np.nan
        if self.use_canary and state.canary_ds is not None and len(state.canary_ds) > 0:
            can_before = evaluate_loss(model, state.canary_ds, cfg)
            can_after = evaluate_loss(candidate, state.canary_ds, cfg)
            if can_after < can_before * (1 - self.canary_tol):
                accepted = False; reasons.append("canary_absorption")
        if accepted:
            model.load_state_dict(candidate.state_dict())
            self.buffer.extend(train[-2:] if len(train) >= 2 else train)
            tot = sum(len(s) for s in self.buffer)
            while tot > self.buffer_points and self.buffer:
                tot -= len(self.buffer.pop(0))
        else:
            self.absorption_alerts += 1 if "canary_absorption" in reasons else 0
        rec = dict(method=self.name, stage=state.stage_idx, val_loss=vl, cur_val=cur_val,
                   canary_before=can_before, canary_after=can_after,
                   train_time=secs, steps=steps, accepted=accepted, reject_reasons=",".join(reasons),
                   admitted_points=int(sum(len(s) for s in train)),
                   total_points=int(len(state.stream_values)))
        self.logs.append(rec)
        return rec


def evaluate_loss(model, ds, cfg):
    if ds is None or len(ds) == 0:
        return np.nan
    model.eval()
    loader = torch.utils.data.DataLoader(ds, batch_size=512, shuffle=False)
    losses, ns = [], []
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            losses.append(torch.mean((model(xb) - yb) ** 2).item())
            ns.append(len(xb))
    model.train()
    return float(np.average(losses, weights=ns))
