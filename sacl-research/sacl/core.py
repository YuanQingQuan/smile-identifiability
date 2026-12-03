"""Core model, config and training utilities for safe autonomous continual learning (SACL).

Model architecture and default hyperparameters follow:
Kuhn et al., "Validation-Gated Continual Learning for Anomaly Detection in
Satellite Telemetry", Acta Astronautica 249:971-985, 2026
(their Telemanom-ESA adaptation), re-implemented here independently.
"""
import time
import logging
from dataclasses import dataclass, field, asdict
from typing import List, Optional
import numpy as np
import torch
import torch.nn as nn


@dataclass
class Config:
    # data
    mission: str = "ESA-Mission1"
    channels: List[str] = field(default_factory=lambda: [f"channel_{i}" for i in range(41, 47)])
    sample_seconds: int = 30
    window_size: int = 250
    pred_window: int = 10
    val_ratio: float = 0.2
    stage_points: int = 322560  # 16 weeks at 30 s sampling
    init_weeks: int = 16        # initial training data length in weeks (experiment 5 varies this)
    # model
    lstm_layers: List[int] = field(default_factory=lambda: [80, 80])
    dropout: float = 0.3
    # training
    lr: float = 0.001
    batch_size: int = 70
    num_epochs: int = 1000
    max_steps_per_epoch: int = 1000
    early_stopping_patience: int = 20
    early_stopping_delta: float = 3e-4
    cl_epochs: int = 100
    cl_patience: int = 5
    cl_max_steps: int = 1000
    # detection (rolling causal threshold, values from vgcl hyperparameter search)
    smooth_span: int = 30
    smooth_percentile: float = 0.019
    roll_window: int = 5000
    roll_q: float = 0.99
    thr_mean: float = 1.3
    thr_std: float = 8.5
    det_buffer: int = 200
    # misc
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    seed: int = 42

    def to_dict(self):
        return asdict(self)


def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class Telemanom(nn.Module):
    """Two-layer LSTM forecaster predicting the next `pred_window` values of each channel."""

    def __init__(self, n_channels: int, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.n_channels = n_channels
        self.lstm1 = nn.LSTM(n_channels, cfg.lstm_layers[0], batch_first=True)
        self.drop1 = nn.Dropout(cfg.dropout)
        self.lstm2 = nn.LSTM(cfg.lstm_layers[0], cfg.lstm_layers[1], batch_first=True)
        self.drop2 = nn.Dropout(cfg.dropout)
        self.dense = nn.Linear(cfg.lstm_layers[1], cfg.pred_window * n_channels)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.drop1(out)
        out, _ = self.lstm2(out)
        h = self.drop2(out[:, -1, :])
        return self.dense(h).view(-1, self.cfg.pred_window, self.n_channels)

    def num_params(self):
        return sum(p.numel() for p in self.parameters())


def make_windows(data: np.ndarray, window: int, pred: int):
    """Memory-efficient sliding-window view: returns inputs (N,window,C), targets (N,pred,C).

    Uses stride tricks on the first axis only; data must be contiguous (T,C).
    Windows are consecutive (stride 1)."""
    from numpy.lib.stride_tricks import sliding_window_view
    T = len(data)
    sample = window + pred
    if T < sample:
        return np.empty((0, window, data.shape[1]), np.float32), np.empty((0, pred, data.shape[1]), np.float32)
    v = sliding_window_view(data, (sample, data.shape[1]))[:, 0]  # (N, sample, C)
    return np.ascontiguousarray(v[:, :window]), np.ascontiguousarray(v[:, window:])


class WindowDataset(torch.utils.data.Dataset):
    """Lazy windowed dataset over a list of segments (already scaled).

    Windows are extracted on access to keep memory linear in raw data size,
    not in the number of overlapping windows."""

    def __init__(self, segments: List[np.ndarray], cfg: Config):
        self.cfg = cfg
        self.segments = [np.ascontiguousarray(s, dtype=np.float32) for s in segments]
        self.sample_len = cfg.window_size + cfg.pred_window
        self.indices = []
        for si, seg in enumerate(self.segments):
            if len(seg) >= self.sample_len:
                self.indices.extend([(si, i) for i in range(len(seg) - self.sample_len + 1)])
        # materialized views for fast bulk access in evaluation
        self.inputs = None
        self.targets = None

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, i):
        si, st = self.indices[i]
        w = self.segments[si][st:st + self.sample_len]
        x = torch.from_numpy(w[:self.cfg.window_size].copy())
        y = torch.from_numpy(w[self.cfg.window_size:].copy())
        return x, y

    def materialize(self):
        """Build dense input/target arrays (use only for small sets like canaries)."""
        xs, ys = [], []
        for si, st in self.indices:
            w = self.segments[si][st:st + self.sample_len]
            xs.append(w[:self.cfg.window_size])
            ys.append(w[self.cfg.window_size:])
        self.inputs = np.array(xs)
        self.targets = np.array(ys)
        return self


def predict_stream(model: Telemanom, data: np.ndarray, cfg: Config, batch: int = 256) -> np.ndarray:
    """Causal batched inference over a continuous stream (T,C) -> aggregated prediction (T,C).

    Prediction for time t uses the window ending at t-? following vgcl 'first' aggregation:
    the model at index t predicts data[t+window : t+window+pred]; we take the first-step
    prediction. Output row i is the prediction for input-window index i (i.e. for time
    i+window). Rows before `window` are undefined and left as zeros; caller handles offset.
    """
    model.eval()
    x, _ = make_windows(data, cfg.window_size, cfg.pred_window)
    if len(x) == 0:
        return np.zeros((0, data.shape[1]), np.float32)
    outs = []
    with torch.no_grad():
        for i in range(0, len(x), batch):
            xb = torch.from_numpy(x[i:i + batch]).to(cfg.device)
            yh = model(xb).cpu().numpy()
            outs.append(yh[:, 0, :])  # first-step prediction
    return np.concatenate(outs)


def ewma_smooth(errors: np.ndarray, span: int) -> np.ndarray:
    import pandas as pd
    return pd.DataFrame(errors).ewm(span=span).mean().values


def compute_errors(yhat: np.ndarray, ytrue: np.ndarray, cfg: Config) -> np.ndarray:
    e = np.abs(yhat - ytrue)
    span = max(2, int(cfg.batch_size * cfg.smooth_span * cfg.smooth_percentile))
    es = ewma_smooth(e, span)
    if len(es) > cfg.window_size * 2:
        es[:cfg.window_size] = es[:cfg.window_size * 2].mean(axis=0)
    return es


def train_model(model: Telemanom, train_ds: WindowDataset, val_ds: Optional[WindowDataset],
                cfg: Config, epochs: int, patience: int, max_steps: int,
                trimmed_frac: float = 0.0, log_prefix: str = "train",
                replay_ds: Optional[WindowDataset] = None, replay_ratio: float = 0.0):
    """Train with early stopping on validation loss. Returns (best_val_loss, train_seconds, steps).

    trimmed_frac: per-batch fraction of highest-loss windows dropped (robust training).
    replay_ds/replay_ratio: mix replay windows into each batch (ER-style)."""
    if len(train_ds) == 0:
        logging.warning(f"{log_prefix}: empty training set, skipping")
        return float("inf"), 0.0, 0
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    loader = torch.utils.data.DataLoader(train_ds, batch_size=cfg.batch_size, shuffle=True,
                                         num_workers=0, drop_last=False)
    replay_loader = None
    if replay_ds is not None and len(replay_ds) > 0:
        replay_loader = torch.utils.data.DataLoader(
            replay_ds, batch_size=max(1, int(cfg.batch_size * replay_ratio)), shuffle=True, drop_last=False)
        replay_iter = iter(replay_loader)

    def val_loss():
        if val_ds is None or len(val_ds) == 0:
            return float("inf")
        model.eval()
        losses, ns = [], []
        vl = torch.utils.data.DataLoader(val_ds, batch_size=512, shuffle=False)
        with torch.no_grad():
            for xb, yb in vl:
                xb, yb = xb.to(cfg.device), yb.to(cfg.device)
                out = model(xb)
                l = torch.mean((out - yb) ** 2)
                losses.append(l.item()); ns.append(len(xb))
        return float(np.average(losses, weights=ns))

    best_val, best_state, pat = val_loss(), {k: v.clone() for k, v in model.state_dict().items()}, 0
    t0, steps = time.time(), 0
    for epoch in range(epochs):
        model.train()
        nb = 0
        for xb, yb in loader:
            if nb >= max_steps:
                break
            nb += 1; steps += 1
            if replay_loader is not None:
                try:
                    rx, ry = next(replay_iter)
                except StopIteration:
                    replay_iter = iter(replay_loader)
                    rx, ry = next(replay_iter)
                xb = torch.cat([xb, rx]); yb = torch.cat([yb, ry])
            xb, yb = xb.to(cfg.device), yb.to(cfg.device)
            out = model(xb)
            per = torch.mean((out - yb) ** 2, dim=(1, 2))
            if trimmed_frac > 0 and len(per) > 4:
                k = max(1, int(len(per) * (1 - trimmed_frac)))
                per = torch.topk(per, k, largest=False).values
            loss = per.mean()
            opt.zero_grad(); loss.backward(); opt.step()
        vl = val_loss()
        if best_val - vl > cfg.early_stopping_delta:
            best_val = vl; pat = 0
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        else:
            pat += 1
        if pat >= patience:
            logging.info(f"{log_prefix}: early stop at epoch {epoch+1}, best val {best_val:.5f}")
            break
    model.load_state_dict(best_state)
    return best_val, time.time() - t0, steps
