import numpy as np, pandas as pd
from .config import KEY, H, W, BIN, WARMUP_S


def load_kpis(path):
    d = pd.read_csv(path)
    return d.sort_values(KEY + ["timestamp"]).reset_index(drop=True)


def _spec(s, what, w=16):
    """Rolling FFT over the last w samples (causal): share of power above ~0.6 Hz, or log total power."""
    x = s.to_numpy(float)
    out = np.full(len(x), np.nan)
    if len(x) >= w:
        win = np.lib.stride_tricks.sliding_window_view(x, w)
        win = win - win.mean(axis=1, keepdims=True)
        P = np.abs(np.fft.rfft(win * np.hanning(w), axis=1)) ** 2
        tot = P[:, 1:].sum(axis=1) + 1e-9
        out[w - 1:] = P[:, 5:].sum(axis=1) / tot if what == "share" else np.log1p(tot)
    return pd.Series(out, index=s.index)


def add_causal_features(d):
    """All features at row t use only rows <= t of the same (pair_id, variant, ue_id) series.
    Expects d sorted by KEY + timestamp."""
    d = d.copy()

    def gt(col, fn):
        return d.groupby(KEY, sort=False)[col].transform(fn)

    d["thr_pct"] = (d.throughput_Bps / d.offered_Bps * 100).clip(0, 150)
    d["degraded"] = ((d.thr_pct < 80) | (d.delay_s > 1)).astype(int)
    d["sinr_c"] = d.sinr.clip(-15, 40)
    d["delay_c"] = d.delay_s.clip(0, 10)

    d["sinr_lp"] = gt("sinr_c", lambda s: s.ewm(alpha=0.3, adjust=False).mean())
    d["cqi_lp"] = gt("cqi", lambda s: s.ewm(alpha=0.3, adjust=False).mean())
    d["sinr_hf"] = d.sinr_c - d.sinr_lp

    d["sinr_slope"] = d.groupby(KEY, sort=False)["sinr_lp"].diff(6) / 3
    d["cqi_slope"] = d.groupby(KEY, sort=False)["cqi_lp"].diff(6) / 3
    d["dist_slope"] = d.groupby(KEY, sort=False)["distance"].diff(6) / 3   # m/s

    d["sinr_std"] = gt("sinr_c", lambda s: s.rolling(W).std())
    d["hf_std"] = gt("sinr_hf", lambda s: s.rolling(W).std())
    d["thr_mean"] = gt("thr_pct", lambda s: s.rolling(W).mean())
    d["thr_std"] = gt("thr_pct", lambda s: s.rolling(W).std())
    d["delay_mean"] = gt("delay_c", lambda s: s.rolling(W).mean())
    d["harq_mean"] = gt("harq_err", lambda s: s.rolling(W).mean())
    d["sinr_ac1"] = gt("sinr_c", lambda s: s.rolling(20).corr(s.shift(1)))

    d["sig_var"] = gt("sinr_lp", lambda s: s.rolling(W).var())
    d["noise_var"] = gt("sinr_hf", lambda s: s.rolling(W).var())
    d["trend_to_fading_db"] = 10 * np.log10((d.sig_var + 1e-3) / (d.noise_var + 1e-3))

    d["hf_share"] = gt("sinr_c", lambda s: _spec(s, "share"))
    d["log_power"] = gt("sinr_c", lambda s: _spec(s, "power"))
    return d.replace([np.inf, -np.inf], np.nan)


def add_target(d, h=H):
    """label = degraded at any of the next h steps (NaN if the full horizon is not available).
    """
    d = d.copy()
    g = d.groupby(KEY, sort=False)["degraded"]
    fut = pd.concat([g.shift(-k) for k in range(1, h + 1)], axis=1)
    label = fut.max(axis=1)
    label[fut.isna().any(axis=1)] = np.nan
    d["label"] = label
    d["steps_to_onset"] = np.where(d.label == 1, fut.fillna(0).to_numpy().argmax(axis=1) + 1, np.nan)
    onset_t = (d.timestamp + BIN * d.steps_to_onset).astype(str)
    d["event"] = np.where(d.label == 1, d.pair_id + "|" + d.ue_id.astype(str) + "|" + onset_t, "")
    return d


def candidate_set(d):
    """Baseline rows, past warm-up (seconds), currently healthy, full horizon available."""
    m = (d.variant == "baseline") & (d.t_since_join >= WARMUP_S) & (d.degraded == 0) & d.label.notna()
    return d[m].reset_index(drop=True)