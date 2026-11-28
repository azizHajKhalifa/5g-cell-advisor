import numpy as np, pandas as pd
from .config import ACTIONS, VARIANT_OF, T_DEC


def outcome_table(d):
    """One row per (config_id, seed, variant) on overload scenarios, measured over t >= T_DEC.
    met_strict : delivered / original demand (shed UEs unserved)
    met_offload: shed UEs counted as fully served elsewhere (optimistic upper bound)
    met_surv   : delivered / surviving demand (diagnostic only, not scored: survivor bias)"""
    o = d[(d.timestamp >= T_DEC) & (d.traffic == "overload")].copy()
    o["thr_pct"] = (o.throughput_Bps / o.offered_Bps * 100).clip(0, 150)
    k = ["config_id", "seed", "variant"]
    tot = (o.groupby(k + ["timestamp"])
           .agg(thr=("throughput_Bps", "sum"), n0=("num_ues", "first"),
                off=("offered_Bps", "first"), n_act=("ue_id", "nunique")).reset_index())
    tot["met_strict"] = tot.thr / (tot.n0 * tot.off) * 100
    tot["met_offload"] = (tot.thr + (tot.n0 - tot.n_act) * tot.off) / (tot.n0 * tot.off) * 100
    tot["met_surv"] = tot.thr / (tot.n_act * tot.off) * 100
    agg = tot.groupby(k)[["met_strict", "met_offload", "met_surv"]].mean()
    worst = o.groupby(k + ["ue_id"]).thr_pct.mean().groupby(k).min().rename("worst_ue_pct")
    deg = (o.assign(deg=((o.thr_pct < 80) | (o.delay_s > 1)).astype(int))
           .groupby(k).deg.mean().mul(100).rename("degraded_pct_survivors"))
    res = agg.join(worst).join(deg).reset_index()
    res["pair_id"] = res.config_id + "_s" + res.seed.astype(str)
    return res


def utility_table(res, lam, lr_mode):
    """U = demand met - lam*[power_up]. Rows (config_id, seed), columns = actions.
    lr_mode in {'strict','offload'} only changes how load_reduce is scored."""
    assert lr_mode in ("strict", "offload")
    cols = {}
    for a in ACTIONS:
        s = res[res.variant == VARIANT_OF[a]].set_index(["config_id", "seed"])
        col = "met_offload" if (a == "load_reduce" and lr_mode == "offload") else "met_strict"
        cols[a] = s[col] - (lam if a == "power_up" else 0.0)
    return pd.DataFrame(cols).dropna()