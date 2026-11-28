import numpy as np, pandas as pd
from .config import ACTIONS, BIN, T_DEC, WIN

RULES = dict(
    healthy_gain=5.0,      # pp of unmet demand below which the cell is considered healthy
    sinr_low=20.0, cqi_low=12.0, harq_high=0.08,      # radio-limited if any holds
    spread_high=25.0, worst_low=40.0,                  # unfair: wide spread and a starved UE (pp of demand)
    var_sinr_std=3.0, var_dist_slope=5.0,              # fast channel variation (dB) / movement (m/s)
    load_high=0.9, load_worst=30.0,                    # congested: cell_load, worst UE (pp)
)


def build_state(d, oof, risk_col="score_gb_dsp", t_dec=T_DEC, win=WIN):
    """Advisor state per (config_id, seed), baseline overload runs, window [t_dec-win, t_dec).
    No mobility/traffic labels. Risk comes from the context-free OOF model."""
    b = d[(d.variant == "baseline") & (d.traffic == "overload")]
    w = b[(b.timestamp >= t_dec - win) & (b.timestamp < t_dec)].copy()
    w["cell_load"] = w.served_blocks / 50
    k = ["config_id", "seed"]

    base = w.groupby(k).agg(sinr_med=("sinr", "median"), cqi_med=("cqi", "median"),
                            cell_load=("cell_load", "median"), thr_pct_mean=("thr_pct", "mean"),
                            delay_med=("delay_s", "median"), loss=("pkt_loss", "mean"),
                            harq=("harq_err", "mean"), n_active=("ue_id", "nunique"))
    ue = w.groupby(k + ["ue_id"]).thr_pct.mean().groupby(k).agg(worst_ue="min", spread="std")

    last = w[np.isclose(w.timestamp, t_dec - BIN)].merge(
        oof[["pair_id", "ue_id", "timestamp", risk_col]], on=["pair_id", "ue_id", "timestamp"], how="left")
    last["risk"] = np.where(last.degraded == 1, 1.0, last[risk_col])   # already degraded -> risk 1
    last["dist_slope_abs"] = last.dist_slope.abs()
    var = last.groupby(k).agg(risk_mean=("risk", "mean"), risk_max=("risk", "max"),
                              frac_degraded_now=("degraded", "mean"), sinr_std=("sinr_std", "mean"),
                              sinr_ac1=("sinr_ac1", "mean"), dist_slope_abs=("dist_slope_abs", "mean"))
    state = base.join(ue).join(var)
    state["pair_id"] = [f"{c}_s{s}" for c, s in state.index]
    return state


def rule_action(r, lam, p=RULES):
    """Physics-based rules. gain_cap = unmet demand = upper bound on what any action can recover,
    so power_up (cost lam) is only worth it if gain_cap > lam."""
    gain_cap = 100 - r.thr_pct_mean
    radio_limited = (r.sinr_med < p["sinr_low"]) or (r.cqi_med < p["cqi_low"]) or (r.harq > p["harq_high"])
    if gain_cap < p["healthy_gain"] and r.risk_max < 0.5:
        return "no_action"
    if radio_limited and gain_cap > lam:
        return "power_up"
    unfair = (r.spread > p["spread_high"]) and (r.worst_ue < p["worst_low"])
    variable = (r.sinr_std > p["var_sinr_std"]) or (r.dist_slope_abs > p["var_dist_slope"])
    if unfair and variable:
        return "sched_change"            # PF instead of MaxC/I: fairness under fast variation
    if (r.cell_load > p["load_high"]) and (r.worst_ue < p["load_worst"]):
        return "load_reduce"             # congestion relief
    return "no_action"


def advise_rules(state, lam):
    return state.apply(lambda r: rule_action(r, lam), axis=1)


def advise_always(action):
    return lambda state, lam: pd.Series(action, index=state.index)


def advise_random(seed=0):
    """Seeded draw, used for the choices table only; evaluate.py scores random as an exact expectation."""
    def f(state, lam):
        rng = np.random.default_rng(seed + int(lam))
        return pd.Series(rng.choice(ACTIONS, len(state)), index=state.index)
    return f