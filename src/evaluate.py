import numpy as np, pandas as pd
from .config import ACTIONS, LAMBDAS, GROUPS
from .outcomes import utility_table


def boot_ci(x, n=2000, seed=0):
    x = np.asarray(x, float)
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), (n, len(x)))].mean(axis=1)
    return np.percentile(m, [2.5, 97.5])


def pair_regret(U, choice):
    choice = choice.reindex(U.index)
    cols = U.columns.get_indexer(choice.to_numpy())
    chosen = U.to_numpy()[np.arange(len(U)), cols]
    best = U.max(axis=1).to_numpy()
    return best - chosen, chosen


def _row(name, lam, mode, regret, util, match, n_fb=0):
    rlo, rhi = boot_ci(regret); mlo, mhi = boot_ci(match)
    return dict(advisor=name, lam=lam, lr_mode=mode, n_pairs=len(regret), mean_utility=np.mean(util),
                mean_regret=np.mean(regret), regret_lo=rlo, regret_hi=rhi,
                match_rate=np.mean(match), match_lo=mlo, match_hi=mhi, n_fallback=n_fb)


def evaluate_all(res, state, advisors, lambdas=LAMBDAS):
    rows, choices = [], []
    for lam in lambdas:
        picks = {}
        for name, fn in advisors.items():
            c = fn(state, lam); picks[name] = c
            meta = getattr(fn, "last_meta", None)
            ch = pd.DataFrame({"pair_id": state.pair_id, "lam": lam, "advisor": name, "action": c})
            if meta is not None:
                ch = ch.join(meta)
            choices.append(ch.reset_index())
        for mode in ("strict", "offload"):
            U = utility_table(res, lam, mode)
            best = U.max(axis=1).to_numpy()
            rows.append(_row("oracle", lam, mode, np.zeros(len(U)), best, np.ones(len(U))))
            exp_u = U.mean(axis=1).to_numpy()                       # random = exact expectation
            rows.append(_row("random", lam, mode, best - exp_u, exp_u,
                             (U.ge(best - 1e-9, axis=0)).mean(axis=1).to_numpy()))
            for name, c in picks.items():
                reg, chosen = pair_regret(U, c)
                meta = getattr(advisors[name], "last_meta", None)
                n_fb = int((meta.source == "fallback").sum()) if meta is not None else 0
                rows.append(_row(name, lam, mode, reg, chosen, (reg <= 1e-9).astype(float), n_fb))
    return pd.DataFrame(rows), pd.concat(choices, ignore_index=True)


def ablation(res, state, advisors, lambdas=LAMBDAS, seed=0):
    """Neutralise (median) or shuffle one column group at a time; noise_cols appends 2 pure-noise
    columns (only LLM sees them; rules must be unchanged by construction)."""
    rng = np.random.default_rng(seed)
    conds = {"full": state, "noise_cols": state}
    for g, cols in GROUPS.items():
        s = state.copy()
        for c in cols:
            s[c] = s[c].median()
        conds[f"neutral:{g}"] = s
        s = state.copy()
        perm = rng.permutation(len(s))
        for c in cols:
            s[c] = s[c].to_numpy()[perm]
        conds[f"shuffle:{g}"] = s
    rows = []
    for name, fn in advisors.items():
        for lam in lambdas:
            reg = {}
            for cname, st in conds.items():
                if cname == "noise_cols" and hasattr(fn, "include_noise"):
                    fn.include_noise = True
                try:
                    c = fn(st, lam)
                finally:
                    if hasattr(fn, "include_noise"):
                        fn.include_noise = False
                for mode in ("strict", "offload"):
                    reg[(cname, mode)] = pair_regret(utility_table(res, lam, mode), c)[0]
            for (cname, mode), r in reg.items():
                diff = r - reg[("full", mode)]
                lo, hi = boot_ci(diff)
                rows.append(dict(advisor=name, condition=cname, lam=lam, lr_mode=mode,
                                 mean_regret=r.mean(), delta_vs_full=diff.mean(), delta_lo=lo, delta_hi=hi))
    return pd.DataFrame(rows)