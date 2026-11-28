import numpy as np, pandas as pd
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.inspection import permutation_importance
from .config import RAW, DSP, CTX

GB_MODELS = {"gb_raw": RAW, "gb_dsp": RAW + DSP, "gb_ctx": RAW + DSP + CTX}
LABELS = {"gb_raw": "GB raw", "gb_dsp": "GB raw+dsp", "gb_ctx": "GB raw+dsp+context",
          "lr_dsp": "LR raw+dsp", "naive_thr": "naive: thr_pct", "naive_sinr": "naive: SINR"}
ID_COLS = ["pair_id", "ue_id", "seed", "timestamp", "label", "speed_mps", "event", "steps_to_onset"]


def loso_splits(C):
    """Leave-one-seed-out: yields (test_seed, train_positions, test_positions)."""
    seeds = C.seed.to_numpy()
    for s in sorted(np.unique(seeds)):
        yield s, np.flatnonzero(seeds != s), np.flatnonzero(seeds == s)


def _gb():
    return HistGradientBoostingClassifier(max_depth=4, learning_rate=0.05, max_iter=300, random_state=0)


def _lr():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                         LogisticRegression(max_iter=2000, class_weight="balanced"))


def fold_metrics(te, score, pred):
    y = te.label.to_numpy(int)
    m = (te.speed_mps > 0).to_numpy()
    o = {"AP": average_precision_score(y, score),
         "AP_mobile": average_precision_score(y[m], score[m]) if y[m].sum() else np.nan,
         "precision": y[pred == 1].mean() if pred.sum() else np.nan,
         "recall": pred[y == 1].mean()}
    p = te[y == 1].assign(alert=pred[y == 1])
    a = p[p.alert == 1].groupby("event").steps_to_onset.max() * 0.5   # earliest alert before onset (s)
    o["events"] = p.event.nunique()
    o["event_detect"] = len(a) / o["events"]
    o["median_lead_s"] = a.median()
    return o


def pooled_ap_ci(oof, col, n_boot=500, seed=0):
    """Pooled out-of-fold AP with a cluster bootstrap over (pair, UE) series."""
    y = oof.label.to_numpy(int)
    sc = oof[col].to_numpy()
    groups = (oof.pair_id + "|" + oof.ue_id.astype(str)).to_numpy()
    idx = pd.Series(np.arange(len(oof))).groupby(groups).apply(lambda s: s.to_numpy()).tolist()
    rng = np.random.default_rng(seed)
    aps = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(idx), len(idx))
        ii = np.concatenate([idx[i] for i in pick])
        if y[ii].sum() > 0:
            aps.append(average_precision_score(y[ii], sc[ii]))
    lo, hi = np.percentile(aps, [2.5, 97.5])
    return average_precision_score(y, sc), lo, hi


def run_predictor(C, out_dir, n_boot=500, importance=True):
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    oof = C[ID_COLS].copy()
    for k in LABELS:
        oof["score_" + k] = np.nan
    fold_rows, imp_rows = [], []

    for s, tr_i, te_i in loso_splits(C):
        tr, te = C.iloc[tr_i], C.iloc[te_i]
        ytr = tr.label.to_numpy(int)
        pw = ytr.mean()
        w = np.where(ytr == 1, (1 - pw) / pw, 1.0)

        for key, feats in GB_MODELS.items():
            mdl = _gb().fit(tr[feats], ytr, sample_weight=w)
            sc = mdl.predict_proba(te[feats])[:, 1]
            oof.loc[oof.index[te_i], "score_" + key] = sc
            fold_rows.append({"model": LABELS[key], "test_seed": s, **fold_metrics(te, sc, (sc >= 0.5).astype(int))})
            if importance and key == "gb_dsp":
                pi = permutation_importance(mdl, te[feats], te.label.to_numpy(int),
                                            scoring="average_precision", n_repeats=3, random_state=0)
                imp_rows.append(pd.DataFrame({"feature": feats, "importance": pi.importances_mean, "fold": s}))

        feats = RAW + DSP
        lr = _lr().fit(tr[feats], ytr)
        sc = lr.predict_proba(te[feats])[:, 1]
        oof.loc[oof.index[te_i], "score_lr_dsp"] = sc
        fold_rows.append({"model": LABELS["lr_dsp"], "test_seed": s, **fold_metrics(te, sc, (sc >= 0.5).astype(int))})

        for key, col in [("naive_thr", "thr_pct"), ("naive_sinr", "sinr_c")]:
            p_, r_, th = precision_recall_curve(ytr, -tr[col].to_numpy())
            thr = th[np.argmax((2 * p_ * r_ / (p_ + r_ + 1e-9))[:-1])]   # tuned on training seeds only
            sc = -te[col].to_numpy()
            oof.loc[oof.index[te_i], "score_" + key] = sc
            fold_rows.append({"model": LABELS[key], "test_seed": s, **fold_metrics(te, sc, (sc >= thr).astype(int))})

    folds = pd.DataFrame(fold_rows)
    pooled = []
    for k, name in LABELS.items():
        ap, lo, hi = pooled_ap_ci(oof, "score_" + k, n_boot=n_boot)
        pooled.append({"model": name, "AP_pooled": ap, "ci_lo": lo, "ci_hi": hi,
                       "n_rows": len(oof), "base_rate": oof.label.mean(), "n_events": oof[oof.label == 1].event.nunique()})
    pooled = pd.DataFrame(pooled)

    folds.round(4).to_csv(out_dir / "predictor_folds.csv", index=False)
    pooled.round(4).to_csv(out_dir / "predictor_pooled.csv", index=False)
    oof.to_csv(out_dir / "oof_predictions.csv", index=False)
    if imp_rows:
        imp = (pd.concat(imp_rows).groupby("feature").importance.agg(["mean", "std"])
               .rename(columns={"mean": "importance_mean", "std": "importance_std"})
               .sort_values("importance_mean", ascending=False).reset_index())
        imp.round(5).to_csv(out_dir / "feature_importance.csv", index=False)

    print(folds.groupby("model").mean(numeric_only=True).drop(columns="test_seed").round(3).to_string())
    print(pooled.round(3).to_string(index=False))
    return oof