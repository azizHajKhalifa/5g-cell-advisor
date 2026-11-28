from pathlib import Path
import pandas as pd, streamlit as st

OUT = Path("outputs")
st.set_page_config(page_title="5G Cell Performance Advisor", layout="wide")
st.title("5G Cell Performance Advisor")
st.caption("Replay of precomputed results from 108 Simu5G runs: single cell, 3 seeds, 18 baseline/action pairs. No live control.")


@st.cache_data
def rd(name):
    p = OUT / name
    return pd.read_csv(p) if p.exists() else None


t1, t2, t3, t4 = st.tabs(["Early-warning predictor", "Advisors", "Pair replay", "Power BI"])

with t1:
    pooled, folds, imp = rd("predictor_pooled.csv"), rd("predictor_folds.csv"), rd("feature_importance.csv")
    if pooled is not None:
        st.subheader("Pooled out-of-fold AP (leave-one-seed-out, cluster bootstrap 95% CI)")
        st.dataframe(pooled, width="stretch")
        st.subheader("Per held-out seed")
        st.dataframe(folds, width="stretch")
    if imp is not None:
        st.subheader("Permutation importance (GB raw+dsp, held-out folds)")
        st.bar_chart(imp.head(15).set_index("feature")["importance_mean"])

with t2:
    s = rd("advisor_summary.csv")
    if s is not None:
        mode = st.radio("load_reduce scoring", ["strict", "offload"], horizontal=True)
        st.caption("strict = shed UEs unserved (lower bound). offload = shed UEs fully served elsewhere (upper bound). Never averaged.")
        sub = s[s.lr_mode == mode]
        st.subheader("Mean regret by lambda (points of demand met, lower is better)")
        st.dataframe(sub.pivot(index="advisor", columns="lam", values="mean_regret").round(2))
        lam = st.select_slider("lambda (pp)", sorted(sub.lam.unique()))
        st.dataframe(sub[sub.lam == lam].drop(columns=["lam", "lr_mode"]).round(3), width="stretch")
        st.caption("n = 18 pairs everywhere. CIs treat pairs as exchangeable and are optimistic.")
    ab = rd("ablation.csv")
    if ab is not None:
        st.subheader("Column-group ablation (delta regret vs full state, paired bootstrap CI)")
        st.dataframe(ab, width="stretch")

with t3:
    res, ch, stt = rd("outcomes.csv"), rd("choices.csv"), rd("state.csv")
    if res is not None and stt is not None:
        pair = st.selectbox("Pair", sorted(stt.pair_id))
        st.write("State at t = 20 s"); st.dataframe(stt[stt.pair_id == pair].T.astype(str))
        st.write("Recorded outcomes (t >= 20 s)"); st.dataframe(res[res.pair_id == pair])
        st.write("Advisor choices"); st.dataframe(ch[ch.pair_id == pair].drop(columns=["raw"], errors="ignore"))

with t4:
    img = Path("docs/powerbi_export.png")
    if img.exists():
        st.image(str(img), caption="Static Power BI export (built from outputs/*.csv)")
    else:
        st.info("Place a Power BI export at docs/powerbi_export.png.")