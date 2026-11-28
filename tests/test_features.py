import numpy as np, pandas as pd
from src.features import add_causal_features
from src.config import DSP


def _toy(n=90, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) * 0.5
    return pd.DataFrame({
        "pair_id": "p", "variant": "baseline", "ue_id": 0, "timestamp": t, "throughput_Bps": rng.uniform(1e5, 4e5, n),
        "offered_Bps": 400000, "delay_s": rng.uniform(.005, .02, n), "sinr": rng.normal(20, 5, n),
        "cqi": rng.integers(5, 15, n).astype(float), "distance": 200 + t * 1.5, "pkt_loss": 0.0,
        "harq_err": rng.uniform(0, .2, n), "served_blocks": rng.uniform(30, 45, n)})


def test_features_are_causal():
    df = _toy()
    full = add_causal_features(df)
    for k in (30, 50, 70):
        head = add_causal_features(df.iloc[:k])
        np.testing.assert_allclose(head[DSP].to_numpy(float), full.iloc[:k][DSP].to_numpy(float), equal_nan=True)