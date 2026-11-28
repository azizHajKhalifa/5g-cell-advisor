import numpy as np, pandas as pd
from src.outcomes import utility_table
from src.evaluate import pair_regret


def _res():
    rows = []
    for seed, (b, p, s, l_strict, l_off) in enumerate([(70, 90, 75, 58, 95), (80, 85, 70, 57, 90)]):
        for v, ms, mo in [("baseline", b, b), ("power_up", p, p), ("sched_change", s, s), ("load_reduce", l_strict, l_off)]:
            rows.append(dict(config_id="c", seed=seed, variant=v, met_strict=ms, met_offload=mo))
    return pd.DataFrame(rows)


def test_utility_and_strict_le_offload():
    res = _res()
    U0, U10 = utility_table(res, 0, "strict"), utility_table(res, 10, "strict")
    assert np.allclose(U0.power_up - U10.power_up, 10)
    assert (utility_table(res, 0, "strict").load_reduce <= utility_table(res, 0, "offload").load_reduce).all()


def test_oracle_has_zero_regret():
    U = utility_table(_res(), 5, "strict")
    reg, _ = pair_regret(U, U.idxmax(axis=1))
    assert np.allclose(reg, 0)