import numpy as np, pandas as pd
from src.predictor import loso_splits


def test_no_seed_in_both_train_and_test():
    C = pd.DataFrame({"seed": np.repeat([0, 1, 2], 10)})
    for s, tr, te in loso_splits(C):
        assert set(C.seed.iloc[tr]).isdisjoint(set(C.seed.iloc[te]))
        assert set(C.seed.iloc[te]) == {s}
        assert len(tr) + len(te) == len(C)