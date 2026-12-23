import numpy as np
import pandas as pd

INTEGER_COLUMNS = ["frequency", "variety", "return_count"]


def transform(customers, columns, jitter=False, seed=None, offset=7.0):
    rng = np.random.default_rng(seed)
    out = pd.DataFrame(index=customers.index)
    for col in columns:
        x = customers[col].to_numpy(dtype=float)
        if jitter and col in INTEGER_COLUMNS:
            x = x + rng.uniform(0.0, 1.0, size=len(x)) - 0.5

        if col in ["recency", "mean_gap"]:
            out["log_" + col] = np.log(x + offset)
        elif col == "return_rate":
            out["asin_sqrt_return"] = np.arcsin(np.sqrt(x))
        elif col == "return_count":
            out["log1p_return_count"] = np.log1p(x)
        else:
            out["log_" + col] = np.log(x)
    return out


def standardise(X):
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0)


def prepare(customers, columns, seed):
    return standardise(transform(customers, columns, jitter=True, seed=seed))
