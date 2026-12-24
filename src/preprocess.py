import numpy as np
import pandas as pd

INTEGER_COLUMNS = ["frequency", "variety", "return_count"]


def transform(customers, columns, jitter=False, seed=None, offset=7.0):
    """Put the features on a log scale.

    Durations (recency, mean_gap) get one week added before the log, so that
    differences of a few days (weekends, holidays) are not blown up.

    With jitter=True, an integer count N is replaced by N + U - 0.5 with U uniform
    on [0, 1). Without this, Gaussian components can collapse onto the tied values.
    """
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
    """z-scores: mean 0 and standard deviation 1 in every column."""
    X = np.asarray(X, dtype=float)
    return (X - X.mean(axis=0)) / X.std(axis=0)


def prepare(customers, columns, seed):
    """The usual pipeline before clustering: jitter, log, standardise."""
    return standardise(transform(customers, columns, jitter=True, seed=seed))
