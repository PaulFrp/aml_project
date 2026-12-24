import time
import warnings

import pandas as pd
import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

FLOOR_COVAR = 1e-3    # floor to avoid gaussian colapse
MAX_ITER = 500


def fit_gmm(X, K, seed, n_init, reg_covar=FLOOR_COVAR, cov="full"):
    """One sklearn GaussianMixture with the default tolerance."""
    gm = GaussianMixture(K, covariance_type=cov, reg_covar=reg_covar,
                         max_iter=MAX_ITER, n_init=n_init, random_state=seed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        gm.fit(X)
    return gm


def fit_path(X, Ks=range(1, 11), n_init=5, seed=0, reg_covar=FLOOR_COVAR, cov="full"):
    """Fit one mixture per K, independently. Returns a dict {K: model} and a
    table with one row per K (same columns as src/gmm.py)."""
    X = np.asarray(X, dtype=float)
    n = len(X)
    models = {}
    rows = []
    for K in Ks:
        start = time.perf_counter()
        gm = fit_gmm(X, K, seed, n_init, reg_covar, cov)
        loglik = gm.score(X) * n
        # The models are nested, so at the true maximum the log-likelihood cannot
        # drop when K grows. With early stopping it can: we record by how much.
        if rows:
            gap = max(0.0, rows[-1]["loglik"] - loglik)
        else:
            gap = 0.0

        rows.append({"cov": cov, "K": K, "loglik": loglik, "bic": gm.bic(X), "aic": gm.aic(X),
                     "m": gm._n_parameters(), "converged": gm.converged_,
                     "n_iter": gm.n_iter_, "warm_start_won": False,
                     "loglik_standard": loglik,
                     "seconds": time.perf_counter() - start, "monotone_gap": gap})
        models[K] = gm
    return models, pd.DataFrame(rows)
