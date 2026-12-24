#---------------------------------------DON T FORGET TO SWITCH BACK BETWEEN TEST AND ORIGINAL 

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.gmm import fit_path
from src.theory import Population, n_params_full

KINDS = ["gaussian", "student", "lognormal"]
DIMS = [2, 3]
KS = range(1, 16)
N_TRAIN = 100000
N_TEST = 200000
SEED = 20261224

#test
#N_TRAIN = 10000
#N_TEST = 20000
#KS = range(1, 4)


def one_population(kind, d):
    rng = np.random.default_rng([SEED, KINDS.index(kind), d])
    pop = Population(kind, d)
    x_train = pop.sample(N_TRAIN, rng)
    x_test = pop.sample(N_TEST, rng)

    # Standardise with the training mean and sd; the density of Z = (X - m) / s
    # is the density of X times prod(s), hence the + sum(log s)
    m, s = x_train.mean(axis=0), x_train.std(axis=0)
    z_train = (x_train - m) / s
    z_test = (x_test - m) / s
    log_g = pop.logpdf(x_test) + np.log(s).sum()

    models, path = fit_path(z_train, KS, n_init=2, seed=7)
    rows = []
    diffs = {}
    for K in KS:
        diffs[K] = log_g - models[K].score_samples(z_test)
        rows.append({"kind": kind, "d": d, "K": K, "m_K": n_params_full(K, d),
                     "D_raw": diffs[K].mean(), "se": diffs[K].std() / np.sqrt(N_TEST),
                     "converged": models[K].converged_, "train_loglik": path["loglik"][K - 1]})
    # Standard error of the step D_K - D_{K+1} (same test points, so it is small)
    for row in rows:
        K = row["K"]
        if K < max(KS):
            row["se_step"] = np.std(diffs[K] - diffs[K + 1]) / np.sqrt(N_TEST)
        else:
            row["se_step"] = np.nan
    return rows


results = Parallel(n_jobs=-1)(delayed(one_population)(k, d) for k in KINDS for d in DIMS)
res = pd.DataFrame([row for rows in results for row in rows])
res["D_corr"] = res["D_raw"] - res["m_K"] / (2 * N_TRAIN)
res = res.sort_values(["kind", "d", "K"])
res.to_csv("tables/p2_dk.csv", index=False)

ns = np.unique(np.round(np.logspace(np.log10(300), np.log10(30000), 60)).astype(int))
predictions = []
for (kind, d), g in res.groupby(["kind", "d"]):
    for col in ["D_raw", "D_corr"]:
        D, m_K, Ks = g[col].to_numpy(), g["m_K"].to_numpy(), g["K"].to_numpy()
        for n in ns:
            K_pred = int(Ks[np.argmin(2 * n * D + m_K * np.log(n))])
            predictions.append({"kind": kind, "d": d, "n": n, "which": col, "K_pred": K_pred})
pd.DataFrame(predictions).to_csv("tables/p2_dk_prediction.csv", index=False)
print(res.round(5).to_string(index=False))
