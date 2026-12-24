#---------------------------------------DON T FORGET TO SWITCH BACK BETWEEN TEST AND ORIGINAL 

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.features import CORE
from src.gmm import fit_path
from src.preprocess import standardise, transform

customers = pd.read_parquet("data/interim/customers.parquet")
KS = range(1, 11)
N_SEEDS = 5

#tests 
#KS = range(1, 4)
#N_SEEDS = 1

FEATURE_SETS = {
    "core": CORE,
    "ext_rate": CORE + ["variety", "return_rate"],
    "ext_count": CORE + ["variety", "return_count"],
    "repeat_count": CORE + ["variety", "return_count", "mean_gap"],   
}

# Tied values that can attract a component
TIES = {"frequency": 1, "return_rate": 0.0, "return_count": 0}
TIES_REPEAT = {"frequency": 2, "return_count": 0}


def fit_one(set_name, mode, reg, seed):
    columns = FEATURE_SETS[set_name]
    data = customers
    ties = TIES
    if set_name == "repeat_count":
        data = customers[customers["frequency"] >= 2]
        ties = TIES_REPEAT

    # Raw runs are stored with seed -1; they have no jitter so the seed is not used
    X = standardise(transform(data, columns, jitter=(mode == "jitter"), seed=max(seed, 0)))
    tied = [(columns.index(c), (data[c] == v).to_numpy()) for c, v in ties.items() if c in columns]

    models, path = fit_path(X, KS, n_init=5, seed=0, reg_covar=reg)
    floor = 2 * reg + 1e-3
    rows = []
    for K in KS:
        gm = models[K]
        resp = gm.predict_proba(X)
        n_collapsed = 0
        collapsed_weight = 0.0
        smallest_var = np.inf
        for k in range(K):
            S = gm.covariances_[k]
            collapsed = False
            for j, on_tie in tied:
                share_on_tie = resp[on_tie, k].sum() / resp[:, k].sum()
                if share_on_tie > 0.95:
                    smallest_var = min(smallest_var, S[j, j])
                    if S[j, j] <= floor:
                        collapsed = True
            n_collapsed += collapsed
            collapsed_weight += gm.weights_[k] * collapsed

        min_eig = min(np.linalg.eigvalsh(S)[0] for S in gm.covariances_)
        rows.append({"set": set_name, "mode": mode, "reg_covar": reg, "seed": seed, "K": K,
                     "bic": gm.bic(X), "aic": gm.aic(X), "loglik": gm.score(X) * len(X),
                     "converged": gm.converged_,
                     "warm_start_won": bool(path["warm_start_won"][K - 1]),
                     "n_collapsed": n_collapsed, "collapsed_weight": collapsed_weight,
                     "tie_comp_min_var": smallest_var, "min_eig": min_eig,
                     "degenerate": min_eig <= floor})
    return rows

# Raw counts get one run each, jittered counts one run per seed
jobs = []
for s in FEATURE_SETS:
    for reg in [1e-6, 1e-3, 1e-2]:
        jobs.append((s, "raw", reg, -1))
    for reg in [1e-6, 1e-3]:
        for seed in range(N_SEEDS):
            jobs.append((s, "jitter", reg, seed))

results = Parallel(n_jobs=-1)(delayed(fit_one)(*job) for job in jobs)
res = pd.DataFrame([row for rows in results for row in rows])
res.to_csv("tables/p1_collapse_all.csv", index=False)

# Summary: K chosen by BIC and whether something collapsed
def list_of_K(d, flag):
    ks = d["K"][d[flag] > 0].astype(str)
    return ",".join(ks) if len(ks) else "-"


keys = ["set", "mode", "reg_covar", "seed"]
summary = []
for key, d in res.groupby(keys):
    best = d.loc[d["bic"].idxmin()]
    summary.append(dict(zip(keys, key)) | {
        "K_bic": best["K"],
        "collapsed_at_K_bic": best["n_collapsed"],
        "collapsed_weight_at_K_bic": round(best["collapsed_weight"], 3),
        "min_eig_at_K_bic": f"{best['min_eig']:.1e}",
        "K_with_degenerate": list_of_K(d, "degenerate"),
        "K_with_any_collapse": list_of_K(d, "n_collapsed"),
    })
summary = pd.DataFrame(summary)
summary.to_csv("tables/p1_collapse_summary.csv", index=False)
print(summary.to_string(index=False))
