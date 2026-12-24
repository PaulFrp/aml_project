#---------------------------------------DON T FORGET TO SWITCH BACK BETWEEN TEST AND ORIGINAL 

import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.gmm import fit_path
from src.theory import Population, standardise

KINDS = ["gaussian", "student", "lognormal"]
DIMS = [2, 3]
#NS = [300, 1000, 3000, 10000]
#N_REPS = 20
#KS = range(1, 16)
SEED = 20261223

#test
NS = [300]
N_REPS = 2
KS = range(1, 4)

def one_sample(kind, d, n, rep):
    rng = np.random.default_rng(np.random.SeedSequence([SEED, KINDS.index(kind), d, n, rep]))
    x, _ = standardise(Population(kind, d).sample(n, rng))
    _, path = fit_path(x, KS, n_init=3, seed=int(rng.integers(2**31)))
    path["kind"], path["d"], path["n"], path["rep"] = kind, d, n, rep
    return path


start = time.time()
# Largest n first so that the slowest jobs start early
jobs = [(kind, d, n, rep) for n in sorted(NS, reverse=True) for kind in KINDS
        for d in DIMS for rep in range(N_REPS)]
curves = pd.concat(Parallel(n_jobs=-1)(delayed(one_sample)(*job) for job in jobs),
                   ignore_index=True)
curves.to_csv("tables/p2_bic_sim_curves.csv", index=False)

# K selected in each replication, for BIC and AIC, with the cap at 8 or 15
summaries = []
for criterion in ["bic", "aic"]:
    for k_max in [8, 15]:
        d = curves[curves["K"] <= k_max]
        chosen = d.loc[d.groupby(["kind", "d", "n", "rep"])[criterion].idxmin()]
        K = chosen.groupby(["kind", "d", "n"])["K"]
        s = pd.DataFrame({"median": K.median(), "q25": K.quantile(0.25), "q75": K.quantile(0.75),
                          "min": K.min(), "max": K.max(),
                          "share_at_cap": K.apply(lambda k: (k == k_max).mean())})
        s["criterion"] = criterion
        s["K_max"] = k_max
        summaries.append(s.reset_index())
summary = pd.concat(summaries)
summary.to_csv("tables/p2_bic_sim_summary.csv", index=False)

print(f"{time.time() - start:.0f} s; fits that did not converge: {(~curves['converged']).sum()}")
print(summary[summary["criterion"] == "bic"].to_string(index=False))
