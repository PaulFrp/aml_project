
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.mixture import GaussianMixture

from src import clustering
from src.features import CORE, EXT_ALL
from src.gmm import MAX_ITER, FLOOR_COVAR, fit_path
from src.preprocess import prepare

#KS = range(1, 11)
#SEEDS = range(5)
#B = 20          
N_INIT = 5
COV_TYPES = ["full", "tied", "diag", "spherical"]

#tests 
KS = range(1, 4)
SEEDS = range(1)
B = 2

customers = pd.read_parquet("data/interim/customers.parquet")


def get_data(set_name, seed):
    """Customer ids and the prepared matrix X for one feature set and jitter seed."""
    if set_name == "core":
        data, columns = customers, CORE
    elif set_name == "ext_all":
        data, columns = customers, EXT_ALL
    else:  
        data, columns = customers[customers["country"] == "United Kingdom"], CORE
    return data.index.to_numpy(), prepare(data, columns, seed)


def add_info(table, set_name, seed, X):
    table["set"], table["seed"], table["n"], table["d"] = set_name, seed, len(X), X.shape[1]
    return table


def run_curves(set_name, seed):
    """k-means, the four GMMs and HDBSCAN for one set and one jitter seed."""
    _, X = get_data(set_name, seed)
    _, km = clustering.kmeans_scan(X, KS, n_init=10, seed=seed)
    gm = pd.concat([fit_path(X, KS, n_init=N_INIT, seed=seed, cov=c)[1] for c in COV_TYPES])
    _, hdb = clustering.hdbscan_scan(X)
    return {"kmeans": add_info(km, set_name, seed, X),
            "gmm": add_info(gm, set_name, seed, X),
            "hdbscan": add_info(hdb, set_name, seed, X)}


def stability_summary(method, K, aris, set_name, X):
    return {"method": method, "K": K, "ari_mean": aris.mean(), "ari_sd": aris.std(),
            "ari_q10": np.quantile(aris, 0.1), "set": set_name, "n": len(X), "B": B}


def run_stability(set_name, K):
    """Bootstrap stability of k-means and of the full GMM with K clusters."""
    _, X = get_data(set_name, 0)

    def make_kmeans():
        return KMeans(K, n_init=3, random_state=0)

    def make_gmm():
        return GaussianMixture(K, covariance_type="full", reg_covar=FLOOR_COVAR,
                               max_iter=MAX_ITER, n_init=2, random_state=0)

    rows = [stability_summary("kmeans", K, clustering.bootstrap_ari(X, make_kmeans, B=B, seed=K),
                              set_name, X),
            stability_summary("gmm_full", K, clustering.bootstrap_ari(X, make_gmm, B=B, seed=100 + K),
                              set_name, X)]
    return {"stability": pd.DataFrame(rows)}


def run_stability_hdbscan(set_name, mcs, single):
    _, X = get_data(set_name, 0)
    params = {"min_cluster_size": mcs, "allow_single_cluster": single}
    aris = clustering.subsample_ari_hdbscan(X, params, B=B, seed=mcs)
    row = stability_summary(f"hdbscan_mcs{mcs}_single{single}", np.nan, aris, set_name, X)
    return {"stability": pd.DataFrame([row])}


# ---------- All the fits, in parallel ----------
sets = ["core", "ext_all", "core_uk"]
jobs = []
for s in sets:
    for seed in SEEDS:
        jobs.append(delayed(run_curves)(s, seed))
for s in sets:
    for K in KS:
        if K >= 2:
            jobs.append(delayed(run_stability)(s, K))
for s in sets:
    for mcs in [50, 100]:
        for single in [False, True]:
            jobs.append(delayed(run_stability_hdbscan)(s, mcs, single))
results = Parallel(n_jobs=-1)(jobs)

for name in ["kmeans", "gmm", "hdbscan", "stability"]:
    tables = [r[name] for r in results if name in r]
    pd.concat(tables).to_csv(f"tables/p3_{name}.csv", index=False)


# ---------- Agreement between methods and ambiguity (jitter seed 0) ----------
# K for each method, with rules fixed before looking at the results:
# k-means: highest silhouette; full GMM: lowest BIC (both on jitter seed 0)
km_all = pd.read_csv("tables/p3_kmeans.csv")
gm_all = pd.read_csv("tables/p3_gmm.csv")
for s in sets:
    km = km_all[(km_all["set"] == s) & (km_all["seed"] == 0) & (km_all["K"] >= 2)]
    gm = gm_all[(gm_all["set"] == s) & (gm_all["cov"] == "full") & (gm_all["seed"] == 0)]
    K_km = int(km.loc[km["silhouette"].idxmax(), "K"])
    K_gmm = int(gm.loc[gm["bic"].idxmin(), "K"])

    ids, X = get_data(s, 0)
    models, _ = fit_path(X, KS, n_init=N_INIT, seed=0)
    hdb_labels, _ = clustering.hdbscan_scan(X, min_cluster_sizes=[50])
    labels = {f"kmeans_K{K_km}": KMeans(K_km, n_init=10, random_state=0).fit_predict(X),
              f"gmm_full_K{K_gmm}": models[K_gmm].predict(X),
              "hdbscan_mcs50_single_False": hdb_labels[(50, False)],
              "hdbscan_mcs50_single_True": hdb_labels[(50, True)]}
    clustering.agreement(labels).to_csv(f"tables/p3_agreement_{s}.csv")
    pd.DataFrame(labels, index=ids).to_csv(f"tables/p3_labels_{s}.csv")

    ambiguity = []
    for K in KS:
        if K >= 2:
            row = {"K": K}
            row.update(clustering.ambiguity(models[K].predict_proba(X)))
            ambiguity.append(row)
    ambiguity = pd.DataFrame(ambiguity)
    ambiguity["set"] = s
    ambiguity.to_csv(f"tables/p3_ambiguity_{s}.csv", index=False)

print("done")
