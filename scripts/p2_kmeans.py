#---------------------------------------DON T FORGET TO SWITCH BACK BETWEEN TEST AND ORIGINAL 
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from src.features import CORE
from src.preprocess import prepare
from src.theory import equicorr, lloyd_max

SEED = 20261223
N_1D = 200000
REPS_1D = 5
REPS = 20

#test
#N_1D = 20000
#REPS_1D = 1
#REPS = 2


def r2(x, km):
    return 1 - km.inertia_ / ((x - x.mean(axis=0)) ** 2).sum()


# ---------- 1. One dimension ----------
def one_d(rep):
    rng = np.random.default_rng([SEED, 1, rep])
    x = rng.standard_normal((N_1D, 1))
    return [{"rep": rep, "K": K, "r2": r2(x, KMeans(K, n_init=10, random_state=rep).fit(x))}
            for K in range(1, 9)]


results = Parallel(n_jobs=-1)(delayed(one_d)(rep) for rep in range(REPS_1D))
sim = pd.DataFrame([row for rows in results for row in rows])
sim = sim.groupby("K")["r2"].agg(["mean", "std"])
sim["lloyd_max"] = [1 - lloyd_max(K)[2] for K in sim.index]
sim.to_csv("tables/p2_kmeans_1d.csv")
print(sim.round(5))


# ---------- 2-3. Three dimensions, at the real sample size ----------
customers = pd.read_parquet("data/interim/customers.parquet")
X_real = prepare(customers, CORE, seed=0)
real_corr = np.corrcoef(X_real.T)
covariances = {"isotropic d=3": np.eye(3),
               "equicorrelated 0.5, d=3": equicorr(3, 0.5),
               "real core correlation, d=3": real_corr}
n = len(customers)


def multi_d(name, rep):
    S = covariances[name]
    rng = np.random.default_rng([SEED, 2, list(covariances).index(name), rep])
    x = rng.multivariate_normal(np.zeros(3), S, size=n)
    rows = []
    for K in range(2, 7):
        km = KMeans(K, n_init=10, random_state=rep).fit(x)
        sil = silhouette_score(x, km.labels_, sample_size=n, random_state=rep)
        rows.append({"cov": name, "rep": rep, "K": K, "r2": r2(x, km), "silhouette": sil})
    return rows


results = Parallel(n_jobs=-1)(delayed(multi_d)(c, rep) for c in covariances for rep in range(REPS))
reps = pd.DataFrame([row for rows in results for row in rows])
reps.to_csv("tables/p2_kmeans_dd_reps.csv", index=False)
summary = reps.groupby(["cov", "K"])[["r2", "silhouette"]].agg(["mean", "std"]).round(4)
summary.to_csv("tables/p2_kmeans_dd.csv")
print(summary)

predicted = {}
for name, S in covariances.items():
    predicted[name] = 2 / np.pi * np.linalg.eigvalsh(S)[-1] / np.trace(S)
pd.Series(predicted, name="predicted_r2_K2").to_csv("tables/p2_kmeans_dd_prediction.csv")
print("predicted R2 at K=2:", {k: round(v, 4) for k, v in predicted.items()})
print("real core correlation matrix:\n", np.round(real_corr, 3))
print("eigenvalues:", np.round(np.linalg.eigvalsh(real_corr)[::-1], 3))


# ---------- Silhouette of a 1-D Gaussian with K = 2 ----------
rng = np.random.default_rng([SEED, 3])
sil_1d = []
for rep in range(REPS):
    x = rng.standard_normal((n, 1))
    km = KMeans(2, n_init=10, random_state=rep).fit(x)
    sil_1d.append(silhouette_score(x, km.labels_))
print(f"1-D Gaussian, K=2 silhouette: mean {np.mean(sil_1d):.4f} sd {np.std(sil_1d):.4f}")
pd.Series(sil_1d, name="silhouette_1d_K2").to_csv("tables/p2_silhouette_1d.csv", index=False)
