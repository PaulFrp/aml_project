import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import RepeatedKFold

from src.features import CORE
from src.gmm import fit_path     
from src.preprocess import transform

MODELS = ["intercept", "segments_gmm", "segments_km", "rfm_bins", "raw", "raw_segments"]


def dummies(labels, n_levels):
    """One-hot encoding without the first level (the regression has an intercept)."""
    D = np.zeros((len(labels), n_levels))
    D[np.arange(len(labels)), labels] = 1.0
    return D[:, 1:]


class FoldModels:
    """Everything learnt on the training customers of one fold."""
    def __init__(self, Ks=range(1, 11), n_init=3, jitter_seed=0):
        self.Ks = Ks
        self.n_init = n_init
        self.jitter_seed = jitter_seed

    def fit(self, train):
        logs = transform(train, CORE).to_numpy()
        self.reg_mean, self.reg_sd = logs.mean(axis=0), logs.std(axis=0)

        # Clustering features: jitter, log, standardise with the training mean and sd
        jittered = transform(train, CORE, jitter=True, seed=self.jitter_seed).to_numpy()
        self.cl_mean, self.cl_sd = jittered.mean(axis=0), jittered.std(axis=0)
        X = (jittered - self.cl_mean) / self.cl_sd

        # GMM with K chosen by BIC
        models, table = fit_path(X, self.Ks, n_init=self.n_init, seed=0)
        self.K_gmm = int(table["K"][table["bic"].idxmin()])
        self.gmm = models[self.K_gmm]

        # k-means with K chosen by silhouette
        silhouettes = {}
        for K in range(2, 11):
            labels = KMeans(K, n_init=5, random_state=0).fit_predict(X)
            silhouettes[K] = silhouette_score(X, labels)
        self.K_km = max(silhouettes, key=silhouettes.get)
        self.km = KMeans(self.K_km, n_init=10, random_state=0).fit(X)

        # Quintile edges for the RFM bins (repeated edges are dropped).
        # The levels come from linspace (its 0.6 is 0.6000000000000001), as in the run
        # that produced the tables; typing [0.2, 0.4, 0.6, 0.8] moves one edge slightly.
        levels = np.linspace(0, 1, 6)[1:-1]
        self.edges = []
        for j in range(len(CORE)):
            self.edges.append(np.unique(np.quantile(logs[:, j], levels)))
        return self

    def design(self, customers, jitter_seed):
        """The input matrix of every model for these customers."""
        logs = transform(customers, CORE).to_numpy()
        raw = (logs - self.reg_mean) / self.reg_sd
        jittered = transform(customers, CORE, jitter=True, seed=jitter_seed).to_numpy()
        X = (jittered - self.cl_mean) / self.cl_sd
        gmm_labels = self.gmm.predict(X)
        km_labels = self.km.predict(X)

        rfm = []
        for j, edges in enumerate(self.edges):
            bins = np.searchsorted(edges, logs[:, j], side="right")
            rfm.append(dummies(bins, len(edges) + 1))

        n = len(customers)
        return {"intercept": np.zeros((n, 0)),
                "segments_gmm": dummies(gmm_labels, self.K_gmm),
                "segments_km": dummies(km_labels, self.K_km),
                "rfm_bins": np.hstack(rfm),
                "raw": raw,
                "raw_segments": np.hstack([raw, dummies(gmm_labels, self.K_gmm)])}


def top_share_capture(pred, spend, share=0.10):
    """Share of the total spend made by the 10% of customers with the highest
    prediction. When predictions are tied at the cut-off (segment models only
    predict K different values) the tied customers count proportionally, which
    is the expected value if the ties were broken at random."""
    total = spend.sum()
    if total <= 0:
        return np.nan
    slots = share * len(pred)
    taken = 0.0
    captured = 0.0
    for value in np.unique(pred)[::-1]:           
        group = pred == value
        size = group.sum()
        if taken + size <= slots:
            captured += spend[group].sum()
            taken += size
        else:
            captured += (slots - taken) / size * spend[group].sum()
            break
    return float(captured / total)


def metrics(spend, pred_log):
    y = np.log1p(spend)
    resid = y - pred_log
    constant = np.ptp(pred_log) < 1e-9 * max(1.0, np.abs(pred_log).max())
    if constant:    
        spearman = np.nan
    else:
        spearman = float(stats.spearmanr(pred_log, spend).statistic)
    return {"rmse": float(np.sqrt(np.mean(resid ** 2))),
            "r2": float(1 - np.sum(resid ** 2) / np.sum((y - y.mean()) ** 2)),
            "spearman": spearman,
            "top10_capture": top_share_capture(pred_log, spend)}


def run_fold(customers, spend, train, test, fold, Ks, n_init):
    fm = FoldModels(Ks, n_init).fit(customers.iloc[train])
    X_train = fm.design(customers.iloc[train], jitter_seed=fm.jitter_seed)
    X_test = fm.design(customers.iloc[test], jitter_seed=10000 + fold)
    y_train = np.log1p(spend[train])
    rows = []
    for name in MODELS:
        if X_train[name].shape[1] == 0:
            pred = np.full(len(test), y_train.mean())
        else:
            pred = LinearRegression().fit(X_train[name], y_train).predict(X_test[name])
        row = {"fold": fold, "model": name, "K_gmm": fm.K_gmm, "K_km": fm.K_km,
               "n_train": len(train), "n_test": len(test)}
        row.update(metrics(spend[test], pred))
        rows.append(row)
    return rows


def cross_validate(customers, spend, n_splits=5, n_repeats=5, seed=0, n_jobs=1,
                   Ks=range(1, 11), n_init=3):
    spend = np.asarray(spend, dtype=float)
    cv = RepeatedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=seed)
    folds = enumerate(cv.split(customers))
    results = Parallel(n_jobs=n_jobs)(
        delayed(run_fold)(customers, spend, train, test, i, Ks, n_init)
        for i, (train, test) in folds)
    return pd.DataFrame([row for rows in results for row in rows])


def corrected_comparison(results, metric, a, b):
    """Mean difference a - b over the folds, with the corrected variance of
    Nadeau & Bengio (2003): var = (1/J + n_test/n_train) * s^2."""
    table = results.pivot_table(index="fold", columns="model", values=metric)
    diff = (table[a] - table[b]).to_numpy()
    J = len(diff)
    ratio = results["n_test"].iloc[0] / results["n_train"].iloc[0]
    se = np.sqrt((1 / J + ratio) * diff.var(ddof=1))
    t_crit = stats.t.ppf(0.975, J - 1)
    if se > 0:
        p = float(2 * stats.t.sf(abs(diff.mean() / se), J - 1))
    else:
        p = np.nan
    return {"metric": metric, "a": a, "b": b, "mean_diff": float(diff.mean()),
            "se_corrected": float(se),
            "ci95_low": float(diff.mean() - t_crit * se),
            "ci95_high": float(diff.mean() + t_crit * se),
            "p_two_sided": p}
