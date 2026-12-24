import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN, KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score


def kmeans_scan(X, Ks=range(1, 11), n_init=10, seed=0):
    """k-means for each K: inertia, share of variance explained and silhouette."""
    total = ((X - X.mean(axis=0)) ** 2).sum()
    rows = []
    models = {}
    for K in Ks:
        km = KMeans(K, n_init=n_init, random_state=seed + K).fit(X)
        if K >= 2:
            sil = silhouette_score(X, km.labels_)
        else:
            sil = np.nan
        rows.append({"K": K, "inertia": km.inertia_, "r2": 1 - km.inertia_ / total,
                     "silhouette": sil})
        models[K] = km
    return models, pd.DataFrame(rows)


def best_silhouette(X, Ks=range(2, 11)):
    """Highest k-means silhouette over K, and the K where it is reached."""
    _, table = kmeans_scan(X, Ks, n_init=10, seed=0)
    best = table["silhouette"].idxmax()
    return float(table.loc[best, "silhouette"]), int(table.loc[best, "K"])


def hdbscan_scan(X, min_cluster_sizes=(25, 50, 100, 200), allow_single=(False, True)):
    """HDBSCAN for several minimum cluster sizes (min_samples = min_cluster_size).
    With allow_single_cluster=False (sklearn default) HDBSCAN can never answer
    "one group", so we report both settings."""
    rows = []
    labels = {}
    for mcs in min_cluster_sizes:
        for single in allow_single:
            h = HDBSCAN(min_cluster_size=mcs, allow_single_cluster=single, copy=True).fit(X)
            lab = h.labels_
            sizes = pd.Series(lab[lab >= 0]).value_counts().tolist()
            rows.append({"min_cluster_size": mcs, "min_samples": mcs,
                         "allow_single_cluster": single,
                         "n_clusters": int(lab.max() + 1),
                         "noise_share": float((lab < 0).mean()),  
                         "cluster_sizes": sizes})
            labels[(mcs, single)] = lab
    return labels, pd.DataFrame(rows)


def bootstrap_ari(X, make_model, B=50, seed=0):
    """Stability: fit the model on B bootstrap samples, label all customers
    with each fitted model, and compare with the full-data labels (ARI)."""
    rng = np.random.default_rng(seed)
    reference = make_model().fit(X).predict(X)
    aris = []
    for _ in range(B):
        idx = rng.integers(0, len(X), len(X))
        labels = make_model().fit(X[idx]).predict(X)
        aris.append(adjusted_rand_score(reference, labels))
    return np.array(aris)


def subsample_ari_hdbscan(X, params, B=50, frac=0.8, seed=0):
    """Same idea for HDBSCAN, which cannot label new points: we take 80%
    subsamples without replacement and compare on those points only.
    Noise (label -1) counts as one more group."""
    rng = np.random.default_rng(seed)
    reference = HDBSCAN(**params, copy=True).fit(X).labels_
    aris = []
    for _ in range(B):
        idx = rng.choice(len(X), int(frac * len(X)), replace=False)
        labels = HDBSCAN(**params, copy=True).fit(X[idx]).labels_
        aris.append(adjusted_rand_score(reference[idx], labels))
    return np.array(aris)


def agreement(labelings):
    """ARI between every pair of labelings (dict name -> labels)."""
    names = list(labelings)
    table = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    for a in names:
        for b in names:
            if a != b:
                table.loc[a, b] = adjusted_rand_score(labelings[a], labelings[b])
    return table


def ambiguity(resp, thresholds=(0.5, 0.6, 0.8, 0.9)):
    """How clearly customers belong to one component: share of customers whose
    largest responsibility is below each threshold, and the mean entropy
    (divided by log K so that it is between 0 and 1)."""
    largest = resp.max(axis=1)
    K = resp.shape[1]
    out = {}
    for t in thresholds:
        out[f"share_maxresp_below_{t}"] = float((largest < t).mean())
    if K > 1:
        entropy = -(resp * np.log(np.clip(resp, 1e-300, 1))).sum(axis=1) / np.log(K)
    else:
        entropy = np.zeros(len(resp))
    out["mean_norm_entropy"] = float(entropy.mean())
    return out
