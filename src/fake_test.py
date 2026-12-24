import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src.clustering import best_silhouette
from src.copula import GaussianCopula
from src.features import CORE
from src.gmm import fit_path    
from src.preprocess import prepare


def statistic(data, jitter_seed, Ks=range(1, 11), n_init=5, silhouette=False):
    """T for one dataset, the K where the maximum is reached, and optionally the
    highest k-means silhouette (secondary statistic)."""
    X = prepare(data[CORE], CORE, jitter_seed)
    _, table = fit_path(X, Ks, n_init=n_init, seed=0)
    gain = table["bic"].iloc[0] - table["bic"].to_numpy()   
    K = int(table["K"].iloc[np.argmax(gain)])
    result = {"T": float(gain.max()), "K_at_max": K, "at_cap": K == max(Ks),
              "seconds": float(table["seconds"].sum())}
    if silhouette:
        result["sil_max"], result["sil_K"] = best_silhouette(X)
    return result


def p_value(T, fake_T):
    fake_T = np.asarray(fake_T)
    return (1 + np.sum(fake_T >= T)) / (len(fake_T) + 1)


def fit_null(data, version="E"):
    """The Gaussian copula fitted to a dataset: the null model of 'no groups'."""
    return GaussianCopula(version).fit(data[CORE].reset_index(drop=True))


def one_fake(copula, b, seed, **settings):
    rng = np.random.default_rng([seed, b])
    fake = copula.sample(rng)
    result = statistic(fake, int(rng.integers(2**31)), **settings)
    result["b"] = b
    return result


def mc_test(data, B, seed, version="E", obs_jitter_seed=0, n_jobs=-1, **settings):
    """Full test of one dataset: its T, B fakes from its own copula, the p-value.
    `settings` (Ks, n_init, silhouette) are passed to statistic()."""
    observed = statistic(data, obs_jitter_seed, **settings)
    copula = fit_null(data, version)
    fakes = Parallel(n_jobs=n_jobs)(
        delayed(one_fake)(copula, b, seed, **settings) for b in range(B))
    fakes = pd.DataFrame(fakes)
    return {"T_obs": observed["T"], "K_obs": observed["K_at_max"],
            "obs_at_cap": observed["at_cap"], "p": p_value(observed["T"], fakes["T"]),
            "B": B, "obs": observed, "fakes": fakes,
            "fake_at_cap_share": float(fakes["at_cap"].mean()),
            "calib_err": copula.calib_[-1] if copula.calib_ else np.nan}


def one_warp_dataset(truth, i, seed, delta, pi, **settings):
    """One simulated dataset (with planted groups if delta > 0), its T, and the T
    of ONE fake from a copula refitted to it. The random numbers are drawn in
    this order: dataset, its jitter seed, the fake, the fake's jitter seed."""
    rng = np.random.default_rng([seed, i])
    if delta > 0:
        z, _ = truth.planted_latent(truth.n, rng, delta, pi)
        data = truth.sample(rng, z=z)
    else:
        data = truth.sample(rng)
    observed = statistic(data, int(rng.integers(2**31)), **settings)
    fake = fit_null(data).sample(rng)
    star = statistic(fake, int(rng.integers(2**31)), **settings)
    return {"i": i, "delta": delta, "pi": pi,
            "T_obs": observed["T"], "K_obs": observed["K_at_max"], "obs_at_cap": observed["at_cap"],
            "T_star": star["T"], "K_star": star["K_at_max"], "star_at_cap": star["at_cap"]}


def warp_speed(truth, N, seed, delta=0.0, pi=0.0, n_jobs=-1, **settings):
    """Calibration (delta = 0) or power (delta > 0) with the warp-speed bootstrap
    (Giacomini, Politis & White, 2013; D29): each of the N datasets gets only one
    fake, and the N fake T* together are the reference distribution:
        p_i = (1 + #{j : T*_j >= T_i}) / (N + 1).
    This is an approximation: it assumes the null is about the same for all datasets."""
    rows = Parallel(n_jobs=n_jobs)(
        delayed(one_warp_dataset)(truth, i, seed, delta, pi, **settings) for i in range(N))
    df = pd.DataFrame(rows)
    df["p"] = [p_value(t, df["T_star"]) for t in df["T_obs"]]
    return df
