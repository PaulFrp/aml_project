import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from src import fake_test_b as fake_test
from src.features import CORE
from src.gmm import fit_path
from src.preprocess import prepare

SETTINGS = {"n_init5": 5, "n_init3": 3, "n_init2": 2}
N_FAKE = 6

#test
# keep one entry in SETTINGS,
# N_FAKE = 1


def early_stop_K(bic, patience=3):
    """K at which we would stop if we stopped after 3 increases of BIC in a row."""
    best = bic[0]
    rises = 0
    for K, value in enumerate(bic[1:], start=2):
        if value < best:
            best = value
            rises = 0
        else:
            rises += 1
            if rises == patience:
                return K
    return len(bic)


def time_one_path(source, idx, setting, data, jitter_seed):
    n_init = SETTINGS[setting]
    X = prepare(data, CORE, jitter_seed)
    start = time.perf_counter()
    _, table = fit_path(X, range(1, 11), n_init=n_init, seed=0)
    seconds = time.perf_counter() - start

    stop = early_stop_K(table["bic"].to_numpy())
    row = {"source": source, "idx": idx, "setting": setting, "seconds": seconds,
           "seconds_K_le_stop": float(table["seconds"][table["K"] <= stop].sum()),
           "n_iter_total": int(table["n_iter"].sum())}
    if source == "real":        # T is only kept for the real data
        gain = table["bic"].iloc[0] - table["bic"].to_numpy()
        row["early_stop_K"] = stop
        row["T"] = float(gain.max())
        row["K_at_max"] = int(table["K"][np.argmax(gain)])
        row["T_early"] = float(gain[:stop].max())
    return row


customers = pd.read_parquet("data/interim/customers.parquet")
core = customers[CORE].reset_index(drop=True)

start = time.perf_counter()
copula_E = fake_test.fit_null(core)
time_E = time.perf_counter() - start
start = time.perf_counter()
fake_test.fit_null(core, version="S")
time_S = time.perf_counter() - start


# throwaway fakes
fakes = [copula_E.sample(np.random.default_rng([777, i])) for i in range(N_FAKE)]

jobs = []
for setting in SETTINGS:
    jobs.append(delayed(time_one_path)("real", 0, setting, core, 0))
for i in range(N_FAKE):
    for setting in SETTINGS:
        jobs.append(delayed(time_one_path)("fake", i, setting, fakes[i], 1000 + i))
out = pd.DataFrame(Parallel(n_jobs=12)(jobs))
out.to_csv("tables/p4_timing_b.csv", index=False)

print(f"copula fit: E {time_E:.1f} s (calibration iterations {len(copula_E.calib_)}, "
      f"final max |rho error| {copula_E.calib_[-1]:.4f}); S {time_S:.1f} s")
print(out.groupby(["source", "setting"])[["seconds", "seconds_K_le_stop", "n_iter_total"]]
      .agg(["mean", "max"]).round(1).to_string())
print(out[out["source"] == "real"][["setting", "T", "K_at_max", "early_stop_K", "T_early"]]
      .to_string(index=False))
