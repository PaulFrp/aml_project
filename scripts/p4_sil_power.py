import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from src import fake_test
from src.clustering import best_silhouette
from src.features import CORE
from src.preprocess import prepare

DELTAS = [1.0, 2.0, 3.0, 4.0]
PI = 0.3
N_POW = 39

#test
# N_POW = 2, 
# DELTAS = [1.0]

def one_dataset(truth, delta, i):
    seed = 4004 + int(10 * delta)          
    rng = np.random.default_rng([seed, i])
    z, _ = truth.planted_latent(truth.n, rng, delta, PI)
    data = truth.sample(rng, z=z)
    jitter_obs = int(rng.integers(2**31))
    fake = fake_test.fit_null(data).sample(rng)
    jitter_fake = int(rng.integers(2**31))

    sil_obs, K_obs = best_silhouette(prepare(data, CORE, jitter_obs))
    sil_star, K_star = best_silhouette(prepare(fake, CORE, jitter_fake))
    return {"delta": delta, "i": i, "sil_obs": sil_obs, "K_obs": K_obs,
            "sil_star": sil_star, "K_star": K_star}


customers = pd.read_parquet("data/interim/customers.parquet")
core = customers[CORE].reset_index(drop=True)
truth = fake_test.fit_null(core)

rows = Parallel(n_jobs=-1)(delayed(one_dataset)(truth, delta, i)
                           for delta in DELTAS for i in range(N_POW))
df = pd.DataFrame(rows)

# p-value of each dataset against the fakes of the same delta
df["p"] = np.nan
for delta in DELTAS:
    rows_delta = df["delta"] == delta
    fakes = df.loc[rows_delta, "sil_star"]
    df.loc[rows_delta, "p"] = [fake_test.p_value(s, fakes) for s in df.loc[rows_delta, "sil_obs"]]
df.to_csv("tables/p4_sil_power.csv", index=False)

summary = df.groupby("delta").agg(
    detected=("p", lambda p: int((p <= 0.05).sum())),
    N=("p", "size"),
    sil_obs_med=("sil_obs", "median"),
    sil_star_med=("sil_star", "median"),
    K_obs_mode=("K_obs", lambda k: int(k.mode().iloc[0])),
)
summary.to_csv("tables/p4_sil_power_summary.csv")
print(summary.round(3).to_string())
