import json
import time

import pandas as pd
from joblib import Parallel, delayed

from src import fake_test_b as fake_test
from src.features import CORE

N_INIT = 2
B = 199           
B_S = 199         
N_CAL = 100       
N_POW = 39        
B_THR = 99        
DELTAS = [1.0, 2.0, 3.0, 4.0]
PI = 0.3          
PARTS = [1, 2, 3, 4, 5]

TAG = f"ninit{N_INIT}_gmmb"      
SETTINGS = {"n_init": N_INIT}

#test 
# B = 3,
# B_S = 3, 
# N_CAL = 3, 
# N_POW = 3, 
# B_THR = 3, 
# DELTAS = [2.0], 
# and SETTINGS = {"n_init": 1, "Ks": range(1, 3)}

customers = pd.read_parquet("data/interim/customers.parquet")
core = customers[CORE].reset_index(drop=True)
start = time.perf_counter()


def log(message):
    print(f"[{(time.perf_counter() - start) / 60:6.1f} min] {message}", flush=True)


with open(f"tables/p4_settings_{TAG}.json", "w") as f:
    json.dump({"n_init": N_INIT, "fitter": "gmm_b", "B": B, "B_S": B_S, "N_cal": N_CAL,
               "N_pow": N_POW, "B_thr": B_THR, "parts": ",".join(map(str, PARTS))}, f, indent=1)

if 1 in PARTS:
    # Main test, with the silhouette as a secondary statistic
    r = fake_test.mc_test(core, B, seed=4001, silhouette=True, **SETTINGS)
    fakes = r["fakes"]
    fakes.to_csv(f"tables/p4_E_fakes_{TAG}.csv", index=False)

    obs = r["obs"]
    rows = [{"jitter_seed": 0, "T": obs["T"], "K_at_max": obs["K_at_max"],
             "at_cap": obs["at_cap"], "p": r["p"], "sil_max": obs["sil_max"],
             "sil_K": obs["sil_K"], "p_sil": fake_test.p_value(obs["sil_max"], fakes["sil_max"])}]
    # Sensitivity: other jitter seeds of the real data, against the same fakes
    others = Parallel(n_jobs=4)(delayed(fake_test.statistic)(core, s, silhouette=True, **SETTINGS)
                                for s in [1, 2, 3, 4])
    for s, o in zip([1, 2, 3, 4], others):
        rows.append({"jitter_seed": s, "T": o["T"], "K_at_max": o["K_at_max"],
                     "at_cap": o["at_cap"], "p": fake_test.p_value(o["T"], fakes["T"]),
                     "sil_max": o["sil_max"], "sil_K": o["sil_K"],
                     "p_sil": fake_test.p_value(o["sil_max"], fakes["sil_max"])})
    result = pd.DataFrame(rows)
    result["B"] = B
    result["fake_at_cap_share"] = r["fake_at_cap_share"]
    result["calib_err"] = r["calib_err"]
    result.to_csv(f"tables/p4_E_result_{TAG}.csv", index=False)
    log(f"part 1 (E) saved: T = {r['T_obs']:.1f}, p = {r['p']:.4f}")

if 2 in PARTS:
    r = fake_test.mc_test(core, B_S, seed=4002, version="S", **SETTINGS)
    r["fakes"].to_csv(f"tables/p4_S_fakes_{TAG}.csv", index=False)
    pd.DataFrame([{"T": r["T_obs"], "K_at_max": r["K_obs"], "p": r["p"], "B": B_S,
                   "fake_at_cap_share": r["fake_at_cap_share"]}]
                 ).to_csv(f"tables/p4_S_result_{TAG}.csv", index=False)
    log(f"part 2 (S) saved: p = {r['p']:.4f}")
# The "truth" for calibration and power: the copula fitted to the real customers
truth = fake_test.fit_null(core)

if 3 in PARTS:
    calibration = fake_test.warp_speed(truth, N_CAL, seed=4003, **SETTINGS)
    calibration.to_csv(f"tables/p4_calibration_{TAG}.csv", index=False)
    log(f"part 3 calibration saved: rejection rate at 0.05 = {(calibration['p'] <= 0.05).mean():.3f}")

if 4 in PARTS:
    for delta in DELTAS:
        power = fake_test.warp_speed(truth, N_POW, seed=4004 + int(10 * delta),
                                     delta=delta, pi=PI, **SETTINGS)
        power.to_csv(f"tables/p4_power_delta{delta:g}_{TAG}.csv", index=False)
        log(f"part 4 power delta={delta:g} saved: detection rate = {(power['p'] <= 0.05).mean():.3f}")

if 5 in PARTS:
    keep = (customers["max_line_qty"] <= customers["max_line_qty"].quantile(0.95)).to_numpy()
    subset = core[keep].reset_index(drop=True)
    r = fake_test.mc_test(subset, B_THR, seed=4005, **SETTINGS)
    r["fakes"].to_csv(f"tables/p4_wholesale5_fakes_{TAG}.csv", index=False)
    pd.DataFrame([{"n": len(subset), "T": r["T_obs"], "K_at_max": r["K_obs"], "p": r["p"],
                   "B": B_THR, "fake_at_cap_share": r["fake_at_cap_share"]}]
                 ).to_csv(f"tables/p4_wholesale5_result_{TAG}.csv", index=False)
    log(f"part 5 wholesale saved: p = {r['p']:.4f}")
