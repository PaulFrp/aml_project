import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from src import plotstyle as ps

TAG = "ninit2_tau0.01"      
DELTAS = [1.0, 2.0, 3.0, 4.0]

fakes = pd.read_csv(f"tables/p4_E_fakes_{TAG}.csv")
result = pd.read_csv(f"tables/p4_E_result_{TAG}.csv")
seed0 = result[result["jitter_seed"] == 0].iloc[0]       
other_seeds = result[result["jitter_seed"] != 0]         


def draw_null_histogram(ax, who):
    """Histogram of T on the fakes, real T for seed 0 as a line, seeds 1-4 as short ticks."""
    low = min(fakes["T"].min(), result["T"].min())
    high = max(fakes["T"].max(), result["T"].max())
    margin = 0.02 * (high - low)
    bins = np.linspace(low - margin, high + margin, 31)
    ax.hist(fakes["T"], bins=bins, color=ps.SERIES[0], alpha=0.85, edgecolor="white",
            linewidth=0.6, label=f"fake customers, version E (B = {len(fakes)})")
    ax.axvline(seed0["T"], color=ps.SERIES[1], lw=2,
               label=f"{who}, jitter seed 0: T = {seed0['T']:,.0f}, p = {seed0['p']:.3f}")
    ymax = ax.get_ylim()[1]
    for T in other_seeds["T"]:
        ax.plot([T, T], [0, 0.3 * ymax], color=ps.SERIES[1], lw=1.4, ls=(0, (4, 2)), zorder=3)
    ax.plot([], [], color=ps.SERIES[1], lw=1.2, ls="--", label=f"{who}, jitter seeds 1-4")
    ax.set_xlabel("T = max over K of [BIC(1) - BIC(K)],  K = 1..10")
    ax.set_ylabel("number of fake datasets")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), frameon=False)


ps.use()

# Figure 1: the histogram alone
fig, ax = plt.subplots(figsize=(6.4, 3.6))
draw_null_histogram(ax, "real data")
ax.set_title("Real customers against Gaussian-copula fakes (same marginals, rank correlations)")
fig.tight_layout()
ps.save(fig, "figures/p4_E_null.pdf")

# Rejection rates: delta = 0 is the calibration, the others are the power runs
runs = [(0.0, pd.read_csv(f"tables/p4_calibration_{TAG}.csv"))]
for delta in DELTAS:
    runs.append((delta, pd.read_csv(f"tables/p4_power_delta{delta:g}_{TAG}.csv")))

rows = []
for delta, df in runs:
    k = int((df["p"] <= 0.05).sum())
    n = len(df)
    ci = stats.binomtest(k, n).proportion_ci(method="exact")    
    rows.append({"delta": delta, "rate": k / n, "low": ci.low, "high": ci.high, "N": n})
power = pd.DataFrame(rows)

# Figure 2: histogram and rejection rates side by side
fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 3.9), gridspec_kw={"width_ratios": [1.35, 1]})
draw_null_histogram(ax, "real customers")
ax.set_title("(a) Real customers against Gaussian-copula fakes")

bx.fill_between(power["delta"], power["low"], power["high"], color=ps.SERIES[0],
                alpha=0.18, linewidth=0)
bx.plot(power["delta"], power["rate"], color=ps.SERIES[0], marker="o", ms=5)
for _, r in power.iterrows():
    bx.annotate(f"{r['rate']:.2f}", (r["delta"], r["rate"]), xytext=(0, 7),
                textcoords="offset points", ha="center", fontsize=8, color=ps.INK2)
bx.axhline(0.05, color=ps.INK2, lw=0.8, ls=":")
bx.annotate("nominal level 0.05", (4.0, 0.05), xytext=(0, 4), textcoords="offset points",
            ha="right", fontsize=8, color=ps.INK2)
bx.set_xlabel("separation Δ (Mahalanobis), group share π = 0.3")
bx.set_ylabel("share of datasets with p ≤ 0.05")
bx.set_title("(b) Calibration (Δ = 0, N = 100) and power (N = 39 each)")
bx.set_xticks([0, 1, 2, 3, 4])
bx.set_ylim(-0.03, 1.08)
fig.text(0.99, 0.01, "Warp-speed Monte Carlo (one fake per dataset); 95% Clopper-Pearson band.",
         ha="right", fontsize=7.5, color=ps.INK2)
fig.tight_layout()
ps.save(fig, "figures/p4_test.pdf")
print("saved")
