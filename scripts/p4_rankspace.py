import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from scipy import stats

from src import fake_test
from src import plotstyle as ps
from src.features import CORE

PAIRS = [("recency", "frequency"), ("recency", "monetary"), ("frequency", "monetary")]
N_BINS = 10
B = 199
EDGES = np.linspace(0, 1, N_BINS + 1)


def grid_counts(df):
    """For each pair: (counts of one-order customers, counts of the others) on the rank grid."""
    ranks = {c: stats.rankdata(df[c].to_numpy()) / (len(df) + 1) for c in CORE}
    one_order = df["frequency"].to_numpy() == 1
    counts = {}
    for a, b in PAIRS:
        ones = np.histogram2d(ranks[a][one_order], ranks[b][one_order], bins=[EDGES, EDGES])[0]
        rest = np.histogram2d(ranks[a][~one_order], ranks[b][~one_order], bins=[EDGES, EDGES])[0]
        counts[(a, b)] = (ones, rest)
    return counts


customers = pd.read_parquet("data/interim/customers.parquet")
core = customers[CORE].reset_index(drop=True)
copula = fake_test.fit_null(core)
real = grid_counts(core)
fakes = [grid_counts(copula.sample(np.random.default_rng([4001, b]))) for b in range(B)]

rows = []
diffs = {}
for pair in PAIRS:
    fake_ones = np.mean([f[pair][0] for f in fakes], axis=0)
    fake_rest = np.mean([f[pair][1] for f in fakes], axis=0)
    diff_ones = real[pair][0] - fake_ones
    diff_rest = real[pair][1] - fake_rest
    diffs[pair] = diff_ones + diff_rest
    # how far a single fake is from the average fake, for scale
    reference = np.mean([np.abs(f[pair][0] + f[pair][1] - fake_ones - fake_rest).sum()
                         for f in fakes])
    l1_ones = np.abs(diff_ones).sum()
    l1_rest = np.abs(diff_rest).sum()
    rows.append({"pair": f"{pair[0][0].upper()}-{pair[1][0].upper()}",
                 "L1_diff": np.abs(diffs[pair]).sum(),
                 "L1_one_order": l1_ones,
                 "L1_repeat": l1_rest,
                 "share_one_order": l1_ones / (l1_ones + l1_rest),
                 "L1_fake_vs_fakeavg_mean": reference,
                 "spearman_real": stats.spearmanr(core[pair[0]], core[pair[1]]).statistic})
table = pd.DataFrame(rows)
table.to_csv("tables/p4_rankspace.csv", index=False)
print(table.round(3).to_string(index=False))

# Figure: one heat map of (real - average fake) per pair
ps.use()
cmap = LinearSegmentedColormap.from_list("div", [ps.SERIES[0], "#f2f2f2", ps.SERIES[1]])
vmax = max(np.abs(d).max() for d in diffs.values())
fig, axes = plt.subplots(1, 3, figsize=(11, 3.9), constrained_layout=True)
for ax, pair, row in zip(axes, PAIRS, rows):
    im = ax.imshow(diffs[pair].T, origin="lower", extent=[0, 1, 0, 1], cmap=cmap,
                   vmin=-vmax, vmax=vmax, interpolation="nearest")
    ax.set_xlabel(f"rank of {pair[0]} (0-1)")
    ax.set_ylabel(f"rank of {pair[1]} (0-1)")
    ax.set_title(f"{row['pair']}:  one-order customers {100 * row['share_one_order']:.0f}% of |diff|",
                 fontsize=9.5)
    ax.grid(False)
colorbar = fig.colorbar(im, ax=axes, shrink=0.85)
colorbar.set_label("real - average fake (customers per cell)")
fig.suptitle("Exploratory: real customers minus average (E) fake, 10 x 10 rank grid "
             f"(n = 4,239; {B} fakes)", fontsize=10.5)
ps.save(fig, "figures/p4_rankspace.pdf")
print("saved")
