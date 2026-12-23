# Phase 1 figures: the marginals (raw and log scale) and the BIC curves.
# Run from the project root:  python -m scripts.p1_figures
import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import FuncFormatter, MaxNLocator

from src import plotstyle as ps
from src.preprocess import INTEGER_COLUMNS, transform

ps.use()
customers = pd.read_parquet("data/interim/customers.parquet")


def in_thousands(v, _):
    return f"{v / 1000:g}k" if v else "0"


# ---------- Figure 1: marginals ----------
columns = ["recency", "frequency", "monetary", "variety", "mean_gap", "return_rate", "return_count"]
units = {"recency": "days", "frequency": "invoices", "monetary": "GBP", "variety": "products",
         "mean_gap": "days (F>=2)", "return_rate": "share of value", "return_count": "invoices"}

fig, axes = plt.subplots(2, len(columns), figsize=(14, 4.2))
for j, col in enumerate(columns):
    x = customers[col].dropna()

    # Top row: raw scale
    ax = axes[0, j]
    ax.hist(x, bins=60, color=ps.SERIES[0], edgecolor="white", linewidth=0.3)
    ax.set_title(f"{col}\n({units[col]})")
    ax.xaxis.set_major_locator(MaxNLocator(3))
    if x.max() >= 10000:
        ax.xaxis.set_major_formatter(FuncFormatter(in_thousands))
    # Write the share of the most common value when it is large (ties)
    top = x.value_counts(normalize=True)
    if top.iloc[0] > 0.05:
        ax.text(0.97, 0.92, f"{top.iloc[0]:.0%} at {top.index[0]:g}", transform=ax.transAxes,
                ha="right", va="top", fontsize=7.5, color=ps.INK)

    # Bottom row: modelling scale, with and without jitter
    ax = axes[1, j]
    subset = customers.loc[x.index]
    z = transform(subset, [col]).iloc[:, 0]
    ax.hist(z, bins=60, color=ps.SERIES[0], edgecolor="white", linewidth=0.3, label="raw")
    if col in INTEGER_COLUMNS:
        zj = transform(subset, [col], jitter=True, seed=0).iloc[:, 0]
        ax.hist(zj, bins=60, histtype="step", color=ps.SERIES[1], linewidth=1.2, label="dequantised")
        if col == "frequency":
            ax.legend(loc="upper right")
    ax.set_xlabel(z.name, fontsize=7.5)

axes[0, 0].set_ylabel("customers (raw scale)")
axes[1, 0].set_ylabel("customers (model scale)")
fig.tight_layout()
ps.save(fig, "figures/p1_marginals.pdf")


# ---------- Figure 2: BIC curves ----------
res = pd.read_csv("tables/p1_collapse_all.csv")
keys = ["set", "mode", "reg_covar", "seed"]
res["dbic"] = res["bic"] - res.groupby(keys)["bic"].transform("first")    # BIC(K) - BIC(1)

titles = {"core": "core: recency, frequency, monetary",
          "ext_rate": "wider set, returns as value rate",
          "ext_count": "wider set, returns as invoice count"}
curves = [  # (mode, reg_covar, colour, line style, label)
    ("jitter", 1e-3, ps.SERIES[0], "-", "dequantised, reg_covar=1e-3 (5 seeds)"),
    ("raw", 1e-6, ps.SERIES[1], "--", "raw counts, reg_covar=1e-6"),
    ("raw", 1e-2, ps.SERIES[6], "--", "raw counts, reg_covar=1e-2"),
]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, set_name in zip(axes, titles):
    for mode, reg, colour, style, label in curves:
        d = res[(res["set"] == set_name) & (res["mode"] == mode) & (res["reg_covar"] == reg)]
        for i, (_, g) in enumerate(d.groupby("seed")):
            ax.plot(g["K"], g["dbic"], color=colour, ls=style, lw=1.1 if mode == "jitter" else 1.6,
                    label=label if i == 0 else None)
        # Mark the fits where a component collapsed
        c = d[d["n_collapsed"] > 0]
        show_label = set_name == "core" and mode == "raw" and reg == 1e-6
        ax.scatter(c["K"], c["dbic"], marker="x", s=20, color=ps.INK, zorder=5, linewidths=1.1,
                   label="a component collapsed on ties" if show_label else None)
    ax.set_title(titles[set_name])
    ax.set_xlabel("K (full-covariance GMM)")
    ax.set_xticks(range(1, 11))
    ax.yaxis.set_major_formatter(FuncFormatter(in_thousands))
axes[0].set_ylabel("BIC(K) - BIC(1)   (lower is better)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.08, 1, 1))
ps.save(fig, "figures/p1_bic_ties.pdf")

# Medians quoted in notes/phase1.md
medians = res.groupby(["set", "mode", "reg_covar", "K"])["dbic"].median().round(0)
medians.unstack(["set", "mode", "reg_covar"]).to_csv("tables/p1_dbic_median_by_K.csv")
print("saved")
