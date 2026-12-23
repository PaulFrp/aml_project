# Phase 2 figures.
#  p2_no_clusters.pdf: (a) k-means R^2 against K on one Gaussian;
#                      (b, c) K chosen by BIC against n for one population, with
#                      the prediction argmin_K [2 n D_K + m_K log n].
#  p2_dk.pdf (appendix): D_K against K.
# Run from the project root:  python -m scripts.p2_figures
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src import plotstyle as ps

ps.use()
COLOURS = {"gaussian": ps.SERIES[0], "student": ps.SERIES[1], "lognormal": ps.SERIES[2]}
LABELS = {"gaussian": "Gaussian", "student": "Student, ν = 4", "lognormal": "lognormal"}

one_d = pd.read_csv("tables/p2_kmeans_1d.csv", index_col=0)
reps_3d = pd.read_csv("tables/p2_kmeans_dd_reps.csv")
summary = pd.read_csv("tables/p2_bic_sim_summary.csv")
prediction = pd.read_csv("tables/p2_dk_prediction.csv")
# The simulation only goes up to n = 10,000 (n = 30,000 was dropped)
prediction = prediction[prediction["n"] <= 10000]

fig, axes = plt.subplots(1, 3, figsize=(12, 3.6))

# (a) k-means on one Gaussian
ax = axes[0]
ax.plot(one_d.index, one_d["lloyd_max"], color=ps.SERIES[0], label="1-D Gaussian, exact optimum")
ax.scatter(one_d.index, one_d["mean"], s=14, color=ps.SERIES[0], zorder=3)
real = reps_3d[reps_3d["cov"] == "real core correlation, d=3"].groupby("K")["r2"].mean()
ax.plot(real.index, real.values, color=ps.SERIES[6], marker="o", ms=4,
        label="3-D Gaussian, real correlation\n(simulated, n = 4,239)")
ax.axhline(2 / np.pi, color=ps.INK2, lw=0.8, ls=":")
ax.annotate("2/π ≈ 0.637", (8, 2 / np.pi), xytext=(0, -11), textcoords="offset points",
            ha="right", fontsize=8, color=ps.INK2)
ax.set_xlabel("K (k-means)")
ax.set_ylabel("share of variance explained")
ax.set_title("(a) k-means on one Gaussian")
ax.set_ylim(0, 1)
ax.legend(loc="lower right")

# (b, c) K chosen by BIC: median and interquartile band, prediction as a dashed step
bic = summary[(summary["criterion"] == "bic") & (summary["K_max"] == 15)]
for ax, d, letter in [(axes[1], 2, "b"), (axes[2], 3, "c")]:
    for kind, colour in COLOURS.items():
        q = bic[(bic["kind"] == kind) & (bic["d"] == d)].sort_values("n")
        ax.fill_between(q["n"], q["q25"], q["q75"], color=colour, alpha=0.18, linewidth=0)
        ax.plot(q["n"], q["median"], color=colour, marker="o", ms=4, label=LABELS[kind])
        p = prediction[(prediction["kind"] == kind) & (prediction["d"] == d)
                       & (prediction["which"] == "D_corr")].sort_values("n")
        ax.step(p["n"], p["K_pred"], where="post", color=colour, ls="--", lw=1.1)
    ax.axhline(15, color=ps.INK2, lw=0.8, ls=":")
    ax.set_xscale("log")
    ax.set_xlabel("n (log scale)")
    ax.set_title(f"({letter}) K chosen by BIC, one population, d = {d}")
    ax.set_ylim(0, 16)
axes[1].set_ylabel("K selected (median, IQR band)")

handles, labels = axes[1].get_legend_handles_labels()
handles.append(plt.Line2D([], [], color=ps.INK2, ls="--", lw=1.1))
labels.append("prediction argmin 2nD_K + m_K log n")
handles.append(plt.Line2D([], [], color=ps.INK2, ls=":", lw=0.8))
labels.append("cap K = 15")
axes[2].legend(handles, labels, loc="upper left", bbox_to_anchor=(0, 0.93))
fig.tight_layout()
ps.save(fig, "figures/p2_no_clusters.pdf")

# Appendix: D_K against K (log scale, values below 1e-5 shown at 1e-5)
dk = pd.read_csv("tables/p2_dk.csv")
fig, axes = plt.subplots(1, 2, figsize=(8, 3.2), sharey=True)
for ax, d in zip(axes, [2, 3]):
    for kind, colour in COLOURS.items():
        q = dk[(dk["kind"] == kind) & (dk["d"] == d)]
        ax.plot(q["K"], q["D_corr"].clip(lower=1e-5), color=colour, marker="o", ms=3,
                label=LABELS[kind])
    ax.set_yscale("log")
    ax.set_xlabel("K")
    ax.set_title(f"D_K = min KL(g || K-mixture), d = {d}")
axes[0].set_ylabel("D_K (nats, floored at 1e-5)")
axes[0].legend()
fig.tight_layout()
ps.save(fig, "figures/p2_dk.pdf")
print("saved")
