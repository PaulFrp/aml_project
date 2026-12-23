# Common style for all figures
import os

import matplotlib as mpl

# Colours, always used in this order
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600",
          "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
INK = "#191919"      # text
INK2 = "#666666"     # secondary text and reference lines
GRID = "#e7e7e7"
AXIS = "#c2c2c2"


def use():
    mpl.rcParams.update({
        "figure.dpi": 110, "savefig.bbox": "tight", "pdf.fonttype": 42,
        "font.size": 9, "axes.titlesize": 9.5, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "text.color": INK,
        "xtick.color": INK2, "ytick.color": INK2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.prop_cycle": mpl.cycler(color=SERIES),
        "lines.linewidth": 1.6, "legend.frameon": False,
    })


def save(fig, path):
    """Save the PDF, plus a PNG preview in data/interim/preview (not in git)."""
    fig.savefig(path)
    os.makedirs("data/interim/preview", exist_ok=True)
    name = os.path.splitext(os.path.basename(path))[0]
    fig.savefig(f"data/interim/preview/{name}.png", dpi=110)
