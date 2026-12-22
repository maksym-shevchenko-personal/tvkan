"""Figure of Section 7: edges of the selected network per formula and seed, TV-KAN / pykan / BIMT-KAN.
python seed_spread_edges.py ROWS.json OUT.png   (ROWS.json = fig_seed_spread_edges_rows.json of the release)"""
import json, statistics as st, sys
import numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
plt.rcParams.update({"font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                     "legend.fontsize": 8, "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titlelocation": "left", "savefig.dpi": 400, "savefig.bbox": "tight"})
rows = json.load(open(sys.argv[1]))
ms = ["TV-KAN", "pykan", "BIMT-KAN"]; fs = list(dict.fromkeys(r["f"] for r in rows))
col = {"TV-KAN": "#1f5fbf", "pykan": "#6B6B6B", "BIMT-KAN": "#6B6B6B"}
fig, axs = plt.subplots(3, 1, figsize=(6.3, 5.4), sharex=True, sharey=True)
for ax, m in zip(axs, ms):
    rr = [r for r in rows if r["m"] == m]; rngs = []
    for i, r in enumerate(rr):
        e = [int(v) for v in r["e"].split(",")]; ok = [c == "1" for c in r["ok"]]
        rngs.append(max(e) - min(e))
        ax.vlines(i, min(e), max(e), color="#B0B0B0", lw=0.8, zorder=1)
        for x, y, o in zip(i + (np.arange(10) - 4.5) * 0.06, e, ok):
            ax.scatter(x, y, s=8, facecolor=col[m] if o else "white", edgecolor=col[m], lw=0.6, zorder=2)
    ax.set_title(f"{m}: edge-count range across seeds, median {st.median(rngs):g}", color=col[m] if m == "TV-KAN" else "black")
    ax.set_ylim(0, 60); ax.set_yticks([0, 20, 40, 60]); ax.yaxis.grid(True, color="#E6E6E6", lw=0.5, zorder=0); ax.set_axisbelow(True); ax.set_ylabel("edges"); ax.margins(x=0.02)
axs[-1].set_xticks(range(len(fs))); axs[-1].set_xticklabels(fs, rotation=40, ha="right")
axs[0].legend(handles=[Line2D([], [], marker="o", ls="", mfc="#6B6B6B", mec="#6B6B6B", ms=4, label="solved"),
                       Line2D([], [], marker="o", ls="", mfc="white", mec="#6B6B6B", ms=4, label="not solved")],
              loc="upper right", ncol=2)
fig.tight_layout(); fig.savefig(sys.argv[2])
