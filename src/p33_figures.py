"""Draw P33 figures from the saved result CSVs."""
import csv, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from games import wilson
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False})
R = sys.argv[1] if len(sys.argv) > 1 else "../results"
rows = list(csv.DictReader(open(f"{R}/testbed_instances.csv")))
radii = [0.02, 0.05, 0.10]
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
data = [[100 * float(r["PoR"]) for r in rows if float(r["radius"]) == rad] for rad in radii]
bp = ax[0].boxplot(data, showfliers=False, patch_artist=True, widths=0.5)
for b in bp["boxes"]: b.set(facecolor="#cfe2f3", edgecolor="#1f3b73")
for m in bp["medians"]: m.set(color="#1f3b73", linewidth=1.6)
ax[0].plot([1, 2, 3], [np.mean(d) for d in data], "^", color="#e67e22", label="mean")
ax[0].set_xticks([1, 2, 3], ["0.02", "0.05", "0.10"]); ax[0].set_xlabel("Ambiguity radius of the beta factor")
ax[0].set_ylabel("Price of robustness (%)"); ax[0].legend(frameon=False)
specs = [("exc_nom", "Nominal dual allocation", "#e67e22", "o"), ("exc_shap", "Shapley value", "#1f3b73", "s"), ("exc_xR", "Robust dual allocation", "#2e8b57", "^")]
for key, lab, col, mk in specs:
    sh, lo, hi = [], [], []
    for rad in radii:
        rr = [r for r in rows if float(r["radius"]) == rad]
        k = sum(float(r[key]) > 1e-7 for r in rr); a, b = wilson(k, len(rr))
        sh.append(100 * k / len(rr)); lo.append(100 * a); hi.append(100 * b)
    sh = np.array(sh)
    ax[1].errorbar(radii, sh, yerr=[np.maximum(sh - np.array(lo), 0), np.maximum(np.array(hi) - sh, 0)], marker=mk, color=col, capsize=3, label=lab)
ax[1].set_xticks(radii, ["0.02", "0.05", "0.10"]); ax[1].set_xlabel("Ambiguity radius of the beta factor")
ax[1].set_ylabel("Instances outside the robust core (%)"); ax[1].legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{R}/p33_fig1_testbed.pdf"); fig.savefig(f"{R}/p33_fig1_testbed.png", dpi=300)
base = list(csv.DictReader(open(f"{R}/rts_base.csv")))
fig, ax = plt.subplots(figsize=(5.2, 3.6))
for lf, col, ls, mk in (("1.0", "#1f3b73", "-", "o"), ("1.05", "#e67e22", "--", "s")):
    rr = [r for r in base if r["load_factor"] == lf]
    ax.plot([float(r["radius"]) for r in rr], [100 * float(r["PoR"]) for r in rr], ls, marker=mk, color=col, label=f"Load factor {lf}")
ax.set_xticks([0, 0.025, 0.05], ["0", "0.025", "0.05"]); ax.set_xlabel("Ambiguity radius of the beta factor")
ax.set_ylabel("Price of robustness (%)"); ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(f"{R}/p33_fig2_rts96.pdf"); fig.savefig(f"{R}/p33_fig2_rts96.png", dpi=300)
