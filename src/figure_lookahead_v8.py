"""Fig. 3 of the paper (lookahead_mechanism.png): diagnostics of the rollout on the 360 secondary scenarios.

Panel a: for every decision epoch at which the rollout (16 paths) departed from the RR-ILS allocation, the gain it
estimated against the gain measured on 256 independent paths; blue = kept by the selective rule (t >= 1.645).
Panel b: mean estimated and measured gain per departure, with +-1 standard error of the measured gain.
Data: results/raw/v8diag_*_diag.csv (2147 epochs). Usage: python figure_lookahead_v8.py
"""
import os, glob
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

OUT = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"))
BLUE = "#1f4e9c"
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})

D = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/raw/v8diag_*_diag.csv"))])
D["real"] = D.qref_rr - D.qref_ch            # gain measured on 256 independent paths
D["est"] = D.q16_rr - D.q16_ch               # gain estimated with the 16 decision paths
dv = D[D.chosen != 0]                        # departures from the RR-ILS allocation
kept = dv[dv.t16 >= 1.645]; rej = dv[dv.t16 < 1.645]
print(f"epochs {len(D)}, departures {len(dv)}, kept {len(kept)}, rejected {len(rej)}")

fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.0), gridspec_kw=dict(width_ratios=[1.25, 1]))
ax = axs[0]; lo, hi = -13.5, 33.5
ax.scatter(rej.est, rej.real, s=5, color="0.6", alpha=0.5, lw=0, label="rejected (t < 1.645)")
ax.scatter(kept.est, kept.real, s=6, color=BLUE, alpha=0.7, lw=0, label="kept (t ≥ 1.645)")
ax.plot([-2, hi], [-2, hi], ls="--", color="0.3", lw=0.8); ax.axhline(0, color="0.3", lw=0.6)
ax.set_xlim(-2, hi); ax.set_ylim(lo, hi)
ax.set_xlabel("Gain estimated with 16 paths"); ax.set_ylabel("Gain on 256 independent paths")
ax.text(19, 23, "y = x", ha="right", va="bottom", fontsize=7, color="0.3")
ax.legend(loc="upper left", frameon=False, fontsize=7, markerscale=2)
ax.text(-0.18, 1.02, "a", transform=ax.transAxes, fontweight="bold", fontsize=9)
ax = axs[1]
groups = [("all\ndepartures", dv), ("kept by\nselective rule", kept), ("rejected", rej)]
x = np.arange(len(groups)); w = 0.36
ax.bar(x - w / 2, [g.est.mean() for _, g in groups], w, color="0.75", label="estimated (16 paths)")
ax.bar(x + w / 2, [g.real.mean() for _, g in groups], w, color=BLUE,
       yerr=[g.real.std(ddof=1) / np.sqrt(len(g)) for _, g in groups], capsize=2, label="measured (256 paths)")
for i, (_, g) in enumerate(groups):
    ax.text(i, -0.4, f"n={len(g)}", ha="center", va="top", fontsize=7, color="0.4")
ax.set_xticks(x); ax.set_xticklabels([n for n, _ in groups], fontsize=7)
ax.set_ylabel("Mean gain per departure"); ax.set_ylim(-1.3, 8.2); ax.axhline(0, color="0.3", lw=0.6)
ax.legend(loc="upper left", frameon=False, fontsize=7)
ax.text(-0.18, 1.02, "b", transform=ax.transAxes, fontweight="bold", fontsize=9)
fig.tight_layout()
fig.savefig(os.environ.get("LOOKAHEAD_OUT", f"{OUT}/figures/lookahead_mechanism.png"), dpi=400)
