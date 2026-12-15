"""Forest plot of the structural-robustness experiment (tables/v13_robustness.csv)."""
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
OUT = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"))
T = pd.read_csv(f"{OUT}/tables/v13_robustness.csv")
order = [("base", "iid"), ("spot", "iid"), ("weather", "iid"), ("ellip", "iid"), ("dur", "iid"),
         ("base", "corr"), ("spot", "corr"), ("weather", "corr"), ("ellip", "corr"), ("dur", "corr"), ("base", "real"), ("rweather", "real")]
order = [o for o in order if ((T.struct == o[0]) & (T.land == o[1])).any()]
sname = {"base": "original", "spot": "spotting", "weather": "changing weather", "ellip": "elliptical spread", "dur": "duration and travel delay", "rweather": "Dogrib 2001 weather"}
lname = {"iid": "synthetic", "corr": "correlated", "real": "real (Cell2Fire)"}
labels = [f"{sname[s]} / {lname[l]}" for s, l in order]
panels = [("MG-Greedy@12", "MG-Greedy vs RR-ILS\n(12 resources)"), ("DE@12", "DE vs RR-ILS\n(12 resources)"),
          ("Rollout@6", "Rollout vs RR-ILS\n(6 resources)"), ("Rollout-SS@6", "Rollout-SS vs RR-ILS\n(6 resources)")]
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 4, figsize=(7.2, 0.2 * len(order) + 1.0), sharey=True)
y = np.arange(len(order))[::-1]
for ax, (a, title) in zip(axes, panels):
    for yi, (s, l) in zip(y, order):
        r = T[(T.struct == s) & (T.land == l) & (T.a == a)].iloc[0]
        c = {"iid": "#4d4d4d", "corr": "#2166ac", "real": "#b2182b"}[l]
        ax.plot([r.lo_pct, r.hi_pct], [yi, yi], color=c, lw=1.0)
        ax.scatter([r.hl_pct], [yi], s=18, color=c if r.p_holm < 0.05 else "white", edgecolor=c, zorder=3)
    ax.axvline(0, color="0.5", lw=0.6); ax.set_title(title, fontsize=8, loc="left")
axes[0].set_yticks(y); axes[0].set_yticklabels(labels)
fig.supxlabel("Hodges–Lehmann difference to RR-ILS (% of the RR-ILS mean); filled: significant after Holm adjustment", fontsize=8)
fig.tight_layout()
fig.savefig(os.environ.get("ROBUST_OUT", f"{OUT}/figures/robustness_worlds.png"), dpi=300)
