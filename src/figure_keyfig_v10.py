"""Key figure of RQ2 (certified_gap_vs_loss.png) from tables/v10_keyfig_points.csv."""
import os, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
OUT = os.environ.get("ORIG_OUT", os.path.join(os.path.dirname(os.path.abspath(__file__)), os.pardir, "results"))
K = pd.read_csv(f"{OUT}/tables/v10_keyfig_points.csv")
K = K[~K.method.isin(["MG-LS", "CG-RR-ILS(0.1%)"])]  # variants are reported in the supplement only
cols = {6: '#e08214', 12: '#2166ac', 18: '#1b7837'}; mk = {'all': 'o', '20': '^', '30': 's'}
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0))
for ax, D, title in [(axes[0], K[K.grid.astype(str) != '30'], 'Six resources (all landscapes) and $20\\times20$'),
                     (axes[1], K[K.grid.astype(str) == '30'], '$30\\times30$ landscape')]:
    for _, r in D.iterrows():
        c = cols[r.m]
        ax.errorbar(r.cert, r.hl, yerr=[[r.hl - r.lo], [r.hi - r.hl]], fmt='none', ecolor=c, alpha=0.45, lw=0.8)
        ax.scatter(r.cert, r.hl, marker=mk[str(r.grid)], s=26, facecolor=(c if r.sig else 'white'), edgecolor=c, lw=1.0, zorder=3)
    ax.axhline(0, color='0.5', lw=0.6); ax.axvline(0.3, color='0.5', lw=0.6, ls=':')
    ax.set_xscale('log'); ax.set_xlabel('Mean certified gap of the allocations (%)'); ax.set_title(title, fontsize=8, loc='left')
axes[0].set_ylabel('HL loss difference to RR-ILS\n(% of RR-ILS mean)'); axes[0].set_ylim(-25, 35)
axes[0].annotate('', xy=(0.197, 35), xytext=(0.197, 30), arrowprops=dict(arrowstyle='->', color=cols[12], lw=0.8))
axes[1].set_xlim(0.015, 12)
off = {'ILS-adapted': (-50, 4), 'PSO': (5, 0), 'DE': (5, 0), 'MG-Greedy': (-14, 7), 'MG-LS': (5, -3),
       'CG-RR-ILS(0.01%)': (-18, 9), 'CG-RR-ILS(0.1%)': (4, -11), 'Exact-1S': (-10, -12)}
lab = {'CG-RR-ILS(0.01%)': 'CG-RR-ILS', 'CG-RR-ILS(0.1%)': 'CG (0.1%)', 'Exact-1S': 'Exact'}
for _, r in K[(K.grid.astype(str) == '30') & (K.m == 12)].iterrows():
    axes[1].annotate(lab.get(r.method, r.method), (r.cert, r.hl), xytext=off[r.method], textcoords='offset points', fontsize=7, color=cols[12])
axes[1].legend(handles=[Line2D([], [], marker='o', ls='', mfc=cols[6], mec=cols[6], label='6 resources'),
                        Line2D([], [], marker='s', ls='', mfc=cols[12], mec=cols[12], label='12 resources'),
                        Line2D([], [], marker='s', ls='', mfc=cols[18], mec=cols[18], label='18 resources'),
                        Line2D([], [], marker='s', ls='', mfc='white', mec='0.3', label='not significant (Holm)')], loc='upper left', fontsize=7, frameon=False)
axes[0].legend(handles=[Line2D([], [], marker='o', ls='', mfc='white', mec='0.3', label='all landscapes'),
                        Line2D([], [], marker='^', ls='', mfc='white', mec='0.3', label='$20\\times20$')], loc='upper left', fontsize=7, frameon=False)
for ax, l in zip(axes, 'ab'):
    ax.text(-0.18, 1.02, l, transform=ax.transAxes, fontweight='bold', fontsize=9)
fig.tight_layout(); fig.savefig(os.environ.get("KEYFIG_OUT", f"{OUT}/figures/certified_gap_vs_loss.png"), dpi=300)
