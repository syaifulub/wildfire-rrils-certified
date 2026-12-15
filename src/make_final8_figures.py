import pandas as pd, numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
base=Path(os.environ.get('WILDFIRE_MASTER_ROOT', str(Path.cwd()/'wildfire_master_outputs')))
df=pd.read_csv(base/'wildfire_final8_all_2880episodes.csv')
r=pd.read_csv(base/'wildfire_final8_average_ranks.csv').sort_values('average_rank')
# 1 average ranks
fig,ax=plt.subplots(figsize=(8,4.8))
ax.barh(r.algorithm[::-1],r.average_rank[::-1])
ax.set_xlabel('Average rank (lower is better)')
ax.set_title('Competitive average ranks across 360 paired blocks')
ax.grid(axis='x',alpha=.25)
fig.tight_layout(); fig.savefig(base/'wildfire_final8_average_rank.png',dpi=220); plt.close(fig)
# 2 mean loss vs grid averaged over profiles
s=df[df.algorithm!='Greedy'].groupby(['grid','algorithm']).weighted_loss.mean().reset_index()
fig,ax=plt.subplots(figsize=(8,5.2))
for alg,x in s.groupby('algorithm'):
    x=x.sort_values('grid'); ax.plot(x.grid,x.weighted_loss,marker='o',label=alg)
ax.set_xlabel('Grid size')
ax.set_ylabel('Mean weighted wildfire loss')
ax.set_title('Mean wildfire loss across spatial scales')
ax.set_xticks([10,15,20,30])
ax.grid(alpha=.25); ax.legend(ncol=2,fontsize=8)
fig.tight_layout(); fig.savefig(base/'wildfire_final8_mean_loss_vs_grid.png',dpi=220); plt.close(fig)
# 3 RR vs ILS heatmap of mean improvement
c=pd.read_csv(base/'wildfire_final8_rrils_by_condition.csv')
profiles=['Moderate','Severe','Extreme']; grids=[10,15,20,30]
mat=np.full((len(profiles),len(grids)),np.nan)
for i,p in enumerate(profiles):
 for j,g in enumerate(grids):
  q=c[(c.profile==p)&(c.grid==g)]
  if len(q):mat[i,j]=q.rr_vs_ils_improvement_pct.iloc[0]
fig,ax=plt.subplots(figsize=(7.5,3.8))
im=ax.imshow(mat,aspect='auto')
ax.set_xticks(range(len(grids)),grids); ax.set_yticks(range(len(profiles)),profiles)
ax.set_xlabel('Grid size'); ax.set_title('RR-ILS mean-loss improvement over ILS-adapted (%)')
for i in range(mat.shape[0]):
 for j in range(mat.shape[1]): ax.text(j,i,f'{mat[i,j]:.2f}',ha='center',va='center')
fig.colorbar(im,ax=ax,label='Improvement (%)')
fig.tight_layout(); fig.savefig(base/'wildfire_final8_rrils_vs_ils_heatmap.png',dpi=220); plt.close(fig)
