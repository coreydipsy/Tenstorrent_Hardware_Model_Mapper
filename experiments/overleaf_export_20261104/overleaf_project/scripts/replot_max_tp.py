"""Standalone max-TP before/after figure from the packaged observations.
Run from any directory with Python, pandas, numpy, and matplotlib installed.
"""
from pathlib import Path
import json
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
root=Path(__file__).resolve().parents[1]
new=pd.read_csv(root/'data/max_tp_1x4.csv')
old=pd.DataFrame(json.loads((root/'data/max_tp_1x4_previous_matched.json').read_text()))
old['timed_phase_proxy_ms']=pd.to_numeric(old.timed_phase_proxy_ms)
cases=['short','short_long_output','medium','long','very_long','long_short_output','batch4']
groups=[('llama','host'),('qwen','host'),('phi','host'),('llama1b','host'),('qwen','default')]
keys=['model','sampling_policy','case']
assert new.groupby(keys).size().eq(3).all() and old.groupby(keys).size().eq(3).all()
assert new.status.eq('ok').all() and old.status.eq('ok').all()
a=new.groupby(keys).timed_phase_proxy_ms.median();b=old.groupby(keys).timed_phase_proxy_ms.median()
ratios=np.array([[a.loc[m,s,c]/b.loc[m,s,c] for c in cases] for m,s in groups])
fig,ax=plt.subplots(figsize=(12,5.2));im=ax.imshow(ratios,cmap='RdYlGn_r',norm=TwoSlopeNorm(vmin=.5,vcenter=1,vmax=1.5),aspect='auto')
for i in range(5):
 for j in range(7):ax.text(j,i,f'{ratios[i,j]:.2f}x',ha='center',va='center')
ax.set_xticks(range(7),['128/128/1','128/512/1','2048/128/1','8192/128/1','16384/128/1','16384/32/1','2048/128/4'],rotation=25,ha='right')
ax.set_yticks(range(5),[m+' ('+s+')' for m,s in groups]);ax.set_xlabel('Prompt tokens / decode steps / batch')
ax.set_title('New max-TP 1x4 median / previous 2x2 median (lower is faster)')
fig.colorbar(im,ax=ax,label='Timed-phase ratio');fig.tight_layout()
(root/'regenerated').mkdir(exist_ok=True)
for suffix in ['pdf','png','svg']:fig.savefig(root/'regenerated'/('max_tp_1x4_comparison.'+suffix),dpi=200)
(a/b).rename('new_over_old').to_csv(root/'regenerated/max_tp_ratios.csv')
print('Wrote regenerated/max_tp_1x4_comparison.{pdf,png,svg} and max_tp_ratios.csv')
