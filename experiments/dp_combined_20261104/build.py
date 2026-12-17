"""Combine the existing Llama and revised Qwen DP heatmaps with a shared y-axis."""
from pathlib import Path
import json
import hashlib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent
BATCHES=[1,2,4,8,16,32,64,128]
PLANS=[('1x4',1),('2x2',1),('1x2',2),('1x1',4),('1x2',1),('1x1',2),('1x1',1)]
LABELS=['TP4 / DP1  (1×4; 4 chips)','TP4 / DP1  (2×2; 4 chips)',
        'TP2 / DP2  (4 chips)','TP1 / DP4  (4 chips)','TP2 / DP1  (2 chips)',
        'TP1 / DP2  (2 chips)','TP1 / DP1  (1 chip)']
paths={
 'llama_auto':ROOT/'experiments/global_batch_auto_20261023/measurements.csv',
 'llama_reference':ROOT/'experiments/global_batch_reference_20261023/measurements.csv',
 'llama_plotted':ROOT/'experiments/dp_figures_20261025/data/candidate_plot_values.csv',
 'qwen':ROOT/'experiments/qwen_sampling_ranking_20261026/generated/dp/results.csv',
 'qwen_summary':ROOT/'experiments/qwen_updates_20261028/analysis.json',
}
la=pd.read_csv(paths['llama_auto']);la=la[la.model.eq('llama')]
lr=pd.read_csv(paths['llama_reference']);lr=lr[lr.model.eq('llama')]
llama=pd.concat([la,lr],ignore_index=True)
qwen=pd.read_csv(paths['qwen']);qa=qwen[qwen.variant.eq('auto')]
reference=pd.read_csv(paths['llama_plotted']);reference=reference[reference.model.eq('llama')]
q_summary=json.loads(paths['qwen_summary'].read_text())['dp_summary']
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#202A35','axes.labelcolor':'#202A35',
                    'figure.facecolor':'white','savefig.facecolor':'white'})
fig,axes=plt.subplots(1,2,figsize=(15.8,5.1),sharey=True)
fig.subplots_adjust(left=.19,right=.925,bottom=.15,top=.89,wspace=.055)
cmap=plt.colormaps['Blues'].copy();cmap.set_bad('#EDF0F3')
records=[]
for ax,(model,title,frame,auto) in zip(axes,[('llama','Llama-3.1-8B',llama,la),('qwen','Qwen2.5-7B',qwen,qa)]):
 assert frame.status.eq('ok').all() and not frame.id.duplicated().any()
 assert frame.groupby(['global_batch','shape','dp']).size().eq(3).all()
 assert (frame.micro_batch*frame.dp==frame.global_batch).all()
 stats=frame.groupby(['global_batch','shape','dp']).decode_tok_s.median()
 selected={(int(r.global_batch),r.shape,int(r.dp)) for r in auto.itertuples()}
 values=np.full((7,8),np.nan)
 for j,b in enumerate(BATCHES):
  best=float(stats.loc[b].max())
  if model=='qwen':
   summary=next(r for r in q_summary if r['batch']==b)
   np.testing.assert_allclose(best,summary['best_complete_tok_s'])
  for i,(mesh,dp) in enumerate(PLANS):
   if (b,mesh,dp) not in stats.index:continue
   median=float(stats.loc[b,mesh,dp]);pct=median/best*100;values[i,j]=pct
   chosen=(b,mesh,dp) in selected
   if model=='llama':
    ref=reference[(reference.global_batch==b)&(reference['shape']==mesh)&(reference.dp==dp)].iloc[0]
    np.testing.assert_allclose([median,pct],[ref.median_decode_tok_s,ref.percent_of_best],rtol=1e-12)
    assert chosen==bool(ref.automatically_selected)
   records.append(dict(model=model,global_batch=b,mesh=mesh,dp=dp,median_decode_tok_s=median,
                       percent_of_best=pct,auto_selected=chosen))
 im=ax.imshow(values,cmap=cmap,norm=Normalize(0,100),aspect='auto',interpolation='nearest')
 for i,(mesh,dp) in enumerate(PLANS):
  for j,b in enumerate(BATCHES):
   v=values[i,j];chosen=(b,mesh,dp) in selected
   label='—' if np.isnan(v) else f'{v:.1f}'.rstrip('0').rstrip('.')+'%'+(' *' if chosen else '')
   color='#8A939D' if np.isnan(v) else ('white' if v>=65 else '#202A35')
   ax.text(j,i,label,ha='center',va='center',fontsize=9.8,color=color,fontweight='bold' if chosen else 'normal')
   if chosen:ax.add_patch(Rectangle((j-.47,i-.47),.94,.94,fill=False,edgecolor='#238A70',linewidth=1.8))
 ax.set_xticks(range(8),BATCHES,fontsize=11)
 ax.set_yticks(range(7),LABELS,fontsize=11.5)
 ax.tick_params(which='both',length=0,pad=8)
 ax.set_xticks(np.arange(-.5,8),minor=True);ax.set_yticks(np.arange(-.5,7),minor=True)
 ax.grid(which='minor',color='white',linewidth=1.7)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.set_xlabel('Global batch (concurrent requests)',fontsize=11.5,labelpad=10)
 ax.set_title(title,fontsize=17,pad=13)
axes[1].tick_params(axis='y',labelleft=False)
cax=fig.add_axes([.94,.15,.012,.74])
cb=fig.colorbar(im,cax=cax,ticks=[0,25,50,75,100])
cb.ax.tick_params(labelsize=10)
cb.set_label('% of best median decode throughput',fontsize=11,labelpad=9)
assert not fig.texts
path=OUT/'dp_llama_qwen.png'
fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.08)
plt.close(fig)
(OUT/'plot_data.json').write_text(json.dumps(records,indent=2)+'\n')
(OUT/'manifest.json').write_text(json.dumps(dict(file=str(path),bytes=path.stat().st_size,
 sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
 source_hashes={k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in paths.items()},
 sources_in_drive=['llama_dp.png','qwen_default_dp.png'],
 sampling={'llama':'host','qwen':'default'},
 normalization='Within each model and global batch; common 0–100% color scale.',
 auto_mark='Asterisk and green border',supported_cells=len(records)),indent=2)+'\n')
print(f'Created {path}; {len(records)} measured cells, each from three successful runs.')
