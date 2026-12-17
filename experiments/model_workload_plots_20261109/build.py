"""Add the completed model-weighted workload sweep to all four model heatmaps."""
from pathlib import Path
import hashlib
import json
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
PLOTS = OUT/'plots'
PLOTS.mkdir(exist_ok=True)
CASES = ['short','short_long_output','medium','long','very_long','long_short_output','batch4']
MODELS = {
 'llama': ('Llama-3.1-8B', 'llama_3_1_8b', 'host'),
 'qwen': ('Qwen2.5-7B', 'qwen_2_5_7b', 'default'),
 'phi': ('Phi-3.5-mini', 'phi_3_5_mini', 'host'),
 'llama1b': ('Llama-3.2-1B', 'llama_3_2_1b', 'host'),
}
sources = {
 'memory': ROOT/'experiments/heuristic_mesh_slides_20261028/memory_first_comparison.csv',
 'max_tp': ROOT/'experiments/heuristic_mesh_slides_20261028/max_tp_comparison.csv',
 'fresh': ROOT/'experiments/max_tp_1x4_20261102/generated/results.csv',
 'existing_memory': ROOT/'experiments/heuristic_mesh_slides_20261028/plot_data.json',
 'existing_max_tp': ROOT/'experiments/max_tp_1x4_slides_20261104/plot_data.json',
 'workload_size': ROOT/'experiments/workload_size_20261105/generated/results.csv',
 'workload_summary': ROOT/'experiments/workload_size_20261105/generated/summary.json',
 'workload_manifest': ROOT/'experiments/workload_size_20261105/generated/manifest.json',
 'workload_status': ROOT/'experiments/workload_size_20261105/generated/status.json',
 'previous_plot': ROOT/'experiments/heuristics_per_model_20261109/plot_data.json',
 'model_workload': ROOT/'experiments/model_workload_20261109/generated/results.csv',
 'model_workload_summary': ROOT/'experiments/model_workload_20261109/generated/summary.json',
 'model_workload_manifest': ROOT/'experiments/model_workload_20261109/generated/manifest.json',
 'model_workload_status': ROOT/'experiments/model_workload_20261109/generated/status.json',
}
mem, old, fresh = [pd.read_csv(sources[k]) for k in ['memory','max_tp','fresh']]
workload = pd.read_csv(sources['workload_size'])
workload_summary = json.loads(sources['workload_summary'].read_text())
workload_plan = {r['id']: r for r in json.loads(sources['workload_manifest'].read_text())['runs']}
workload_status = json.loads(sources['workload_status'].read_text())
assert workload_status['state']=='complete' and workload_status['successful']==105 and workload_status['failed']==0
assert len(workload)==105 and workload.status.eq('ok').all() and not workload.id.duplicated().any()
assert set(workload.id)==set(workload_plan)
for r in workload.itertuples():
 assert r.selected_mesh=='x'.join(map(str,workload_plan[r.id]['expected_mesh']))
model_workload = pd.read_csv(sources['model_workload'])
model_summary = json.loads(sources['model_workload_summary'].read_text())
model_plan = {r['id']:r for r in json.loads(sources['model_workload_manifest'].read_text())['runs']}
model_status = json.loads(sources['model_workload_status'].read_text())
assert model_status['state']=='complete' and model_status['successful']==105 and model_status['failed']==0
assert len(model_workload)==105 and model_workload.status.eq('ok').all() and not model_workload.id.duplicated().any()
assert set(model_workload.id)==set(model_plan)
for r in model_workload.itertuples():
 assert r.selected_mesh=='x'.join(map(str,model_plan[r.id]['expected_mesh']))
previous_memory = json.loads(sources['existing_memory'].read_text())
previous_max = json.loads(sources['existing_max_tp'].read_text())
fields = ['model','case','repeat','selected_mesh','batch','prompt_tokens','decode_steps','timed_phase_proxy_ms']
pd.testing.assert_frame_equal(
 mem[mem.objective.eq('analytical')][fields].sort_values(fields[:3]).reset_index(drop=True),
 old[old.objective.eq('analytical')][fields].sort_values(fields[:3]).reset_index(drop=True),
 check_dtype=False)
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#202A35',
 'axes.labelcolor':'#202A35','figure.facecolor':'white','savefig.facecolor':'white'})
cmap = LinearSegmentedColormap.from_list('mesh_slowdown',['#EFF8F2','#DEE9ED','#FBD9AD','#CD897C'])
records, files = [], []
for model, (display, slug, sampling) in MODELS.items():
 groups = [
  old[old.model.eq(model)&old.objective.eq('analytical')],
  mem[mem.model.eq(model)&mem.objective.eq('memory_first')],
  old[old.model.eq(model)&old.objective.eq('max_tp')],
  fresh[fresh.model.eq(model)&fresh.sampling_policy.eq(sampling)],
  workload[workload.model.eq(model)&workload.sampling_policy.eq(sampling)],
  model_workload[model_workload.model.eq(model)&model_workload.sampling_policy.eq(sampling)],
 ]
 for frame in groups:
  assert len(frame)==21 and frame.status.eq('ok').all()
  assert not frame.id.duplicated().any()
  assert frame.groupby('case').size().reindex(CASES).eq(3).all()
  assert frame.groupby('case').selected_mesh.nunique().eq(1).all()
  assert frame.sampling_policy.dropna().eq(sampling).all()
  np.testing.assert_allclose(frame.timed_phase_proxy_ms,frame.batch*frame.ttft_ms+(frame.decode_steps-1)*frame.decode_ms)
 for frame, mesh in zip(groups[1:], ['1x1','2x2','1x4']):
  assert frame.selected_mesh.eq(mesh).all()
 medians = [g.groupby('case').timed_phase_proxy_ms.median().reindex(CASES) for g in groups]
 ratios = np.array([m/medians[0] for m in medians])
 assert np.isfinite(ratios).all() and ratios.max() <= 3
 fig, ax = plt.subplots(figsize=(11.6,6.65))
 fig.subplots_adjust(left=.22,right=.89,bottom=.22,top=.87)
 im=ax.imshow(ratios,cmap=cmap,norm=Normalize(1,3),aspect='auto',interpolation='nearest')
 for i, (selector, frame) in enumerate(zip(['AUTO','memory_first','max_tp_2x2','max_tp_1x4','workload_size','model_workload'],groups)):
  for j, case in enumerate(CASES):
   samples=frame[frame.case.eq(case)]
   # All six rows describe exactly the same workload within each column.
   for key in ['batch','prompt_tokens','decode_steps']:
    assert samples[key].nunique()==1
    assert samples[key].iloc[0]==groups[0][groups[0].case.eq(case)][key].iloc[0]
   mesh=samples.selected_mesh.iloc[0];ratio=float(ratios[i,j]);median=float(medians[i][case])
   # Reconcile every cell with the previously published numerical plot records.
   if selector=='model_workload':
    summary=next(r for r in model_summary if r['model']==model and r['sampling_policy']==sampling and r['case']==case)
    assert summary['successful']==3 and summary['resolved']==3
    expected_mesh='x'.join(map(str,model_plan[samples.id.iloc[0]]['expected_mesh']))
    ref={'mesh':expected_mesh,'median_ms':summary['timed_phase_proxy_ms_median']}
    reference_ratio=summary['heuristic_auto_time_ratio']
   elif selector=='workload_size':
    summary=next(r for r in workload_summary if r['model']==model and r['sampling_policy']==sampling and r['case']==case)
    assert summary['successful']==3 and summary['resolved']==3
    expected_mesh='x'.join(map(str,workload_plan[samples.id.iloc[0]]['expected_mesh']))
    ref={'mesh':expected_mesh,'median_ms':summary['timed_phase_proxy_ms_median']}
    reference_ratio=summary['heuristic_auto_time_ratio']
   elif selector=='memory_first':
    ref=next(r for r in previous_memory if r['heuristic']=='memory_first' and r['model']==model and r['case']==case and r['selector']=='memory_first')
    reference_ratio=ref['relative_to_auto']
   else:
    reference_selector={'AUTO':'AUTO','max_tp_2x2':'old_max_tp','max_tp_1x4':'new_max_tp'}[selector]
    ref=next(r for r in previous_max if r['chart']=='mesh_vs_auto' and r['model']==model and r['case']==case and r['selector']==reference_selector)
    reference_ratio=ref['ratio']
   assert mesh==ref['mesh']
   np.testing.assert_allclose([ratio,median],[reference_ratio,ref['median_ms']],rtol=1e-12)
   if i==0:
    ax.add_patch(Rectangle((j-.48,i-.47),.96,.94,fill=False,edgecolor='#24846A',linewidth=1.8))
   number=f'{ratio:.3f}' if ratio<1 else f'{ratio:.2f}'
   ax.text(j,i,mesh.replace('x','×')+'\n'+number+'×',ha='center',va='center',fontsize=13,
           linespacing=1.4,color='#145943' if i==0 else '#202A35',fontweight='bold' if i==0 else 'normal')
   records.append(dict(model=model,sampling=sampling,case=case,selector=selector,mesh=mesh,
                       relative_to_auto=ratio,median_ms=median,run_ids=list(samples.id)))
 labels=[]
 for case in CASES:
  r=groups[0][groups[0].case.eq(case)].iloc[0]
  s={128:'128',2048:'2K',8192:'8K',16384:'16K'}[int(r.prompt_tokens)]
  labels.append(f'S={s}\nD={int(r.decode_steps)}\nB={int(r.batch)}')
 ax.set_xticks(range(7),labels,fontsize=11)
 ax.set_yticks(range(6),['Auto-Shard','Memory-first','Max-TP (2×2)','Max-TP (1×4)','Workload-size','Model-weighted\nworkload'],fontsize=12)
 ax.tick_params(length=0,pad=9)
 ax.set_xticks(np.arange(-.5,7),minor=True);ax.set_yticks(np.arange(-.5,6),minor=True)
 ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.set_title(display,fontsize=16,pad=14)
 cax=fig.add_axes([.915,.22,.014,.65])
 cb=fig.colorbar(im,cax=cax,ticks=[1,1.5,2,2.5,3])
 cb.ax.set_yticklabels(['1.0×','1.5×','2.0×','2.5×','3.0×'])
 cb.ax.tick_params(labelsize=10,pad=4)
 cb.set_label('Timed-phase cost / Auto-Shard',fontsize=11,labelpad=10)
 path=PLOTS/f'{slug}_all_heuristics_{sampling}.png'
 assert not fig.texts  # No narrative title, subtitle, footer, or caption.
 fig.savefig(path,dpi=300,bbox_inches='tight',pad_inches=.09)
 plt.close(fig)
 with Image.open(path) as image:
  files.append(dict(name=path.name,path=str(path),bytes=path.stat().st_size,pixels=list(image.size),
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest(),model=display,sampling=sampling))
assert len(records)==168 and len(files)==4
assert [r for r in records if r['selector']!='model_workload']==json.loads(sources['previous_plot'].read_text())
(OUT/'plot_data.json').write_text(json.dumps(records,indent=2)+'\n')
(OUT/'manifest.json').write_text(json.dumps(dict(files=files,source_hashes={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in sources.items()},
 method='Median timed-phase cost / matched AUTO median; B*TTFT+(D-1)*decode_ms; 3 observations per cell.',
 sampling='Qwen default; all other models host, matching prior four-model heatmaps.',
 caveat='Historical baselines and implementations remain separate in provenance; reused observations are not additional samples.',
 validation='Original 140 cells unchanged; 28 added cells match completed model-weighted workload results and historical AUTO ratios.'),indent=2)+'\n')
sheet=Image.new('RGB',(1600,920),'#e5e7eb')
for i,f in enumerate(files):
 with Image.open(f['path']) as image:
  thumb=ImageOps.contain(image.convert('RGB'),(790,450))
  sheet.paste(thumb,((i%2)*800+(790-thumb.width)//2,(i//2)*460+(450-thumb.height)//2))
sheet.save(OUT/'qa_contact.png')
print('Created four PNGs; 140 original cells unchanged, 28 model-weighted workload cells verified.')
