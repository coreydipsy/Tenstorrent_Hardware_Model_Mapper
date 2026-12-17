"""Add matched 1x4 max-TP evidence beside the existing 2x2 result slides."""
from copy import deepcopy
from pathlib import Path
import hashlib
import json
import shutil
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize, TwoSlopeNorm
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.enum.text import MSO_AUTO_SIZE

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CASES=['short','short_long_output','medium','long','very_long','long_short_output','batch4']
MODELS={'llama':'Llama-3.1-8B','qwen':'Qwen2.5-7B','phi':'Phi-3.5-mini','llama1b':'Llama-3.2-1B'}
SOURCES={
 'fresh':'experiments/max_tp_1x4_20261102/generated/results.csv',
 'prior':'experiments/max_tp_1x4_20261102/generated/previous_results.json',
 'main':'experiments/max_tp_20261026/generated/results.csv',
 'llama1b':'experiments/max_tp_20261026/llama1b/generated/results.csv',
 'qwen_auto':'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv',
 'status':'experiments/max_tp_1x4_20261102/generated/status.json'}
provenance={};data={}
for name,rel in SOURCES.items():
 src=ROOT/rel;dst=OUT/(name+src.suffix);shutil.copy2(src,dst)
 provenance[name]=dict(source=rel,sha256=hashlib.sha256(dst.read_bytes()).hexdigest())
 data[name]=pd.read_csv(dst) if dst.suffix=='.csv' else json.loads(dst.read_text())
new=data['fresh'];old=pd.DataFrame(data['prior'])
metrics=['ttft_ms','decode_ms','decode_tok_s','timed_phase_proxy_ms','batch','decode_steps','prompt_tokens']
for frame in [new,old]:
 for key in metrics:frame[key]=pd.to_numeric(frame[key])
 assert len(frame)==105 and frame.status.eq('ok').all() and not frame.id.duplicated().any()
 assert frame.groupby(['model','sampling_policy','case']).size().eq(3).all()
 np.testing.assert_allclose(frame.timed_phase_proxy_ms,frame.batch*frame.ttft_ms+(frame.decode_steps-1)*frame.decode_ms)
assert new.selected_mesh.eq('1x4').all() and old.selected_mesh.eq('2x2').all()
assert data['status']['successful']==105 and data['status']['failed']==0
new_by_id=new.set_index('id');old_by_id=old.set_index('id')
assert set(new_by_id.index)==set(old_by_id.index)
for key in ['model','case','repeat','sampling_policy','batch','prompt_tokens','decode_steps']:
 assert new_by_id[key].astype(str).equals(old_by_id.loc[new_by_id.index,key].astype(str)),key
host_auto=pd.concat([data['main'],data['llama1b']],ignore_index=True)
host_auto=host_auto[host_auto.objective.eq('analytical')].copy()
q_auto=data['qwen_auto'];q_auto=q_auto[q_auto.variant.eq('auto')].copy()
assert q_auto.sampling_policy.eq('default').all()
assert host_auto.status.eq('ok').all() and q_auto.status.eq('ok').all()

plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#202A35','axes.labelcolor':'#202A35',
                    'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
records=[]
def subset(frame,model,sampling):
 return frame[frame.model.eq(model)&frame.sampling_policy.eq(sampling)]
def labels(frame):
 result=[]
 for case in CASES:
  r=frame[frame.case.eq(case)].iloc[0]
  result.append(f"S={ {128:'128',2048:'2K',8192:'8K',16384:'16K'}[int(r.prompt_tokens)]}\nD={int(r.decode_steps)}\nB={int(r.batch)}")
 return result

# Preserve the existing four-model sampling convention: Qwen default; others host.
cmap=LinearSegmentedColormap.from_list('auto_ratio',['#EFF8F2','#DEE9ED','#FBD9AD','#CD897C'])
fig=plt.figure(figsize=(13.333333,7.5))
for model,pos in zip(MODELS,[[.12,.615,.34,.195],[.60,.615,.34,.195],[.12,.29,.34,.195],[.60,.29,.34,.195]]):
 ax=fig.add_axes(pos);sampling='default' if model=='qwen' else 'host'
 auto=q_auto if model=='qwen' else host_auto[host_auto.model.eq(model)]
 groups=[auto,subset(old,model,sampling),subset(new,model,sampling)]
 med=[g.groupby('case').timed_phase_proxy_ms.median().reindex(CASES) for g in groups]
 ratios=np.array([x/med[0] for x in med])
 im=ax.imshow(ratios,cmap=cmap,norm=Normalize(1,1.6),aspect='auto')
 for i,g in enumerate(groups):
  for j,c in enumerate(CASES):
   samples=g[g.case.eq(c)];assert len(samples)==3 and samples.selected_mesh.nunique()==1
   mesh=samples.selected_mesh.iloc[0];ratio=float(ratios[i,j])
   if i==0:ax.add_patch(Rectangle((j-.48,i-.46),.96,.92,fill=False,edgecolor='#24846A',linewidth=1.8))
   ax.text(j,i,mesh.replace('x','×')+'\n'+f'{ratio:.2f}×',ha='center',va='center',fontsize=10.3,
           color='#145943' if i==0 else '#202A35',fontweight='bold' if i==0 else 'normal',linespacing=1.2)
   records.append(dict(chart='mesh_vs_auto',model=model,sampling=sampling,case=c,
                       selector=['AUTO','old_max_tp','new_max_tp'][i],mesh=mesh,ratio=ratio,
                       median_ms=float(med[i][c]),run_ids=list(samples.id)))
 ax.set_xticks(range(7),labels(new),fontsize=9.3)
 ax.set_yticks(range(3),['AUTO','Max-TP\nold','Max-TP\nnew'],fontsize=10.5)
 ax.tick_params(length=0,pad=6)
 ax.set_xticks(np.arange(-.5,7),minor=True);ax.set_yticks(np.arange(-.5,3),minor=True)
 ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.set_title(MODELS[model]+f' ({sampling})',fontsize=15,pad=11)
fig.savefig(OUT/'mesh_vs_auto.png',dpi=200);fig.savefig(OUT/'mesh_vs_auto.pdf');plt.close(fig)

# All five model/sampling groups, accounting for every one of the 105 fresh runs.
groups=[('llama','host'),('qwen','host'),('phi','host'),('llama1b','host'),('qwen','default')]
ratios=[]
for model,sampling in groups:
 a=subset(new,model,sampling).groupby('case').timed_phase_proxy_ms.median().reindex(CASES)
 b=subset(old,model,sampling).groupby('case').timed_phase_proxy_ms.median().reindex(CASES)
 ratios.append(a/b)
 for case in CASES:
  records.append(dict(chart='all_runs',model=model,sampling=sampling,case=case,
                      new_median_ms=float(a[case]),old_median_ms=float(b[case]),ratio=float(a[case]/b[case])))
ratios=np.array(ratios)
assert (ratios[:4]<1).sum()==27 and (ratios[4]>1).sum()==5
fig=plt.figure(figsize=(13.333333,7.5));ax=fig.add_axes([.225,.29,.69,.50])
cmap=LinearSegmentedColormap.from_list('change',['#88C9BA','#F7FAFA','#E2A790'])
im=ax.imshow(ratios,cmap=cmap,norm=TwoSlopeNorm(vmin=.5,vcenter=1,vmax=1.5),aspect='auto')
for i in range(5):
 for j in range(7):ax.text(j,i,f'{ratios[i,j]:.2f}×',ha='center',va='center',fontsize=15,color='#202A35')
ax.set_yticks(range(5),[MODELS[m]+f'\n({s})' for m,s in groups],fontsize=11.5)
ax.set_xticks(range(7),labels(new),fontsize=11);ax.tick_params(length=0,pad=9)
ax.set_xticks(np.arange(-.5,7),minor=True);ax.set_yticks(np.arange(-.5,5),minor=True)
ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
for spine in ax.spines.values():spine.set_visible(False)
fig.text(.57,.83,'New 1×4 median / previous 2×2 median',ha='center',fontsize=15)
fig.savefig(OUT/'all_runs.png',dpi=200);fig.savefig(OUT/'all_runs.pdf');plt.close(fig)

# Same prefill/decode curve geometry and four host-sampling panels as the exemplars.
for metric,chart,ylabel,scale in [('ttft_ms','prefill','Prefill / TTFT (s)',1000),('decode_ms','decode','Decode latency per token (ms)',1)]:
 fig,axes=plt.subplots(1,4,figsize=(12.95,5),gridspec_kw={'wspace':.32})
 fig.subplots_adjust(left=.065,right=.985,top=.88,bottom=.27)
 for ax,model in zip(axes,MODELS):
  frames=[subset(old,model,'host'),subset(new,model,'host'),host_auto[host_auto.model.eq(model)]]
  for frame,label,color,marker in zip(frames,['Max-TP (2×2, previous)','Max-TP (1×4, new)','Auto-Shard'],['#8995A5','#3975B7','#168F76'],['s','D','o']):
   f=frame[frame.batch.eq(1)&frame.decode_steps.eq(128)]
   g=f.groupby('prompt_tokens')[metric].agg(['median','min','max']).sort_index();assert len(g)==4
   y=g['median'].values/scale;err=np.array([g['median']-g['min'],g['max']-g['median']])/scale
   ax.errorbar(g.index,y,yerr=err,color=color,marker=marker,markersize=4,linewidth=1.7,capsize=3,label=label,alpha=.95)
   for tokens,r in g.iterrows():records.append(dict(chart=chart,model=model,sampling='host',selector=label,
                              prompt_tokens=int(tokens),median=float(r['median']),minimum=float(r['min']),maximum=float(r['max']),metric=metric))
  ax.set_title(MODELS[model],fontsize=13.5,pad=14);ax.set_xticks([128,8192,16384],['128','8K','16K'])
  ax.set_xlabel('Prompt length (tokens)',fontsize=10.5,labelpad=10);ax.tick_params(labelsize=10.5)
  ax.set_ylim(bottom=0);ax.grid(axis='y',color='#DEE5ED');ax.set_axisbelow(True)
  for side in ['top','right']:ax.spines[side].set_visible(False)
  for side in ['left','bottom']:ax.spines[side].set_color('#A8B3C2')
 axes[0].set_ylabel(ylabel,fontsize=11.5)
 handles,legend=axes[0].get_legend_handles_labels();fig.legend(handles,legend,loc='lower center',ncol=3,frameon=False,fontsize=11.5,bbox_to_anchor=(.52,.025))
 fig.savefig(OUT/(chart+'.png'),dpi=200);fig.savefig(OUT/(chart+'.pdf'));plt.close(fig)

p=Presentation(OUT/'drive-before.pptx');originals=list(p.slides)
original_xml={s.slide_id:s._element.xml for s in originals}
original_notes={s.slide_id:s.notes_slide.notes_text_frame.text for s in originals}
plans=[];additions={}
def replace_text(shape,text):
 # Preserve native paragraph/run style for each slot; every source paragraph is single-style.
 tf=shape.text_frame;templates=[deepcopy(pa._p) for pa in tf.paragraphs]
 for pa in list(tf.paragraphs):tf._txBody.remove(pa._p)
 for i,line in enumerate(text.split('\n')):
  tf._txBody.append(deepcopy(templates[min(i,len(templates)-1)]));pa=tf.paragraphs[-1]
  assert pa.runs
  pa.runs[0].text=line
  for r in list(pa.runs)[1:]:r._r.getparent().remove(r._r)
 tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=True

def duplicate(number,chart,texts,role):
 exemplar=originals[number-1];s=p.slides.add_slide(exemplar.slide_layout)
 for sh in list(s.shapes):s.shapes._spTree.remove(sh._element)
 for sh in exemplar.shapes:
  el=deepcopy(sh._element)
  for blip in el.xpath('.//a:blip'):
   key='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed'
   rel=exemplar.part.rels[blip.get(key)];blip.set(key,s.part.relate_to(rel.target_part,rel.reltype))
  s.shapes._spTree.insert_element_before(el,'p:extLst')
 # Replace image bytes through its relationship; retain geometry and the native picture object.
 pic=next(sh for sh in s.shapes if sh.shape_type==13)
 from PIL import Image
 with Image.open(OUT/(chart+'.png')) as im:aspect=im.width/im.height
 assert abs(pic.width/pic.height-aspect)<.002
 part,rid=s.part.get_or_add_image_part(str(OUT/(chart+'.png')))
 pic._element.blipFill.blip.rEmbed=rid
 pic._element.nvPicPr.cNvPr.set('descr',role)
 text_shapes=[sh for sh in s.shapes if sh.has_text_frame]
 assert len(text_shapes)==len(texts)
 for sh,value in zip(text_shapes,texts):replace_text(sh,value)
 s.notes_slide.notes_text_frame.text=(
  'Added 2026-11-04. New max-TP ranks by (-TP chips, shape != (1,4), communication cost, replicas, shape); '
  '1x4 wins over feasible 2x2; 2x2 remains fallback. Same legality, workload, placement-cost function and execution backend. '
  '105 fresh successes: 84 forced-host across four models, plus 21 Qwen default-policy. All 105 attempts passed; no retries. '
  'All new meshes 1x4; all previous max-TP meshes 2x2. Three repeats per configuration. '
  'Previous results are temporally separated, not interleaved. 27/28 host cases improve timed-phase; Llama1B short is 3.2% slower. '
  'Qwen default is slower in five cases and faster in two 16K cases. Default sampling permits host fallback and is not pooled with forced-host. '
  'AUTO is the historical comparator; Qwen default AUTO uses the newer phase-calibrated backend while heuristics use the older backend. '
  'Timed phase = batch*TTFT+(D-1)*decode_ms; compilation and first decode excluded, not full request latency. '
  'Whiskers are observed min/max, not confidence intervals. No cross-sampling causal claim. '
  'Sources: '+json.dumps(provenance)+'\nExact plotted data:\n'+json.dumps([r for r in records if r['chart']==chart],indent=2))
 plans.append(dict(slide_id=s.slide_id,exemplar_id=exemplar.slide_id,exemplar_number=number,role=role,title=texts[0],
                   mapping={'native_title':'replace text','subtitle':'replace text','chart':'replace data in same picture frame',
                            'takeaway':'replace text','source_caption':'replace text; preserve paragraph styling'}))
 return s

s=duplicate(19,'mesh_vs_auto',[
 'Max-TP 1×4 rerun: mesh choices versus AUTO',
 'Each cell: chosen mesh, then median time / AUTO median · lower is faster · old and new max-TP shown together',
 'The rerun selects 1×4 throughout; Qwen default sampling still favors AUTO in most cases.',
 'Qwen uses default sampling; other models use forced host sampling. Each cell has three successful repeats.\n'
 'Qwen AUTO uses the newer calibrated backend; both heuristic versions use the prior backend. Historical runs are not interleaved.\n'
 'DP disabled. Proxy = B × TTFT + (D−1) × decode ms; compilation and first decode excluded. Full 105-run comparison follows.'
 ],'Add new 1x4 series beside existing 2x2 and AUTO for the original four-model sampling convention')
additions[originals[18].slide_id]=[s.slide_id]
s=duplicate(19,'all_runs',[
 'Max-TP topology change: all 105 reruns passed',
 'Prefer feasible 1×4 over 2×2 · same workloads and placement cost · median timed-phase ratios across all seven cases',
 'Host: 1×4 is faster in 27/28 cases. Qwen default: slower in five cases, faster in the two 16K cases.',
 'Green < 1: new 1×4 is faster. Orange > 1: previous 2×2 is faster. Three successful repeats per cell; ratios rounded.\n'
 '84 forced-host + 21 Qwen default-policy runs; all selected 1×4 and passed on the first attempt. Earlier runs are temporally separated.\n'
 'DP disabled. Proxy = B × TTFT + (D−1) × decode ms; compilation and first decode excluded. S / D / B = prompt / decode / batch.'
 ],'Matched 1x4-to-2x2 comparison covering every fresh run and explicitly separating sampling policies')
additions[originals[18].slide_id].append(s.slide_id)
s=duplicate(21,'prefill',[
 'Prefill: new 1×4 max-TP alongside previous 2×2',
 'Batch 1 · 128 requested decode steps · host sampling · DP disabled · three repeats per point',
 'The new topology reduces long-prompt prefill time across all four models.',
 'Points: medians; whiskers: observed min–max. Old 2×2, new 1×4 and the historical AUTO baseline are shown together.\n'
 'AUTO uses 1×4 except Llama 1B at 128 and 2K tokens (1×1). Fresh max-TP runs are temporally separated from the prior suite.'
 ],'Add 1x4 prefill measurements in the existing four-panel layout beside the old prefill result')
additions[originals[20].slide_id]=[s.slide_id]
s=duplicate(22,'decode',[
 'Decode: new 1×4 max-TP alongside previous 2×2',
 'Batch 1 · 128 requested decode steps · host sampling · DP disabled · three repeats per point',
 'Sampling policies remain separate: these curves use forced host sampling; the overview also covers Qwen default.',
 'Points: medians; whiskers: observed min–max. Old 2×2, new 1×4 and the historical AUTO baseline are shown together.\n'
 'Steady-state decode excludes the first decode iteration and compilation. Exact values, sources and workload checks are in notes.'
 ],'Add 1x4 decode measurements in the existing four-panel layout beside the old decode result')
additions[originals[21].slide_id]=[s.slide_id]

entries={int(e.get('id')):e for e in p.slides._sldIdLst};order=[]
for s in originals:order.extend([s.slide_id,*additions.get(s.slide_id,[])])
for e in list(p.slides._sldIdLst):p.slides._sldIdLst.remove(e)
for sid in order:p.slides._sldIdLst.append(entries[sid])
output=OUT/'tt_mapper_workshop.updated.pptx';p.save(output)
# Retain original package parts exactly, including XML declarations and line endings.
# python-pptx otherwise reserializes untouched XML without changing its semantics.
temporary=OUT/'preserved.pptx'
with zipfile.ZipFile(OUT/'drive-before.pptx') as before,zipfile.ZipFile(output) as after,zipfile.ZipFile(temporary,'w',zipfile.ZIP_DEFLATED) as merged:
 protected={n for n in before.namelist() if n.startswith(('ppt/slides/','ppt/media/','ppt/notesSlides/','ppt/slideLayouts/','ppt/slideMasters/','ppt/theme/'))}
 for entry in after.infolist():
  merged.writestr(entry,before.read(entry.filename) if entry.filename in protected else after.read(entry.filename))
temporary.replace(output)
check=Presentation(output)
assert len(check.slides)==len(originals)+4
for s in check.slides:
 if s.slide_id in original_xml:
  assert s._element.xml==original_xml[s.slide_id]
  assert s.notes_slide.notes_text_frame.text==original_notes[s.slide_id]
assert [s.slide_id for s in check.slides if s.slide_id in original_xml]==[s.slide_id for s in originals]
for plan in plans:plan['slide_number']=order.index(plan['slide_id'])+1
with zipfile.ZipFile(output) as z:assert z.testzip() is None
# Verify original package slide XML, relationships and media were preserved byte for byte.
with zipfile.ZipFile(OUT/'drive-before.pptx') as before,zipfile.ZipFile(output) as after:
 protected=[n for n in before.namelist() if n.startswith(('ppt/slides/','ppt/media/'))]
 assert all(before.read(n)==after.read(n) for n in protected)
qa=Presentation(output)
for s in qa.slides:s._element.set('show','1')
qa.save(OUT/'qa-all-slides.pptx')
(OUT/'plot_data.json').write_text(json.dumps(records,indent=2)+'\n')
audit=dict(original_count=len(originals),output_count=len(check.slides),new_slides=plans,
           original_slides_notes_relationships_media_preserved=True,original_hidden_states_preserved=True,
           provenance=provenance,source_sha256=hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
           output_sha256=hashlib.sha256(output.read_bytes()).hexdigest(),host_faster_cases=27,host_cases=28,
           qwen_default_faster_cases=2,qwen_default_cases=7)
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps({'slides':len(check.slides),'added':[x['slide_number'] for x in plans],'preserved':len(originals)},indent=2))
