"""Add measured selector/mesh heatmaps, preserving the current Drive deck."""
from pathlib import Path
from copy import deepcopy
import json, hashlib, shutil, zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, Normalize
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_AUTO_SIZE, MSO_ANCHOR

OUT=Path(__file__).resolve().parent; ROOT=OUT.parents[1]
CASES=['short','short_long_output','medium','long','very_long','long_short_output','batch4']
MODELS={'llama':'Llama-3.1-8B (host)','qwen':'Qwen2.5-7B (default)',
        'phi':'Phi-3.5-mini (host)','llama1b':'Llama-3.2-1B (host)'}
paths={'memory':'experiments/memory_first_20261025/generated/results.jsonl',
 'max_tp':'experiments/max_tp_20261026/generated/results.csv',
 'llama1b':'experiments/max_tp_20261026/llama1b/generated/results.csv',
 'followups':'experiments/heuristic_followups_20261028/generated/results.csv',
 'qwen_auto':'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv'}
frames={}; provenance={}
for name,rel in paths.items():
 src=ROOT/rel; dest=OUT/(name+src.suffix); shutil.copy2(src,dest)
 frames[name]=(pd.DataFrame(list({r['id']:r for r in map(json.loads,dest.read_text().splitlines())}.values()))
               if src.suffix=='.jsonl' else pd.read_csv(dest))
 provenance[name]={'source':rel,'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
 assert frames[name].status.eq('ok').all()
f=frames['followups']; q=frames['qwen_auto']; l=frames['llama1b']
assert f[f.model.eq('qwen')].sampling_policy.eq('default').all()
assert q.sampling_policy.eq('default').all()
qa=q[q.variant.eq('auto')].copy(); qa['objective']='analytical'
comparisons={}
for objective in ['memory_first','max_tp']:
 old=frames['memory' if objective=='memory_first' else 'max_tp']
 old=old[old.model.isin(['llama','phi'])]
 small=(pd.concat([l[l.objective.eq('analytical')],f[f.model.eq('llama1b')]],ignore_index=True)
        if objective=='memory_first' else l)
 newq=pd.concat([qa,f[f.model.eq('qwen') & f.objective.eq(objective)]],ignore_index=True)
 data=pd.concat([old,small,newq],ignore_index=True)
 assert len(data)==168 and not data.id.duplicated().any()
 assert set(data.objective)=={'analytical',objective}
 assert data.groupby(['model','case','objective']).size().eq(3).all()
 assert data.groupby(['model','case','objective']).selected_mesh.nunique().eq(1).all()
 assert data[data.objective.eq(objective)].selected_mesh.eq('1x1' if objective=='memory_first' else '2x2').all()
 np.testing.assert_allclose(data.timed_phase_proxy_ms,data.batch*data.ttft_ms+(data.decode_steps-1)*data.decode_ms)
 comparisons[objective]=data
 data.to_csv(OUT/(objective+'_comparison.csv'),index=False)

plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#202A35',
                    'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
cmap=LinearSegmentedColormap.from_list('mesh_slowdown',['#EFF8F2','#DEE9ED','#FBD9AD','#CD897C'])
p=Presentation(OUT/'drive-before.pptx'); originals=list(p.slides)
exemplar=next(s for s in originals if any(sh.has_text_frame and sh.text=='Mesh selection with Qwen default sampling' for sh in s.shapes))
original_xml={s.slide_id:s._element.xml for s in originals}
original_notes={s.slide_id:s.notes_slide.notes_text_frame.text for s in originals}
records=[]; additions={}; plans=[]
for objective,label,anchor in [('memory_first','Memory-first','Memory-first heuristic:'),('max_tp','Max-TP','Max-TP heuristic:')]:
 data=comparisons[objective]; stats=data.groupby(['model','case','objective']).timed_phase_proxy_ms.median()
 fig=plt.figure(figsize=(13.333333,7.5))
 axes=[fig.add_axes(pos) for pos in [[.11,.65,.35,.155],[.59,.65,.35,.155],
                                    [.11,.315,.35,.155],[.59,.315,.35,.155]]]
 these=[]
 for ax,(model,display) in zip(axes,MODELS.items()):
  ratios=np.array([[stats.loc[model,c,o]/stats.loc[model,c,'analytical'] for c in CASES] for o in ['analytical',objective]])
  im=ax.imshow(ratios,cmap=cmap,norm=Normalize(1,3),aspect='auto',interpolation='nearest')
  for i,o in enumerate(['analytical',objective]):
   for j,c in enumerate(CASES):
    runs=data[(data.model==model)&(data.case==c)&(data.objective==o)]
    mesh=runs.selected_mesh.iloc[0]; ratio=ratios[i,j]
    if i==0: ax.add_patch(Rectangle((j-.48,i-.47),.96,.94,fill=False,edgecolor='#24846A',linewidth=1.9))
    number=f'{ratio:.3f}' if ratio<1 else f'{ratio:.2f}'
    ax.text(j,i,mesh.replace('x','×')+'\n'+number+'×',ha='center',va='center',fontsize=11.8,linespacing=1.35,
            color='#145943' if i==0 else '#202A35',fontweight='bold' if i==0 else 'normal')
    these.append(dict(heuristic=objective,model=model,case=c,selector=o,mesh=mesh,
                      median_ms=float(stats.loc[model,c,o]),relative_to_auto=float(ratio),
                      min_ms=float(runs.timed_phase_proxy_ms.min()),max_ms=float(runs.timed_phase_proxy_ms.max()),
                      sampling='default' if model=='qwen' else 'host',run_ids=list(runs.id)))
  labels=[]
  for c in CASES:
   row=data[data.case.eq(c)].iloc[0]; length={128:'128',2048:'2K',8192:'8K',16384:'16K'}[int(row.prompt_tokens)]
   labels.append(f'S={length}\nD={int(row.decode_steps)}\nB={int(row.batch)}')
  ax.set_xticks(range(7),labels,fontsize=10)
  ax.set_yticks([0,1],['AUTO','Memory-\nfirst' if objective=='memory_first' else label],fontsize=11.5)
  ax.tick_params(length=0,pad=7)
  ax.set_xticks(np.arange(-.5,7),minor=True);ax.set_yticks(np.arange(-.5,2),minor=True)
  ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',length=0)
  for spine in ax.spines.values():spine.set_visible(False)
  ax.set_title(display,pad=12,fontsize=16)
 cax=fig.add_axes([.95,.315,.01,.49]); cb=fig.colorbar(im,cax=cax,ticks=[1,1.5,2,2.5,3])
 cb.ax.set_yticklabels(['1.0×','1.5×','2.0×','2.5×','3.0×']);cb.ax.tick_params(labelsize=9,pad=2)
 fig.savefig(OUT/(objective+'.png'),dpi=200);fig.savefig(OUT/(objective+'.pdf'));plt.close(fig)
 records.extend(these)
 s=p.slides.add_slide(exemplar.slide_layout)
 for sh in list(s.shapes):s.shapes._spTree.remove(sh._element)
 for sh in exemplar.shapes:
  el=deepcopy(sh._element)
  for blip in el.xpath('.//a:blip'):
   key='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed'; rel=exemplar.part.rels[blip.get(key)]
   blip.set(key,s.part.relate_to(rel.target_part,rel.reltype))
  s.shapes._spTree.insert_element_before(el,'p:extLst')
 pic=next(sh for sh in s.shapes if sh.shape_type==13); geometry=(pic.left,pic.top,pic.width)
 pic._element.getparent().remove(pic._element)
 pic=s.shapes.add_picture(str(OUT/(objective+'.png')),*geometry[:2],width=geometry[2])
 # Put chart behind the editable narrative, using its original full-slide geometry.
 tree=s.shapes._spTree;tree.remove(pic._element);tree.insert(2,pic._element)
 assert abs(pic.width/pic.height-pic.image.size[0]/pic.image.size[1])<1e-6
 pic.name=objective+'-four-model-mesh-comparison'
 pic._element.nvPicPr.cNvPr.set('descr',label+' and AUTO: four model panels; each cell gives the measured chosen mesh and median timed-phase cost divided by AUTO. Qwen default sampling; other models host.')
 texts=[sh for sh in s.shapes if sh.has_text_frame]
 content=[label+' versus AUTO: mesh choices across all models',
          'Each cell: chosen mesh, then median time / AUTO median · lower is faster · green border = AUTO',
          ('Memory-first selects 1×1 in all 28 cases; AUTO adapts its mesh to the model and workload.' if objective=='memory_first' else
           'Max-TP selects 2×2 in all 28 cases; AUTO has lower recorded median time throughout.'),
          'Sampling note: Qwen uses default sampling (host fallback allowed); all other models use forced host sampling.\n'
          'Qwen AUTO uses the newer calibrated backend; heuristic runs use the prior backend. Three repeats per cell; ratios rounded.\n'
          'DP disabled. Timed proxy = B × TTFT + (D−1) × decode ms; excludes compilation and first decode. S / D / B = prompt / decode / batch.']
 assert len(texts)==4
 for sh,value in zip(texts,content):
  tf=sh.text_frame; template=deepcopy(tf.paragraphs[0]._p.get_or_add_pPr()); tf.clear()
  tf.word_wrap=True;tf.auto_size=MSO_AUTO_SIZE.NONE;tf.vertical_anchor=MSO_ANCHOR.TOP
  for i,line in enumerate(value.split('\n')):
   par=tf.paragraphs[0] if i==0 else tf.add_paragraph();par.text=line
   old=par._p.find('{http://schemas.openxmlformats.org/drawingml/2006/main}pPr')
   if old is not None:par._p.remove(old)
   par._p.insert(0,deepcopy(template))
 texts[0].text_frame.paragraphs[0].font.size=Pt(23)
 texts[1].text_frame.paragraphs[0].font.size=Pt(12.5)
 for par in texts[3].text_frame.paragraphs:par.font.size=Pt(9.8)
 s.notes_slide.notes_text_frame.text=(
  'New four-model '+label+' slide, matching the palette and workload order of slide 19. '
  'Normalization differs explicitly: measured selector median / actual AUTO execution median in the same model/workload. '
  'Only measured AUTO and heuristic configurations appear; this is not an exhaustive forced-mesh sweep. '
  'Each selector has three successful repeats per workload; 168 comparison entries, including reused historical AUTO entries. '
  'Qwen default sampling means FORCE_HOST_SAMPLING unset, with host fallback permitted. All other models forced-host sampling. '
  'Qwen AUTO is phase-calibrated; heuristics use the prior frozen backend. This is a versioned empirical comparison, not a selector-only ablation. '
  'Medians are calculated after B*TTFT+(D-1)*decode_ms per run. First decode and compilation excluded; this is not full request latency. '
  'Same-mesh Llama1B memory-first short cases differ from AUTO by less than 0.5%; repeated samples are not interleaved. '
  'No Gemma data and no new hardware runs. Sources: '+json.dumps(provenance)+'\nPlotted measurements:\n'+json.dumps(these,indent=2))
 a=next(o for o in originals if any(sh.has_text_frame and sh.text.startswith(anchor) for sh in o.shapes))
 additions[a.slide_id]=s.slide_id
 plans.append(dict(slide_id=s.slide_id,title=content[0],after_original_slide_id=a.slide_id,exemplar_id=exemplar.slide_id))
entries={int(e.get('id')):e for e in p.slides._sldIdLst};order=[]
for s in originals:
 order.append(s.slide_id)
 if s.slide_id in additions:order.append(additions[s.slide_id])
for e in list(p.slides._sldIdLst):p.slides._sldIdLst.remove(e)
for sid in order:p.slides._sldIdLst.append(entries[sid])
out=OUT/'tt_mapper_workshop.updated.pptx';p.save(out)
check=Presentation(out);assert len(check.slides)==len(originals)+2
for s in check.slides:
 if s.slide_id in original_xml:
  assert s._element.xml==original_xml[s.slide_id]
  assert s.notes_slide.notes_text_frame.text==original_notes[s.slide_id]
assert [s.slide_id for s in check.slides if s.slide_id in original_xml]==[s.slide_id for s in originals]
with zipfile.ZipFile(out) as z:assert z.testzip() is None
for item in plans:item['slide_number']=order.index(item['slide_id'])+1
qa=Presentation(out)
for s in qa.slides:s._element.set('show','1')
qa.save(OUT/'qa-all-slides.pptx')
audit=dict(original_count=len(originals),output_count=len(check.slides),new_slides=plans,
           original_slides_and_notes_unchanged=True,provenance=provenance,
           source_sha256=hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
           output_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(OUT/'plot_data.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(audit,indent=2))
