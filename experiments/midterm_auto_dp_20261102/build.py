"""Append a concise Auto-DP section to the user's current midterm deck."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_ANCHOR,MSO_AUTO_SIZE
from pptx.enum.shapes import MSO_SHAPE
from pptx.oxml.xmlchemy import OxmlElement

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
BATCHES=[1,2,4,8,16,32,64,128]
SOURCES={'host_auto':'experiments/global_batch_auto_20261023/measurements.csv',
 'host_reference':'experiments/global_batch_reference_20261023/measurements.csv',
 'qwen_default':'experiments/qwen_sampling_ranking_20261026/generated/dp/results.csv',
 'qwen_validation':'experiments/qwen_sampling_ranking_20261026/generated/dp/validation.json'}
provenance={};data={}
for key,rel in SOURCES.items():
 src=ROOT/rel;dst=OUT/(key+src.suffix);shutil.copy2(src,dst)
 provenance[key]={'source':rel,'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()}
 data[key]=pd.read_csv(dst) if src.suffix=='.csv' else json.loads(dst.read_text())
assert data['qwen_validation']['passed']
host=pd.concat([data['host_auto'],data['host_reference']],ignore_index=True)
host=host[host.model.isin(['llama','phi'])].copy()
q=data['qwen_default'];assert q.sampling_policy.eq('default').all()
allruns=pd.concat([host,q],ignore_index=True)
assert len(allruns)==378 and allruns.status.eq('ok').all() and not allruns.id.duplicated().any()
assert allruns.groupby(['model','global_batch','shape','dp']).size().eq(3).all()
assert (allruns.global_batch==allruns.dp*allruns.micro_batch).all()
autos=pd.concat([data['host_auto'][data['host_auto'].model.isin(['llama','phi'])],q[q.variant.eq('auto')]],ignore_index=True)
stats=allruns.groupby(['model','global_batch','shape','dp']).decode_tok_s.median()
summary=[]
for model in ['llama','phi','qwen']:
 for b in BATCHES:
  runs=autos[autos.model.eq(model)&autos.global_batch.eq(b)]
  assert len(runs)==3 and runs[['shape','dp','micro_batch']].drop_duplicates().shape[0]==1
  row=runs.iloc[0];med=float(runs.decode_tok_s.median());best=float(stats.loc[model,b].max())
  summary.append(dict(model=model,batch=b,mesh=row['shape'],tp=int(np.prod(list(map(int,row['shape'].split('x'))))),
                      dp=int(row.dp),micro_batch=int(row.micro_batch),median_tok_s=med,best_tok_s=best,
                      pct_of_best=100*med/best,candidate_count=len(stats.loc[model,b])))
assert sum(np.isclose(r['pct_of_best'],100) for r in summary)==23
assert min(r['pct_of_best'] for r in summary)>99.81
assert all(r['candidate_count']==1 for r in summary if r['batch']==128)
(OUT/'result_summary.json').write_text(json.dumps(summary,indent=2)+'\n')

p=Presentation(OUT/'drive-before.pptx');originals=list(p.slides);assert len(originals)==4
original_xml={s.slide_id:s._element.xml for s in originals}
original_notes={s.slide_id:s.notes_slide.notes_text_frame.text for s in originals}
plan=[]
def duplicate(exemplar,role,mapping):
 s=p.slides.add_slide(exemplar.slide_layout)
 for sh in list(s.shapes):s.shapes._spTree.remove(sh._element)
 for sh in exemplar.shapes:
  assert sh.shape_type!=13 # Inspected source contains no meaning-bearing media.
  s.shapes._spTree.insert_element_before(deepcopy(sh._element),'p:extLst')
 plan.append({'slide_id':s.slide_id,'role':role,'exemplar_id':exemplar.slide_id,'construction':'duplicate','slot_mapping':mapping})
 return s
def replace_para(par,text):
 assert par.runs
 par.runs[0].text=text
 for r in list(par.runs)[1:]:r._r.getparent().remove(r._r)
def replace_title(s,title):replace_para(s.shapes[0].text_frame.paragraphs[0],title)
def body_lines(s,texts,indices):
 tf=s.shapes[1].text_frame;templates=[deepcopy(pa._p) for pa in tf.paragraphs]
 for pa in list(tf.paragraphs):tf._txBody.remove(pa._p)
 for text,idx in zip(texts,indices):
  tf._txBody.append(deepcopy(templates[idx]));replace_para(tf.paragraphs[-1],text)
 tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=True;tf.vertical_anchor=MSO_ANCHOR.TOP
 return s.shapes[1]
def textbox(s,text,x,y,w,h,size=16,bold=False,color='000000',align=PP_ALIGN.LEFT):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame
 tf.clear();tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=True;tf.vertical_anchor=MSO_ANCHOR.TOP
 tf.margin_top=tf.margin_bottom=tf.margin_left=tf.margin_right=0
 for i,line in enumerate(text.split('\n')):
  pa=tf.paragraphs[0] if i==0 else tf.add_paragraph();pa.text=line
  pa.font.name='Arial';pa.font.size=Pt(size);pa.font.bold=bold;pa.font.color.rgb=RGBColor.from_string(color)
  pa.alignment=align;pa.space_after=Pt(0);pa.space_before=Pt(0)
 return sh
def rectangle(s,x,y,w,h,fill,line='AEB8C3',radius=False):
 sh=s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                       Inches(x),Inches(y),Inches(w),Inches(h))
 sh.fill.solid();sh.fill.fore_color.rgb=RGBColor.from_string(fill)
 sh.line.color.rgb=RGBColor.from_string(line);sh.line.width=Pt(1)
 return sh
def remove_body(s):
 sh=s.shapes[1];sh._element.getparent().remove(sh._element)
common_notes=('Evidence is from completed historical experiments, not new hardware runs. '
 'All measurements use performance precision, trace, fixed 200 requested generation steps, EOS disabled, and max sequence length 1024. '
 'The comparison metric is aggregate decode throughput, excluding prefill and compilation; selection estimates prefill plus decode completion time. '
 'Llama-3.1-8B and Phi-3.5-mini-instruct use forced-host sampling and the original ranking implementation. '
 'Qwen2.5-7B uses the revised default-policy ranking; FORCE_HOST_SAMPLING is unset and normal host fallback is allowed. '
 'These are separate sweeps/versions and are not a controlled cross-model or sampling-only ablation. '
 'There are 42 supported mesh/DP configurations per model, three successful runs each, 378 total included measurements. '
 'Alternative runs force the mesh/DP plan while retaining live attention/MLP placement optimization. '
 'Best means the largest median among the tested candidate plans, not an exhaustive optimum. G128 has one supported candidate. '
 'No Gemma data. Sources: '+json.dumps(provenance))

# 5: Reuse the sparse section divider exactly.
s=duplicate(originals[1],'Auto-DP section divider',{'title':'replace Auto-CCL with Auto-DP'})
replace_title(s,'Auto-DP')
s.notes_slide.notes_text_frame.text='Automatic data parallelism for inference: choose model mesh, replica count, and requests per replica together.'

# 6: The source has no diagram exemplar. Adapt its native title/body family,
# retaining the title and body header, and fill the remaining body region with native shapes.
s=duplicate(originals[2],'High-level TP / DP explanation',{'title':'replace','body':'replace with a concise definition and editable chip diagram'})
replace_title(s,'Auto-DP: split the model or replicate it?')
body=body_lines(s,['TP splits one model; DP runs copies on separate requests.'],[0]);body.height=Inches(.5)
textbox(s,'Example: the same 8 concurrent requests on 4 chips',.44,1.83,9.1,.32,15,color='52606D')
for col,(tp,dp) in enumerate([(4,1),(2,2),(1,4)]):
 x=.48+col*3.15;w=2.74
 textbox(s,f'TP{tp} / DP{dp}',x,2.28,w,.3,18,True,align=PP_ALIGN.CENTER)
 group_width=(w-.09*(dp-1))/dp
 for g in range(dp):
  gx=x+g*(group_width+.09)
  rectangle(s,gx,2.82,group_width,.82,'F2F6FA',radius=True)
  textbox(s,f'Copy {g+1}',gx,2.88,group_width,.2,10,color='52606D',align=PP_ALIGN.CENTER)
  chipw=min(.45,(group_width-.14-(tp-1)*.06)/tp)
  total=tp*chipw+(tp-1)*.06
  for c in range(tp):
   cx=gx+(group_width-total)/2+c*(chipw+.06)
   rectangle(s,cx,3.17,chipw,.28,'2463A6','2463A6')
 textbox(s,f'{dp} '+('copy' if dp==1 else 'copies')+f' × {8//dp} requests',x,3.82,w,.35,16,align=PP_ALIGN.CENTER)
textbox(s,'Global batch = copies × requests per copy',.44,4.35,9.1,.35,18,True,align=PP_ALIGN.CENTER)
textbox(s,'Auto-DP chooses the split. More copies are not always faster.',.44,4.95,9.1,.35,16,align=PP_ALIGN.CENTER)
s.notes_slide.notes_text_frame.text=('Conceptual four-chip example, not a measurement. Each outlined group holds one complete model copy; blue rectangles are chips. '
 'Tensor parallelism splits a model across the chips of one copy. Data parallelism splits independent inference requests across copies. '
 'Global batch 8 is preserved: 1 copy x 8, 2 copies x 4, or 4 copies x 2. Candidate plans may also use fewer than four chips, '
 'as the Qwen result demonstrates. Runtime implementation: models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py, '
 'MeshPlan, global_batch_candidates, dp_plan, select_mesh_plan.')

# 7: Keep the source's header + three native bullet/sub-bullet pairs and typography.
s=duplicate(originals[2],'Simple explanation of selection',{'title':'replace','body':'replace all seven styled paragraphs'})
replace_title(s,'Auto-DP: how the mapper chooses')
body_lines(s,[
 'Choose a serving plan before opening devices:',
 'Enumerate plans for the same global batch',
 'Try model meshes and replica counts; divide requests evenly.',
 'Reject unsupported plans or plans that exceed memory',
 'Check per-copy batch size, sharding, model weights, and KV cache.',
 'Rank estimated time and execute the winner',
 'Estimate prefill + decode compute and communication; sampling matters.',
],[0,1,2,1,2,1,2])
s.notes_slide.notes_text_frame.text=('High-level summary of rank_global_batch/global_batch_candidates/select_mesh_plan. '
 'The implementation enumerates supported per-copy meshes 1x1, 1x2, 2x2, and 1x4 plus executable DP degrees on line parents. '
 'Per-copy batch must divide the global batch and lie in {1,2,4,8,16,32}. Memory checks cover attention/MLP weights and KV cache with reserved headroom. '
 'The analytical model chooses legal tensor placements and estimates completion time for the same workload; it does not benchmark every candidate at runtime. '
 'Default-policy Qwen additionally accounts for runtime padding, mesh-axis reports and host-path replica overhead. '
 'Revised predictions within 1% favor fewer chips, then fewer replicas. Historical Llama/Phi runs predate that rule. '
 'After selection the runtime opens the required parent mesh/submeshes and executes the chosen replica count and per-copy batch. '
 'Sources: models/tt_transformers/tt/auto_shard/cost_model/mesh_selection.py and '
 '/tmp/tt-metal-long-context-runs/models/tt_transformers/tt/auto_shard/cost_model/DP_RANKING.md.')

# 8: Results overview, editable native table within the inspected content family.
s=duplicate(originals[2],'Selected configurations and measured throughput',{'title':'replace','body':'delete bullet frame; replace with native result table and captions'})
replace_title(s,'Auto-DP: choices change with batch size');remove_body(s)
textbox(s,'Each cell: selected TP / DP, then median aggregate decode throughput (tok/s)',.44,1.28,9.1,.38,14,color='52606D')
table=s.shapes.add_table(4,5,Inches(.44),Inches(1.88),Inches(9.1),Inches(2.47)).table
for c,w in zip(table.columns,[2.3,1.7,1.7,1.7,1.7]):c.width=Inches(w)
for row,h in zip(table.rows,[.46,.67,.67,.67]):row.height=Inches(h)
cells=[['Model / sampling','Batch 8','Batch 32','Batch 64','Batch 128']]
for model,name in [('llama','Llama-3.1-8B\nHost sampling'),('phi','Phi-3.5-mini\nHost sampling'),('qwen','Qwen2.5-7B\nDefault sampling')]:
 values=[name]
 for b in [8,32,64,128]:
  r=next(r for r in summary if r['model']==model and r['batch']==b)
  values.append(f"TP{r['tp']} / DP{r['dp']}\n{r['median_tok_s']:,.0f} tok/s")
 cells.append(values)
for i,row in enumerate(cells):
 for j,text in enumerate(row):
  c=table.cell(i,j);c.text=text;c.vertical_anchor=MSO_ANCHOR.MIDDLE
  c.margin_top=c.margin_bottom=Inches(.03);c.margin_left=c.margin_right=Inches(.04)
  c.fill.solid();c.fill.fore_color.rgb=RGBColor.from_string('E6EDF4' if i==0 else ('F5F7F9' if i%2 else 'FFFFFF'))
  for k,pa in enumerate(c.text_frame.paragraphs):
   pa.font.name='Arial';pa.font.size=Pt(13 if i==0 or k==0 else 12);pa.font.bold=i==0 or k==0
   pa.font.color.rgb=RGBColor.from_string('000000' if k==0 else '52606D')
   pa.alignment=PP_ALIGN.LEFT if j==0 else PP_ALIGN.CENTER
textbox(s,'Batches 64 / 128 use 2 / 4 copies to stay within 32 requests per copy.',.44,4.57,9.1,.42,16,True)
textbox(s,'Llama / Phi match the best tested median at all 8 batches; Qwen at 7 of 8 (worst gap: 0.19%).\n'
 'Three repeats per plan. Separate sampling policies / sweeps. Batch 128 has only one supported plan.',
 .44,5.11,9.1,.36,9.5,color='52606D')
s.notes_slide.notes_text_frame.text=common_notes+'\nAll eight batches and exact unrounded results:\n'+json.dumps(summary,indent=2)

# 9: One focused candidate heatmap shows evidence and the small remaining miss.
PLANS=[('1x4',1,'TP4 / DP1  (1×4)'),('2x2',1,'TP4 / DP1  (2×2)'),
       ('1x2',2,'TP2 / DP2'),('1x1',4,'TP1 / DP4'),('1x2',1,'TP2 / DP1'),('1x1',2,'TP1 / DP2'),('1x1',1,'TP1 / DP1')]
values=np.full((7,8),np.nan);selected=set();plotdata=[]
for j,b in enumerate(BATCHES):
 r=next(r for r in summary if r['model']=='qwen' and r['batch']==b)
 for i,(mesh,dp,label) in enumerate(PLANS):
  key=('qwen',b,mesh,dp)
  if key in stats.index:
   values[i,j]=float(stats.loc[key])/r['best_tok_s']*100
   if mesh==r['mesh'] and dp==r['dp']:selected.add((i,j))
   plotdata.append(dict(batch=b,mesh=mesh,dp=dp,median_tok_s=float(stats.loc[key]),percent_of_best=float(values[i,j]),auto=(i,j) in selected))
assert len(plotdata)==42 and len(selected)==8
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'pdf.fonttype':42})
fig=plt.figure(figsize=(9.1,2.85));ax=fig.add_axes([.24,.22,.69,.75])
cmap=plt.get_cmap('Blues').copy();cmap.set_bad('#EFF1F3')
im=ax.imshow(values,cmap=cmap,norm=Normalize(50,100),aspect='auto',interpolation='nearest')
for i in range(7):
 for j in range(8):
  if np.isfinite(values[i,j]):
   ax.text(j,i,f'{values[i,j]:.1f}%'+('*' if (i,j) in selected else ''),ha='center',va='center',fontsize=9.3,
           color='white' if values[i,j]>=78 else '#202A35',fontweight='bold' if (i,j) in selected else 'normal')
   if (i,j) in selected:ax.add_patch(Rectangle((j-.47,i-.46),.94,.92,fill=False,edgecolor='#37BB8B',linewidth=2))
  else:ax.text(j,i,'—',ha='center',va='center',color='#8A939D',fontsize=12)
ax.set_xticks(range(8),BATCHES);ax.set_yticks(range(7),[x[2] for x in PLANS],fontsize=10)
ax.tick_params(length=0,pad=6);ax.set_xlabel('Global batch (concurrent requests)',labelpad=6,fontsize=10.5)
ax.set_xticks(np.arange(-.5,8),minor=True);ax.set_yticks(np.arange(-.5,7),minor=True)
ax.grid(which='minor',color='white',linewidth=1.2);ax.tick_params(which='minor',length=0)
for sp in ax.spines.values():sp.set_visible(False)
cax=fig.add_axes([.945,.22,.014,.75]);cb=fig.colorbar(im,cax=cax,ticks=[50,75,100]);cb.ax.tick_params(labelsize=8,pad=2)
fig.savefig(OUT/'qwen_candidates.png',dpi=220);fig.savefig(OUT/'qwen_candidates.pdf');plt.close(fig)
s=duplicate(originals[2],'Qwen default-policy candidate results',{'title':'replace','body':'delete bullet frame; replace with candidate chart and native captions'})
replace_title(s,'Auto-DP: Qwen default sampling');remove_body(s)
textbox(s,'Decode throughput as % of the best tested plan at the same batch; higher is better',.44,1.28,9.1,.35,13,color='52606D')
pic=s.shapes.add_picture(str(OUT/'qwen_candidates.png'),Inches(.44),Inches(1.82),width=Inches(9.1))
assert abs(pic.width/pic.height-pic.image.size[0]/pic.image.size[1])<1e-6
pic._element.nvPicPr.cNvPr.set('descr','Qwen default-sampling candidate heatmap; all 42 plans have three successful measurements. Green outline and asterisk mark AUTO. Grey means unsupported. AUTO worst gap 0.1884% at batch 16.')
textbox(s,'AUTO is within 0.19% of the best at every tested batch.',.44,4.65,9.1,.35,18,True)
textbox(s,'Green outline + * = AUTO. Grey = unsupported. 42 plans × 3 repeats = 126 successful runs.\n'
 'Default sampling permits host fallback. At batch 16, 1×2 trails 2×2 by 0.19%; batch 128 has only one plan.',
 .44,5.13,9.1,.35,9.5,color='52606D')
s.notes_slide.notes_text_frame.text=common_notes+('\nQwen auto chooses 1x2/DP1 for batches 1–32, 1x2/DP2 at 64, 1x1/DP4 at 128. '
 'Exact measured winner at 7 of 8 batches; at G16 auto median 519.25 versus 520.23 tok/s, gap 0.188378%. '
 'Three repetitions have overlapping observed ranges; the 1x2 choice wins two same-index repetitions, so do not claim a reliable 2x2 advantage. '
 'Color scale is 50–100%, with numeric cell values shown. Each column is normalized independently. '
 'Sampling and backend version differ from historical host-policy Qwen results, which are not included.\nExact plotted data:\n')+json.dumps(plotdata,indent=2)

out=OUT/'project_midterm_update.updated.pptx';p.save(out)
check=Presentation(out);assert len(check.slides)==9
for s in list(check.slides)[:4]:
 assert s._element.xml==original_xml[s.slide_id]
 assert s.notes_slide.notes_text_frame.text==original_notes[s.slide_id]
issues=[]
for s in list(check.slides)[4:]:
 for sh in s.shapes:
  assert sh.left>=0 and sh.top>=0 and sh.left+sh.width<=check.slide_width+200 and sh.top+sh.height<=check.slide_height+200
  if sh.has_text_frame:
   for pa in sh.text_frame.paragraphs:
    if pa._p.xpath('./a:pPr/a:buChar') and not pa.text.strip():issues.append({'slide':s.slide_id,'empty_bullet':True})
assert not issues
with zipfile.ZipFile(out) as z:assert z.testzip() is None
qa=Presentation(out)
for s in qa.slides:s._element.set('show','1')
qa.save(OUT/'qa-output.pptx')
for item in plan:item['slide_number']=next(i for i,s in enumerate(check.slides,1) if s.slide_id==item['slide_id'])
audit=dict(original_count=4,output_count=9,original_slides_and_notes_unchanged=True,plan=plan,
           provenance=provenance,source_sha256=hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
           output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),structural_issues=issues,
           style={'canvas':'10 x 5.625 inches','font':'Arial','title':'source native title style (28 pt bold)',
                  'body':'source native 18 pt / 14 pt bullet hierarchy','section':'source 52 pt centered title',
                  'new_diagram_and_results':'adapt inspected title/body family; no diagram/chart exemplar exists'})
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(OUT/'plot_data.json').write_text(json.dumps(plotdata,indent=2)+'\n')
print(json.dumps({'slides':9,'new_slides':plan,'sha256':audit['output_sha256']},indent=2))
