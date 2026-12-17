"""Insert one matching heatmap after current slide18; keep every existing slide intact."""
from pathlib import Path
from copy import deepcopy
import json,hashlib,shutil,zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap,Normalize
from matplotlib.patches import Rectangle
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN,MSO_AUTO_SIZE,MSO_ANCHOR

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
CASES=['short','short_long_output','medium','long','very_long','long_short_output','batch4']
MESHES=['1x1','1x2','2x2','1x4']
sources={
 'llama_host':ROOT/'experiments/long_context_figures_20261026/data/results.csv',
 'qwen_default':ROOT/'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv',
}
frames={};provenance={}
for name,path in sources.items():
 dest=OUT/(name+'.csv');shutil.copy2(path,dest)
 frame=pd.read_csv(dest);frame=frame[frame.model.eq('llama' if name=='llama_host' else 'qwen')].copy()
 assert len(frame)==105 and frame.status.eq('ok').all()
 assert frame.groupby(['case','variant']).size().eq(3).all()
 assert frame.groupby(['case','variant']).selected_mesh.nunique().eq(1).all()
 np.testing.assert_allclose(frame.timed_phase_proxy_ms,frame.batch*frame.ttft_ms+(frame.decode_steps-1)*frame.decode_ms)
 frames[name]=frame
 provenance[name]=dict(source=str(path.relative_to(ROOT)),sha256=hashlib.sha256(dest.read_bytes()).hexdigest())
assert frames['qwen_default'].sampling_policy.eq('default').all()
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':14,'axes.titlesize':19,'axes.labelsize':15,
 'xtick.labelsize':13,'ytick.labelsize':13,'axes.spines.top':False,'axes.spines.right':False,
 'axes.edgecolor':'#777777','text.color':'#202A35','axes.labelcolor':'#202A35',
 'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
fig=plt.figure(figsize=(13.333333,7.5))
axes=[fig.add_axes([.14,.315,.33,.44]),fig.add_axes([.60,.315,.33,.44])]
cmap=LinearSegmentedColormap.from_list('mesh_slowdown',['#EFF8F2','#DEE9ED','#FBD9AD','#CD897C'])
records=[]
for ax,(name,display) in zip(axes,[('llama_host','Llama-3.1-8B (host)'),('qwen_default','Qwen2.5-7B (default)')]):
 frame=frames[name];stats=frame.groupby(['case','variant']).timed_phase_proxy_ms.median()
 vals=np.array([[stats.loc[case,mesh]/min(stats.loc[case,m] for m in MESHES) for case in CASES] for mesh in MESHES])
 choices=[frame[(frame.case==case)&(frame.variant=='auto')].selected_mesh.iloc[0] for case in CASES]
 best=[min(MESHES,key=lambda m:stats.loc[case,m]) for case in CASES]
 im=ax.imshow(vals,cmap=cmap,norm=Normalize(1,3),aspect='auto',interpolation='nearest')
 for i,mesh in enumerate(MESHES):
  for j,case in enumerate(CASES):
   selected=choices[j]==mesh
   mark='†' if name=='qwen_default' and case=='long' and selected else ''
   if selected:ax.add_patch(Rectangle((j-.48,i-.48),.96,.96,fill=False,edgecolor='#24846A',linewidth=2.3))
   ax.text(j,i,f'{vals[i,j]:.2f}×'+('\nAUTO'+mark if selected else ''),ha='center',va='center',fontsize=12,
           linespacing=1.4,color='#145943' if selected else '#202A35',fontweight='bold' if selected else 'normal')
   records.append(dict(dataset=name,case=case,mesh=mesh,median_ms=float(stats.loc[case,mesh]),relative_to_best=float(vals[i,j]),selected=bool(selected)))
 labels=[]
 for case in CASES:
  row=frame[frame.case.eq(case)].iloc[0];length={128:'128',2048:'2K',8192:'8K',16384:'16K'}[int(row.prompt_tokens)]
  labels.append(f'S={length}\nD={int(row.decode_steps)}\nB={int(row.batch)}')
 ax.set_xticks(range(7),labels,fontsize=11)
 ax.set_yticks(range(4),['1×1 (1 chip)','1×2 (2 chips)','2×2 (4 chips)','1×4 (4 chips)'],fontsize=11.5)
 ax.tick_params(axis='both',length=0,pad=8);ax.set_xticks(np.arange(-.5,7),minor=True);ax.set_yticks(np.arange(-.5,4),minor=True)
 ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='minor',bottom=False,left=False)
 for spine in ax.spines.values():spine.set_visible(False)
 ax.set_title(display,pad=14,fontsize=18)
 assert sum(a==b for a,b in zip(choices,best))==(7 if name=='llama_host' else 6)
cax=fig.add_axes([.941,.315,.014,.44])
fig.colorbar(im,cax=cax,ticks=[1,1.5,2,2.5,3]).ax.set_yticklabels(['1.0×','1.5×','2.0×','2.5×','3.0×'])
fig.savefig(OUT/'heatmap.png',dpi=200);fig.savefig(OUT/'heatmap.pdf');plt.close(fig)

p=Presentation(OUT/'drive-before.pptx');originals=list(p.slides);exemplar=originals[17]
assert len(originals)==31
original_xml={s.slide_id:s._element.xml for s in originals}
original_notes={s.slide_id:s.notes_slide.notes_text_frame.text for s in originals}
assert len(exemplar.shapes)==1 and exemplar.shapes[0].shape_type==13
s=p.slides.add_slide(exemplar.slide_layout)
for sh in list(s.shapes):s.shapes._spTree.remove(sh._element)
for sh in exemplar.shapes:
 el=deepcopy(sh._element)
 for blip in el.xpath('.//a:blip'):
  key='{http://schemas.openxmlformats.org/officeDocument/2006/relationships}embed';rel=exemplar.part.rels[blip.get(key)]
  blip.set(key,s.part.relate_to(rel.target_part,rel.reltype))
 s.shapes._spTree.insert_element_before(el,'p:extLst')
old=s.shapes[0];geometry=(old.left,old.top,old.width,old.height);old._element.getparent().remove(old._element)
pic=s.shapes.add_picture(str(OUT/'heatmap.png'),geometry[0],geometry[1],width=geometry[2])
assert abs(pic.width/pic.height-pic.image.size[0]/pic.image.size[1])<1e-6
pic.name='slide19-qwen-default-mesh-selection'
pic._element.nvPicPr.cNvPr.set('descr','Slide18-style mesh heatmap: prior Llama host data, new phase-calibrated Qwen default-sampling data. Green boxes identify AUTO choices.')
def box(text,x,y,w,h,size,bold=False,color='202A35',align=PP_ALIGN.LEFT):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame;tf.clear();tf.word_wrap=True;tf.auto_size=MSO_AUTO_SIZE.NONE;tf.vertical_anchor=MSO_ANCHOR.TOP
 tf.margin_left=tf.margin_right=tf.margin_top=tf.margin_bottom=0
 for i,line in enumerate(text.split('\n')):
  par=tf.paragraphs[0] if i==0 else tf.add_paragraph();par.text=line;par.font.name='DejaVu Sans';par.font.size=Pt(size)
  par.font.bold=bold;par.font.color.rgb=RGBColor.from_string(color);par.alignment=align;par.space_before=Pt(0);par.space_after=Pt(3)
 return sh
box('Mesh selection with Qwen default sampling',.867,.34,11.9,.48,24,True)
box('Each column is one workload · median time / fastest forced-mesh median · lower is faster',.867,.83,11.9,.35,13,color='52606D')
box('Green border + AUTO = selected mesh. Llama: 7/7 exact winners; Qwen: 6/7 exact, 7/7 within 1%.',.65,6.10,12.1,.35,13,True,'145943',PP_ALIGN.CENTER)
box('† Qwen at 8K: 1×2 is 1.92 ms (0.034%) above 2×2; observed ranges overlap. Ratios are rounded.\n'
    'Three forced runs per cell; proxy = B × TTFT + (D−1) × decode ms. Compilation and first decode iteration excluded.\n'
    'Llama retains the host-sampling run from slide 18; Qwen uses the fresh default-policy, phase-calibrated sweep. DP disabled.',
    .867,6.65,11.8,.68,10.5,color='52606D')
s.notes_slide.notes_text_frame.text=('Requested new slide19 matching slide18. Llama-3.1-8B panel retains original forced-host sampling data. '
 'Qwen2.5-7B panel replaces old forced-host data with completed phase-calibrated default-sampling runs, FORCE_HOST_SAMPLING unset, host fallback allowed. '
 'Panels are separate within-model normalizations, not a controlled sampling-only or cross-model comparison. '
 'Both datasets have105successes=7workloads×5variants×3repeats. AUTO selections are read from the AUTO runs; every heatmap value is a forced-mesh median divided by the best forced median in that workload. '
 'Same workload order and color scale as slide18. Llama exact7/7;Qwen exact6/7,within1%7/7. Qwen8K gap1.92ms=.03432175%; this cell rounds1.00x but is not the exact minimum. '
 'Three repetitions do not establish statistical equivalence. Timed proxy B*TTFT+(D-1)*decode_ms excludes compilation and first decode iteration. '
 'No new experiments were run for this slide. Sources: '+json.dumps(provenance)+'\nExact plotted values:\n'+json.dumps(records,indent=2))
entries=list(p.slides._sldIdLst);entry=entries[-1];p.slides._sldIdLst.remove(entry);p.slides._sldIdLst.insert(18,entry)
assert p.slides[18].slide_id==s.slide_id
out=OUT/'tt_mapper_workshop.updated.pptx';p.save(out)
check=Presentation(out);assert len(check.slides)==32
assert [slide.slide_id for slide in check.slides if slide.slide_id!=s.slide_id]==[slide.slide_id for slide in originals]
for slide in check.slides:
 if slide.slide_id in original_xml:
  assert slide._element.xml==original_xml[slide.slide_id]
  assert slide.notes_slide.notes_text_frame.text==original_notes[slide.slide_id]
with zipfile.ZipFile(out) as z:assert z.testzip() is None
qa=Presentation(out)
for slide in qa.slides:slide._element.set('show','1')
qa.save(OUT/'qa-all-slides.pptx')
audit=dict(original_count=31,output_count=32,new_slide_number=19,new_slide_id=s.slide_id,exemplar_slide_number=18,
           all_original_slides_and_notes_unchanged=True,source_sha256=hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
           output_sha256=hashlib.sha256(out.read_bytes()).hexdigest(),provenance=provenance,
           design='Duplicate current slide18; replace chart media, preserve chart geometry/scale/workload order; editable new title/captions.')
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');(OUT/'plot_data.json').write_text(json.dumps(records,indent=2)+'\n')
print(json.dumps(audit,indent=2))
