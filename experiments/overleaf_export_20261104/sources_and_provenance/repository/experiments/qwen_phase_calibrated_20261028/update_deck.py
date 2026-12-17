"""Update completed Qwen default-policy DP and long-context evidence in Drive PPTX."""
from pathlib import Path
from copy import deepcopy
import ast
import hashlib
import json
import shutil
import zipfile

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.colors import LinearSegmentedColormap
import numpy as np
import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
DATA=OUT/'data'; PLOTS=OUT/'plots'
DATA.mkdir(exist_ok=True); PLOTS.mkdir(exist_ok=True)
BASE=OUT/'generated'
from analyze import analyze
validation=analyze()
assert validation['exact_goal_passed'], 'Fresh ranking has unresolved exact-winner misses; investigate before publishing'
source_files={'lc':BASE/'long_context/results.csv','lc_status':BASE/'long_context/status.json',
              'validation':BASE/'long_context/validation.json','calibration':OUT/'calibration.json'}
sources={}
for name,path in source_files.items():
    dest=DATA/(name+path.suffix);shutil.copy2(path,dest)
    sources[name]={'source':str(path.relative_to(ROOT)), 'snapshot':str(dest.relative_to(OUT)),
                   'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
lc=pd.read_csv(DATA/'lc.csv')
CASES=['short','medium','long','very_long','short_long_output','long_short_output','batch4']
LABELS=['S=128\nD=128\nB=1','S=2K\nD=128\nB=1','S=8K\nD=128\nB=1','S=16K\nD=128\nB=1',
        'S=128\nD=512\nB=1','S=16K\nD=32\nB=1','S=2K\nD=128\nB=4']
MESHES=['1x1','1x2','2x2','1x4']
BATCHES=[1,2,4,8,16,32,64,128]
PLANS=[('1x4',1),('2x2',1),('1x2',2),('1x1',4),('1x2',1),('1x1',2),('1x1',1)]
PLAN_LABELS=['TP4 / DP1  (1×4; 4 chips)','TP4 / DP1  (2×2; 4 chips)','TP2 / DP2  (4 chips)',
             'TP1 / DP4  (4 chips)','TP2 / DP1  (2 chips)','TP1 / DP2  (2 chips)','TP1 / DP1  (1 chip)']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':12,'axes.titlesize':15,
 'axes.labelsize':12,'xtick.labelsize':11,'ytick.labelsize':11,'axes.spines.top':False,
 'axes.spines.right':False,'axes.edgecolor':'#7E8993','text.color':'#202A35','axes.labelcolor':'#202A35',
 'figure.facecolor':'white','savefig.facecolor':'white','pdf.fonttype':42})
p=Presentation(OUT/'drive-before.pptx')
originals=list(p.slides);original_xml={s.slide_id:s._element.xml for s in originals}
modified=set();plan=[]
def bytitle(prefix):
    return next(s for s in originals if any(sh.has_text_frame and sh.text.startswith(prefix) for sh in s.shapes))
rank_slide=bytitle('Qwen ranking:')
dp_slide=bytitle('Revised Qwen AUTO')
table_source=bytitle('Long context: AUTO misses')
heatmap_slide=bytitle('Qwen default sampling: long-context selection')
phase_slide=bytitle('Qwen default sampling: prefill versus decode')
def textboxes(s):return [sh for sh in s.shapes if sh.has_text_frame]
def replace_para(par,text):
    assert par.runs
    par.runs[0].text=text
    for run in par.runs[1:]:run.text=''
def replace(sh,text):
    # Preserve the original paragraph/run styling; these boxes have one text style.
    tf=sh.text_frame;template=deepcopy(tf.paragraphs[0]._p)
    for par in list(tf._txBody.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}p')):tf._txBody.remove(par)
    for line in text.split('\n'):
        tf._txBody.append(deepcopy(template));replace_para(tf.paragraphs[-1],line)
def savefig(fig,name):
    fig.savefig(PLOTS/(name+'.png'),dpi=200);fig.savefig(PLOTS/(name+'.pdf'));plt.close(fig)
    return PLOTS/(name+'.png')
def swap_picture(s,path,description):
    old=next(sh for sh in s.shapes if sh.shape_type==13)
    geometry=(old.left,old.top,old.width,old.height);index=s.shapes._spTree.index(old._element)
    old._element.getparent().remove(old._element)
    pic=s.shapes.add_picture(str(path),geometry[0],geometry[1],width=geometry[2])
    assert abs(pic.width/pic.height-pic.image.size[0]/pic.image.size[1])<.00001
    pic.name='qwen-update-20261028::'+path.stem
    pic._element.nvPicPr.cNvPr.set('descr',description)
    s.shapes._spTree.remove(pic._element);s.shapes._spTree.insert(index,pic._element)
def duplicate(source,role):
    if role == 'Long-context mesh selections and measured cost': target=table_source
    elif 'prefill versus decode' in role: target=phase_slide
    else: target=heatmap_slide
    modified.add(target.slide_id)
    plan.append({'slide_id':target.slide_id,'role':role,'method':'replace existing chart/text in place'})
    return target

exact=validation['exact_winners'];near=validation['within_one_percent']
lc_notes=('Fresh phase-calibrated Qwen2.5-7B default-sampling long-context sweep: 105/105 successful runs, '
 '7 workloads × (AUTO + four forced meshes) × three fresh processes. DP disabled, full model, performance precision, '
 'trace, exact original prompts and fixed output lengths, EOS disabled. FORCE_HOST_SAMPLING unset; default policy permits host fallback. '
 'All candidates use the same Auto-Shard backend and the revised cost model, including internal placement selection. '
 'Prior results are not pooled. Coefficients fit only the earlier forced B1,D128,S2048/8192 prefill medians (eight observations, four parameters). '
 'S16384, B4 and D32/512 were held out of parameter fitting. Runtime contains no model-name or case-name winner lookup. '
 'New prefill compute, collective and both-axis utilization costs preserve the 128-token reference and all decode constants. '
 'Fresh reruns validate repeatability on this workload family, not cross-model generalization. '
 'Metric per run: B × printed TTFT + (D−1) × printed decode ms; take the median after per-run summation. '
 'Excludes compilation and first decode iteration; not full request latency. Selection ratio uses matched forced-mesh medians; '
 'separate AUTO runs are shown only in the timing curves. Min–max whiskers are observed ranges, not confidence intervals. '
 f'Exact fastest forced mesh: {exact}/7; selected mesh within 1% of best: {near}/7. '
 'One-percent prediction ties prefer fewer chips. Source: '+sources['lc']['source']+'. Calibration: '+sources['calibration']['source']+'.')
rank_pars=textboxes(rank_slide)[1].text_frame.paragraphs
replace_para(rank_pars[6],f'Long context rerun: 105/105 passed; AUTO {exact}/7 exact winners, {near}/7 within 1%')
rank_slide.notes_slide.notes_text_frame.text=rank_slide.notes_slide.notes_text_frame.text.split('Qwen2.5-7B default-sampling long-context suite:')[0]+'\n'+lc_notes
modified.add(rank_slide.slide_id)

stats=lc.groupby(['case','variant']).agg(mesh=('selected_mesh','first'),n=('id','size'),
     time=('timed_phase_proxy_ms','median'),ttft=('ttft_ms','median'),tpot=('decode_ms','median'))
matrix=np.zeros((4,7));selection=[]
for j,case in enumerate(CASES):
    g=stats.loc[case];forced=g.loc[MESHES];best=forced.time.idxmin();chosen=g.loc['auto','mesh']
    matrix[:,j]=forced.time.to_numpy()/forced.time.min()
    raw=lc[lc.case.eq(case)].iloc[0]
    selection.append({'case':case,'S':int(raw.prompt_tokens),'D':int(raw.decode_steps),'B':int(raw.batch),
        'auto_mesh':chosen,'best_mesh':best,'selected_forced_ms':float(forced.loc[chosen,'time']),
        'best_forced_ms':float(forced.loc[best,'time']),'selected_over_best':float(forced.loc[chosen,'time']/forced.loc[best,'time']),
        'actual_auto_ms':float(g.loc['auto','time'])})
assert sum(r['selected_over_best']<=1.01 for r in selection)==near
assert sum(r['auto_mesh']==r['best_mesh'] for r in selection)==exact

def chart(title,subtitle,fig,name,takeaway,footer,extra_notes=''):
    s=duplicate(dp_slide,title);texts=textboxes(s)
    replace(texts[0],title);replace(texts[1],subtitle);replace(texts[2],takeaway);replace(texts[3],footer)
    swap_picture(s,savefig(fig,name),title+'; '+subtitle)
    s.notes_slide.notes_text_frame.text=lc_notes+'\n'+extra_notes
    return s

# First result slide: every measured forced candidate, with AUTO marked on its selected row.
fig,ax=plt.subplots(figsize=(11.9,4.6));fig.subplots_adjust(left=.145,right=.945,top=.92,bottom=.25)
cmap=LinearSegmentedColormap.from_list('cost',['#E4F1ED','#F3DDB8','#CE8E78'])
im=ax.imshow(matrix,aspect='auto',cmap=cmap,vmin=1,vmax=2.6)
for i,mesh in enumerate(MESHES):
    for j,row in enumerate(selection):
        chosen=row['auto_mesh']==mesh
        ax.text(j,i,f'{matrix[i,j]:.2f}×'+('\nAUTO' if chosen else ''),ha='center',va='center',fontsize=12.5,fontweight='bold' if chosen else 'normal')
        if chosen:ax.add_patch(Rectangle((j-.475,i-.475),.95,.95,fill=False,edgecolor='#238A70',linewidth=2.2))
ax.set_xticks(range(7),LABELS);ax.set_yticks(range(4),['1×1 (1 chip)','1×2 (2 chips)','2×2 (4 chips)','1×4 (4 chips)'])
ax.set_xticks(np.arange(-.5,7,1),minor=True);ax.set_yticks(np.arange(-.5,4,1),minor=True)
ax.grid(which='minor',color='white',linewidth=2);ax.tick_params(which='both',length=0,pad=9)
for spine in ax.spines.values():spine.set_visible(False)
fig.colorbar(im,ax=ax,fraction=.025,pad=.025).set_label('Time / fastest forced mesh')
s1=chart('Qwen default sampling: calibrated mesh selection',
 'Fresh calibrated rerun · 105/105 passed · 7 workloads × 5 configurations × 3 repeats · default sampling',
 fig,'lc_selection',f'AUTO matches the fastest forced mesh in {exact}/7 setups; {near}/7 are within 1%. Both 16K cases select 1×4.',
 'Each column: forced-mesh median timed-phase cost / fastest forced-mesh median. Green border = AUTO choice; 1.00× is best.\n'
 'S = prompt tokens; D = requested decode steps; B = batch. Proxy = B × TTFT + (D−1) × TPOT. Full results and sources in notes.',
 json.dumps(selection,indent=2))

# Second result slide: adapt the existing native table rather than rasterizing the text.
s2=duplicate(table_source,'Long-context mesh selections and measured cost')
texts=textboxes(s2)
replace(texts[0],'Long context: calibrated AUTO selections')
replace(texts[1],'Default sampling · selected-mesh and best-mesh costs use matched forced-run medians')
shape=next(sh for sh in s2.shapes if sh.has_table);table=shape.table
for col,w in zip(table.columns,[3.0,1.5,1.7,1.8,1.8,1.9]):col.width=Inches(w)
for row in table.rows:row.height=Inches(.50)
shape.top=Inches(1.65)
headers=['S / D / B','AUTO\nmesh','Fastest\nmesh','Selected\ncost (s)','Best\ncost (s)','Extra\ncost']
for ri in range(8):
    if ri==0:values=headers
    else:
        r=selection[ri-1]
        values=[f"{r['S']:,} / {r['D']} / {r['B']}",r['auto_mesh'].replace('x','×'),r['best_mesh'].replace('x','×'),
            f"{r['selected_forced_ms']/1000:.3f}",f"{r['best_forced_ms']/1000:.3f}",f"{100*(r['selected_over_best']-1):.2f}%"]
    for ci,value in enumerate(values):
        cell=table.cell(ri,ci);cell.text=value;cell.vertical_anchor=MSO_ANCHOR.MIDDLE
        cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string('2463A6' if ri==0 else ('FFF0C7' if ri and selection[ri-1]['selected_over_best']>1.01 else ('EDF3F7' if ri%2 else 'FFFFFF')))
        for par in cell.text_frame.paragraphs:
            par.alignment=PP_ALIGN.CENTER;par.font.name='Arial';par.font.size=Pt(14 if ri==0 else 15)
            par.font.bold=ri==0 or (ri>0 and selection[ri-1]['selected_over_best']>1.01 and ci==5)
            par.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else '202A35')
replace(texts[2],f'AUTO: 1×4 for both 16K workloads; 1×2 for the other five. Fresh exact winners: {exact}/7.')
texts[2].top=Inches(6.05);texts[2].height=Inches(.40)
replace(texts[3],'S / D / B = prompt tokens / requested decode steps / batch. Extra cost = selected / best − 1.\n'
 'These are forced-mesh medians, not the timings of separate AUTO executions. Three successful repeats per cell.')
texts[3].top=Inches(6.70);texts[3].height=Inches(.55)
s2.notes_slide.notes_text_frame.text=lc_notes+'\n'+json.dumps(selection,indent=2)

# Third result slide: the prefill/decode tradeoff behind the long-context miss.
fig,axes=plt.subplots(1,3,figsize=(11.9,4.6));fig.subplots_adjust(left=.07,right=.99,bottom=.25,top=.86,wspace=.29)
styles={'auto':('#2463A6','o','AUTO'),'1x1':('#A7AFB9','v','Forced 1×1'),
        '1x2':('#D47A24','s','Forced 1×2'),'2x2':('#8E68B8','^','Forced 2×2'),'1x4':('#238A70','D','Forced 1×4')}
for ax,(metric,title,ylabel,scale) in zip(axes,[('timed_phase_proxy_ms','Timed-phase cost','Seconds',.001),
    ('ttft_ms','Prefill / TTFT','Seconds',.001),('decode_ms','Steady-state decode','Milliseconds per token',1)]):
    for variant,(color,marker,label) in styles.items():
        med=[];low=[];high=[]
        for case in CASES[:4]:
            vals=lc[(lc.case==case)&(lc.variant==variant)][metric].to_numpy()*scale
            m=np.median(vals);med.append(m);low.append(m-vals.min());high.append(vals.max()-m)
        ax.errorbar([128,2048,8192,16384],med,yerr=[low,high],label=label,color=color,marker=marker,
            markersize=4,linewidth=1.6,capsize=2,linestyle='--' if variant=='auto' else '-',zorder=5 if variant=='auto' else 2)
    ax.set_title(title,pad=14);ax.set_ylabel(ylabel);ax.set_xticks([128,2048,8192,16384],['128','2K','8K','16K'])
    ax.set_xlabel('Prompt length (tokens)',labelpad=8);ax.set_ylim(bottom=0);ax.grid(axis='y',color='#E3E7EB');ax.set_axisbelow(True)
fig.legend(*axes[0].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.52,.01),ncol=5,frameon=False,fontsize=11)
s3=chart('Qwen default sampling: prefill versus decode',
 'Batch 1 · 128 requested decode steps · default sampling · medians and observed min–max of three repeats',
 fig,'lc_timing','The calibrated model selects 1×4 at 16K, where its prefill advantage outweighs slower decode.',
 'Prefill-only fit: compute, collectives and 2D utilization (2K/8K, B=1). Decode model unchanged.\n'
 '16K, B=4 and alternate output lengths excluded from fitting. All curves use fresh executions.\n'
 'Proxy = TTFT + 127 × TPOT. Compilation and first decode iteration excluded; default policy permits host fallback.',
 lc.groupby(['case','variant'])[['timed_phase_proxy_ms','ttft_ms','decode_ms']].agg(['median','min','max']).to_csv())

new_slides=[]
dest=OUT/'tt_mapper_workshop.updated.pptx';p.save(dest)
check=Presentation(dest)
assert len(check.slides)==len(originals)
for s in check.slides:
    if s.slide_id in original_xml and s.slide_id not in modified:assert s._element.xml==original_xml[s.slide_id]
for s in [rank_slide,heatmap_slide,table_source,phase_slide]:
    content='\n'.join(sh.text for sh in s.shapes if sh.has_text_frame)+'\n'+s.notes_slide.notes_text_frame.text
    assert 'Coverage gate still fails' not in content and '0 of 105' not in content and '125 of 126' not in content
with zipfile.ZipFile(dest) as z:assert z.testzip() is None
audit={'source_sha256':hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
 'output_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'original_slide_count':len(originals),'output_slide_count':len(check.slides),
 'modified_slide_numbers':[i for i,s in enumerate(check.slides,1) if s.slide_id in modified],
 'new_slide_numbers':[i for i,s in enumerate(check.slides,1) if s.slide_id not in original_xml],
 'all_other_slides_unchanged':True,'existing_dp_slide_unchanged':True,'sources':sources,'slide_plan':plan}
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
(OUT/'analysis.json').write_text(json.dumps({'validation':validation,'long_context_selection':selection},indent=2)+'\n')
# Render all slides, including historically hidden slides, using a QA-only copy.
qa=Presentation(dest)
for s in qa.slides:s._element.set('show','1')
qa.save(OUT/'qa-all-slides.pptx')
print(json.dumps({k:v for k,v in audit.items() if k not in ['sources','slide_plan']},indent=2))
