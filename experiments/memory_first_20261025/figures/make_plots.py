"""Generate audited comparison plots and append them to the downloaded workshop deck."""
from pathlib import Path
import json, csv, hashlib, statistics, sys
sys.path.insert(0,'/tmp/dp-presentation-deps')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from matplotlib.lines import Line2D
from pptx import Presentation
from PIL import Image, ImageOps, ImageDraw

OUT=Path(__file__).resolve().parent
SOURCE=OUT.parent/'generated/results.jsonl'
rows=list({r['id']:r for r in map(json.loads,SOURCE.read_text().splitlines())}.values())
assert len(rows)==126 and all(r['status']=='ok' for r in rows)
MODELS={'llama':'Llama-3.1-8B','qwen':'Qwen2.5-7B','phi':'Phi-3.5-mini'}
CASES=['short','short_long_output','medium','long','very_long','long_short_output','batch4']
labels=['128 / 128 / 1','128 / 512 / 1','2K / 128 / 1','8K / 128 / 1','16K / 128 / 1','16K / 32 / 1','2K / 128 / 4']
C={'memory_first':'#8A939D','analytical':'#238A70'}
N={'memory_first':'Memory-first (1 chip)','analytical':'Auto-Shard (4 chips)'}
for r in rows:
 assert r['selected_mesh']==('1x1' if r['objective']=='memory_first' else '1x4')
 assert abs(r['timed_phase_proxy_ms']-(r['batch']*r['ttft_ms']+(r['decode_steps']-1)*r['decode_ms']))<1e-6

def vals(m,c,o,k):
 v=[r[k] for r in rows if (r['model'],r['case'],r['objective'])==(m,c,o)]
 assert len(v)==3
 return np.array(v)

plt.rcParams.update({'font.family':'DejaVu Sans','font.size':13,'axes.titlesize':17,'axes.labelsize':14,
 'xtick.labelsize':12,'ytick.labelsize':12,'axes.spines.top':False,'axes.spines.right':False,
 'text.color':'#202A35','axes.labelcolor':'#202A35','axes.edgecolor':'#777777','pdf.fonttype':42,'svg.fonttype':'none'})
plots=[]
notes='Memory-first uses Auto-Shard candidates, legality and execution, selecting active chip count first and nominal collective bytes/bandwidth second. No calibrated performance constants. All models fit on one active chip for these cases. DP=1, full layers, performance precision, reference backend, host sampling, trace, fixed generation. Three successful repeats per selector/case. 42 matching Llama/Qwen Auto-Shard observations reused from the completed long-context suite; 84 runs measured fresh. Reuse introduces temporal separation. Latest outcome per run ID only; earlier setup failures remain in the JSONL audit log. Timed proxy = batch * printed TTFT + (D-1) * printed decode ms; excludes compilation and the first decode iteration, not full user-visible latency. Whiskers are observed min-max, not confidence intervals.'

def base(title,sub):
 f=plt.figure(figsize=(13.333333,7.5))
 f.text(.065,.945,title,fontsize=24,weight='bold',va='top')
 f.text(.065,.885,sub,fontsize=13,color='#52606D',va='top')
 return f

def save(f,name,footer):
 f.text(.065,.032,footer,fontsize=10.5,color='#52606D',va='bottom',linespacing=1.5)
 f.canvas.draw(); renderer=f.canvas.get_renderer(); w,h=f.canvas.get_width_height()
 for t in f.findobj(Text):
  if t.get_visible() and t.get_text().strip():
   b=t.get_window_extent(renderer)
   assert b.x0>=-1 and b.y0>=-1 and b.x1<=w+1 and b.y1<=h+1, (name,t.get_text(),b.bounds)
 for ext in ('png','pdf','svg'):f.savefig(OUT/f'{name}.{ext}',dpi=200)
 plt.close(f);plots.append(name)

f=base('Memory-first uses fewer chips; Auto-Shard is faster','All 21 model/workload comparisons • three repetitions per selector • matched requests, DP disabled')
a=f.add_axes([.18,.30,.77,.45])
v=np.array([[np.median(vals(m,c,'memory_first','timed_phase_proxy_ms'))/np.median(vals(m,c,'analytical','timed_phase_proxy_ms')) for c in CASES] for m in MODELS])
a.imshow(v,cmap='Blues',vmin=1,vmax=3,aspect='auto')
for i in range(3):
 for j in range(7):a.text(j,i,f'{v[i,j]:.2f}×',ha='center',va='center',fontsize=19,weight='bold',color='white' if v[i,j]>2 else '#202A35')
a.set_yticks(range(3),MODELS.values());a.set_xticks(range(7),labels,fontsize=11)
a.tick_params(length=0,pad=10);a.set_xlabel('Prompt tokens / decode steps / batch',labelpad=12)
for sp in a.spines.values():sp.set_visible(False)
a.set_xticks(np.arange(-.5,7),minor=True);a.set_yticks(np.arange(-.5,3),minor=True);a.grid(which='minor',color='white',linewidth=3);a.tick_params(which='minor',length=0)
f.text(.18,.19,'Cell = median memory-first time / median Auto-Shard time; >1 favors Auto-Shard.',fontsize=13)
f.text(.18,.14,'Every heuristic pick: 1×1 (1 active chip). Every Auto-Shard pick: 1×4 (4 active chips).',fontsize=13,weight='bold')
save(f,'14_memory_first_overview','Time = batch × TTFT + (D − 1) × decode time; compilation and the first decode iteration excluded.\n126 successful entries; 42 Auto-Shard entries reused from long-context. Ratio of medians, not paired speedups.')

context=['short','medium','long','very_long']; xs=np.array([128,2048,8192,16384])
for name,title,metric,ylabel,scale in [
 ('15_memory_first_timed_phase','Memory-first latency grows faster with context','timed_phase_proxy_ms','Timed-phase proxy (s)',1000),
 ('16_memory_first_prefill','Prefill benefits from the larger selected mesh','ttft_ms','Prefill / TTFT (s)',1000),
 ('17_memory_first_decode','Auto-Shard also lowers steady-state decode time','decode_ms','Decode time per token (ms)',1)]:
 f=base(title,'Batch 1 • 128 requested decode steps • same prompts and generation limits • all three models')
 axes=f.subplots(1,3,sharey=True);f.subplots_adjust(left=.085,right=.97,top=.76,bottom=.28,wspace=.14)
 for ax,(m,display) in zip(axes,MODELS.items()):
  for o in C:
   values=[vals(m,c,o,metric)/scale for c in context]
   med=np.array([np.median(v) for v in values]);lo=[min(v) for v in values];hi=[max(v) for v in values]
   ax.errorbar(xs,med,yerr=[med-lo,hi-med],color=C[o],marker='o' if o=='analytical' else 's',linewidth=2.3,capsize=4,markersize=6)
  ax.set_title(display,pad=14);ax.set_xticks([0,4096,8192,12288,16384],['0','4K','8K','12K','16K']);ax.set_xlim(-300,17000);ax.set_ylim(bottom=0);ax.grid(axis='y',color='#E3E7EB');ax.set_axisbelow(True)
 axes[0].set_ylabel(ylabel,labelpad=10)
 f.text(.52,.205,'Prompt length (tokens)',ha='center',fontsize=14)
 f.legend([Line2D([],[],color=C[o],marker='o' if o=='analytical' else 's',linewidth=2.3) for o in C],list(N.values()),loc='lower center',bbox_to_anchor=(.52,.12),ncol=2,frameon=False,fontsize=13)
 footer='Points: median of 3 successful repeats; whiskers: observed min–max (may be smaller than markers).\n'
 footer+=('Proxy = TTFT + 127 × decode time; excludes compilation and first decode iteration. ' if metric=='timed_phase_proxy_ms' else 'Printed timings; compilation excluded. ')
 footer+='Llama/Qwen Auto-Shard data reused.'
 save(f,name,footer)

with (OUT/'plot_data.csv').open('w') as out:
 writer=csv.DictWriter(out,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
prs=Presentation(OUT/'latest.pptx');original=[s._element.xml for s in prs.slides]
blank=next(l for l in prs.slide_layouts if l.name.lower()=='blank')
for name in plots:
 s=prs.slides.add_slide(blank)
 with Image.open(OUT/f'{name}.png') as im:w,h=im.size
 scale=min(prs.slide_width/w,prs.slide_height/h);width=int(w*scale);height=int(h*scale)
 pic=s.shapes.add_picture(str(OUT/f'{name}.png'),(prs.slide_width-width)//2,(prs.slide_height-height)//2,width=width,height=height)
 pic.name=name;pic._element.nvPicPr.cNvPr.set('descr',name.replace('_',' '))
 s.notes_slide.notes_text_frame.text=notes+'\nSource: experiments/memory_first_20261025/generated/results.jsonl'
prs.save(OUT/'tt_mapper_workshop.pptx')
check=Presentation(OUT/'tt_mapper_workshop.pptx')
assert len(check.slides)==len(original)+4
assert [s._element.xml for s in list(check.slides)[:len(original)]]==original
sheet=Image.new('RGB',(1600,900),'#E3E7EB')
for i,name in enumerate(plots):
 with Image.open(OUT/f'{name}.png') as im:sheet.paste(ImageOps.contain(im.convert('RGB'),(790,445)),((i%2)*800+5,(i//2)*450+2))
sheet.save(OUT/'contact_sheet.png')
(OUT/'provenance.json').write_text(json.dumps({'source_sha256':hashlib.sha256(SOURCE.read_bytes()).hexdigest(),'source':str(SOURCE),'successful_entries':len(rows),'reused':sum(r['reused'] for r in rows),'plots':plots,'preserved_slides':len(original),'total_slides':len(check.slides),'notes':notes},indent=2)+'\n')
print('Created four plots and deck:',len(check.slides),'slides; all original slide XML preserved.')
