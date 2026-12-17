from pathlib import Path
import sys,json,statistics,hashlib
sys.path.insert(0,'/tmp/dp-presentation-deps')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.text import Text
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
from PIL import Image,ImageDraw,ImageFont
OUT=Path(__file__).resolve().parent
rows=list({r['id']:r for r in map(json.loads,(OUT.parents[1]/'generated/results.jsonl').read_text().splitlines())}.values())
models={'llama':'Llama-3.1-8B','qwen':'Qwen2.5-7B','phi':'Phi-3.5-mini'}
cases=['short','medium','long','very_long','short_long_output','long_short_output','batch4']
labels=['128-token\nprompt','2K-token\nprompt','8K-token\nprompt','16K-token\nprompt','Longer output\n128 in, 512 out','Shorter output\n16K in, 32 out','4 requests\n2K in, 128 out']
def median(m,c,o):
 v=[r['timed_phase_proxy_ms'] for r in rows if (r['model'],r['case'],r['objective'])==(m,c,o)]
 assert len(v)==3
 return statistics.median(v)
saved=np.array([[100*(1-median(m,c,'analytical')/median(m,c,'memory_first')) for c in cases] for m in models])
plt.rcParams.update({'font.family':'DejaVu Sans','text.color':'#202A35','axes.labelcolor':'#202A35','pdf.fonttype':42,'svg.fonttype':'none'})
f=plt.figure(figsize=(13.333333,7.5))
f.text(.065,.945,'Auto-Shard finishes sooner by using more chips',fontsize=24,weight='bold',va='top')
f.text(.065,.88,'Cells show % less measured time than memory-first. Bigger percentages = more time saved.',fontsize=14,color='#52606D',va='top')
a=f.add_axes([.18,.425,.77,.34]);a.imshow(saved,cmap='Greens',vmin=0,vmax=70,aspect='auto')
for i in range(3):
 for j in range(7):a.text(j,i,f'{saved[i,j]:.0f}%',ha='center',va='center',fontsize=21,weight='bold',color='white' if saved[i,j]>44 else '#202A35')
a.set_xticks(range(7),labels,fontsize=11);a.set_yticks(range(3),models.values(),fontsize=12);a.tick_params(length=0,pad=9)
for sp in a.spines.values():sp.set_visible(False)
a.set_xticks(np.arange(-.5,7),minor=True);a.set_yticks(np.arange(-.5,3),minor=True);a.grid(which='minor',color='white',linewidth=3);a.tick_params(which='minor',length=0)
f.text(.18,.315,'First four columns: 1 request, 128 output tokens. “in” = prompt tokens; “out” = output tokens.',fontsize=11,color='#52606D')
f.text(.065,.237,'Why: memory-first picks 1 chip because the model fits; Auto-Shard picks 4 chips.',fontsize=15,weight='bold')
f.text(.065,.188,'In these runs, spreading work across 4 chips saves more time than communication adds.',fontsize=14)
h=median('qwen','long_short_output','memory_first')/1000;a_=median('qwen','long_short_output','analytical')/1000
f.text(.065,.137,f'Example: Qwen, 16K prompt + 32 output tokens: {h:.2f} s → {a_:.2f} s, or {saved[1,5]:.0f}% less time.',fontsize=14,color='#238A70',weight='bold')
f.text(.065,.034,'Tradeoff: faster completion uses 4 active chips instead of 1; this is not an energy-efficiency comparison.\nMedian of 3 repeats. Time = prefill + timed decode; excludes compilation and the first decode step.\n42/126 entries reused from long-context. Time saved = 100 × (1 − Auto-Shard median / memory-first median).',fontsize=10.5,color='#52606D',va='bottom',linespacing=1.4)
f.canvas.draw();renderer=f.canvas.get_renderer();w,h=f.canvas.get_width_height()
for t in f.findobj(Text):
 if t.get_visible() and t.get_text().strip():
  b=t.get_window_extent(renderer);assert b.x0>=-1 and b.x1<=w+1 and b.y0>=-1 and b.y1<=h+1,t.get_text()
for ext in ('png','pdf','svg'):f.savefig(OUT/f'heatmap_explained.{ext}',dpi=200)
plt.close(f)

prs=Presentation(OUT/'before.pptx');old=[s._element.xml for s in prs.slides]
idx=next(i for i,s in enumerate(prs.slides) if any(sh.name=='14_memory_first_overview' for sh in s.shapes))
slide=prs.slides[idx];pic=next(sh for sh in slide.shapes if sh.name=='14_memory_first_overview')
box=(pic.left,pic.top,pic.width,pic.height);slide.shapes._spTree.remove(pic._element)
pic=slide.shapes.add_picture(str(OUT/'heatmap_explained.png'),*box);pic.name='14_memory_first_overview'
pic._element.nvPicPr.cNvPr.set('descr','Percent less measured time with Auto-Shard versus memory-first. All models use 4 versus 1 active chips. Bigger percentages mean more time saved. See captions for workloads and example.')
slide.notes_slide.notes_text_frame.text+='\nRevised: each cell reports 100*(1 - median Auto-Shard time / median heuristic time). The comparison measures latency under different selected chip counts, not fixed-resource efficiency. Explanation of compute/communication tradeoff is an interpretation of the measured result.'
blank=next(l for l in prs.slide_layouts if l.name.lower()=='blank')
s=prs.slides.add_slide(blank)
DARK='#202A35';GRAY='#52606D';GREEN='#238A70'
preview=[]
def textbox(text,x,y,w,h,size,color=DARK,bold=False,bullet=False):
 sh=s.shapes.add_textbox(Inches(x),Inches(y),Inches(w),Inches(h));tf=sh.text_frame
 tf.margin_left=Pt(0);tf.margin_right=Pt(0);tf.margin_top=Pt(0);tf.margin_bottom=Pt(0);tf.word_wrap=True
 p=tf.paragraphs[0];p.text=text;p.font.name='DejaVu Sans';p.font.size=Pt(size);p.font.bold=bold;p.font.color.rgb=RGBColor.from_string(color[1:])
 if bullet:
  pp=p._p.get_or_add_pPr();pp.set('marL',str(Inches(.25)));pp.set('indent',str(-Inches(.25)))
  bu=OxmlElement('a:buChar');bu.set('char','•');pp.append(bu)
 preview.append((text,x,y,size,color,bold,bullet))
 return sh
textbox('Memory-first heuristic: choose the fewest chips',.867,.413,11.7,.5,24,bold=True)
textbox('A simple baseline using the same legal plans and execution path as Auto-Shard',.867,.86,11.7,.4,13,GRAY)
bullets=[
 'Try the same chip meshes and tensor placements as Auto-Shard.',
 'Reject plans that are illegal or do not fit in device memory.',
 'Choose the feasible plan that uses the fewest chips.',
 'For ties, minimize communication bytes ÷ nominal link bandwidth.',
 'Use no calibrated performance parameters.'
]
for i,t in enumerate(bullets):textbox(t,1.05,1.65+i*.75,11.2,.62,20,bullet=True)
textbox('In these tests, every model fits on 1 chip → the heuristic always chooses 1 chip.',.867,5.75,11.7,.5,17,GREEN,True)
textbox('Auto-Shard estimates runtime instead; it chooses 4 chips and completes the same work sooner.',.867,6.3,11.7,.55,16)
textbox('Fewest chips is the first priority. Bandwidth only breaks ties between equally sized feasible plans.',.867,7.04,11.7,.3,10.5,GRAY)
s.notes_slide.notes_text_frame.text='The ordering is lexicographic: active chip count first, nominal collective volume/link bandwidth second. Shares Auto-Shard enumerators, legality checks and execution backend. This experiment uses DP=1. Memory feasibility inherits Auto-Shard limitations. Nominal bandwidths are uncalibrated repository cable-class assumptions.'
# Insert explanation immediately before the comparison; preserve all existing relative order.
ids=prs.slides._sldIdLst;element=ids[-1];ids.remove(element);ids.insert(idx,element)
prs.save(OUT/'tt_mapper_workshop.pptx')
check=Presentation(OUT/'tt_mapper_workshop.pptx');assert len(check.slides)==len(old)+1
for j,xml in enumerate(old):
 if j!=idx: assert check.slides[j+(j>=idx)]._element.xml==xml
# Layout preview of native text objects, using the same font, point sizes and coordinates.
im=Image.new('RGB',(1600,900),'white');draw=ImageDraw.Draw(im)
for t,x,y,size,color,bold,bullet in preview:
 font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans'+('-Bold' if bold else '')+'.ttf',round(size*1600/960))
 draw.text((x*120,y*120),('•  ' if bullet else '')+t,font=font,fill=color)
im.save(OUT/'heuristic_layout_preview.png')
(OUT/'changes.json').write_text(json.dumps({'original_slides':len(old),'final_slides':len(check.slides),'inserted_slide':idx+1,'revised_heatmap_slide':idx+2,'time_savings_percent':saved.tolist(),'models':list(models),'cases':cases},indent=2)+'\n')
print('Saved',len(check.slides),'slides; inserted heuristic at',idx+1,'and updated heatmap at',idx+2)
