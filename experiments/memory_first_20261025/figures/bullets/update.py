from pathlib import Path
import sys
sys.path.insert(0,'/tmp/dp-presentation-deps')
from pptx import Presentation
from pptx.util import Inches,Pt
from pptx.dml.color import RGBColor
from pptx.oxml.xmlchemy import OxmlElement
out=Path(__file__).resolve().parent
p=Presentation(out/'before.pptx');old=[s._element.xml for s in p.slides]
idx=next(i for i,s in enumerate(p.slides) if any(sh.has_text_frame and sh.text.startswith('Memory-first heuristic:') for sh in s.shapes))
s=p.slides[idx]
for sh in list(s.shapes):
 if sh.has_text_frame and not sh.text.startswith('Memory-first heuristic:'):s.shapes._spTree.remove(sh._element)
sh=s.shapes.add_textbox(Inches(1.05),Inches(1.45),Inches(11.2),Inches(5.6));sh.name='Memory-first heuristic — editable bullet list'
tf=sh.text_frame;tf.word_wrap=True;tf.margin_left=Pt(0);tf.margin_right=Pt(0);tf.margin_top=Pt(0);tf.margin_bottom=Pt(0)
items=[
'Try the same chip meshes and tensor placements as Auto-Shard',
'Reject plans that are illegal or do not fit in device memory',
'Choose the feasible plan that uses the fewest chips',
'Among equally sized plans, minimize communication bytes ÷ nominal link bandwidth',
'Use no calibrated performance parameters',
'In these tests, every model fits on 1 chip, so the heuristic always chooses 1 chip',
'Auto-Shard estimates runtime, chooses 4 chips and completes the same work sooner'
]
for i,text in enumerate(items):
 para=tf.paragraphs[0] if i==0 else tf.add_paragraph()
 para.text=text;para.level=0;para.font.name='DejaVu Sans';para.font.size=Pt(20);para.font.color.rgb=RGBColor.from_string('238A70' if i>=5 else '202A35');para.space_after=Pt(19);para.line_spacing=1.12
 pp=para._p.get_or_add_pPr();pp.set('marL',str(Inches(.25)));pp.set('indent',str(-Inches(.25)))
 bullet=OxmlElement('a:buChar');bullet.set('char','•');pp.append(bullet)
p.save(out/'tt_mapper_workshop.pptx')
check=Presentation(out/'tt_mapper_workshop.pptx')
for i,xml in enumerate(old):
 if i!=idx:assert check.slides[i]._element.xml==xml
texts=[x for x in check.slides[idx].shapes if x.has_text_frame]
assert len(texts)==2
body=texts[-1];assert len(body.text_frame.paragraphs)==7
for para in body.text_frame.paragraphs:
 assert para._p.pPr.find('{http://schemas.openxmlformats.org/drawingml/2006/main}buChar') is not None
 assert not para.text.endswith('.') and not para.text.startswith('•')
print('Verified: title plus one body text block; 7 native bullet paragraphs; no trailing periods; other slides unchanged')
