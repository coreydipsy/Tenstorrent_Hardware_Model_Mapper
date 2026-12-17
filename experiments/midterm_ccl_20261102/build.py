from pathlib import Path
from copy import deepcopy
import json,hashlib,zipfile
from pptx import Presentation
from pptx.util import Pt
from pptx.enum.text import MSO_AUTO_SIZE,MSO_ANCHOR

OUT=Path(__file__).resolve().parent
p=Presentation(OUT/'drive-before.pptx');originals=list(p.slides)
exemplar=next(s for s in originals if any(sh.has_text_frame and sh.text.startswith('Fabric Level Changes') for sh in s.shapes))
divider=next(s for s in originals if any(sh.has_text_frame and sh.text=='Auto-CCL' for sh in s.shapes))
before_xml={s.slide_id:s._element.xml for s in originals}
before_notes={s.slide_id:s.notes_slide.notes_text_frame.text for s in originals}
s=p.slides.add_slide(exemplar.slide_layout)
for sh in list(s.shapes):s.shapes._spTree.remove(sh._element)
for sh in exemplar.shapes:
 assert sh.has_text_frame
 s.shapes._spTree.insert_element_before(deepcopy(sh._element),'p:extLst')
def replace(par,text):
 par.runs[0].text=text
 for run in list(par.runs)[1:]:run._r.getparent().remove(run._r)
replace(s.shapes[0].text_frame.paragraphs[0],'CCL: Problem + Solution')
tf=s.shapes[1].text_frame;templates=[deepcopy(pa._p) for pa in tf.paragraphs]
for pa in list(tf.paragraphs):tf._txBody.remove(pa._p)
content=[
 ('Problem',0),
 ('Chips must exchange data when a model is split across them.',1),
 ('Each model split and machine needs different communication.',1),
 ('Solution',0),
 ('Auto-CCL derives the exchanges from the chosen model split.',1),
 ('It selects the links and communication pattern automatically.',1),
]
for i,(text,template) in enumerate(content):
 tf._txBody.append(deepcopy(templates[template]));par=tf.paragraphs[-1];replace(par,text)
 if i==3:par.space_before=Pt(20)
tf.auto_size=MSO_AUTO_SIZE.NONE;tf.word_wrap=True;tf.vertical_anchor=MSO_ANCHOR.TOP
s.notes_slide.notes_text_frame.text=(
 'High-level Auto-CCL overview requested as CCL: Problem + Solution. '
 'CCL refers to the collective communication layer used to exchange data among model shards. '
 'Problem: communication requirements change with tensor placement and available physical links. '
 'Solution: derive collectives from sharding, choose topology and link counts from hardware availability, '
 'and make axis-generic operations no-ops when no transfer is required. '
 'Grounded in the existing Fabric Level Changes and Runtime Level Changes slides. '
 'This is a conceptual summary; it does not assert new performance measurements. '
 'Design: duplicate slide ID '+str(exemplar.slide_id)+'; preserve native title/body geometry and Arial styles; '
 'replace all text with two headers and four native bullets. No source media slots exist.')
entry=p.slides._sldIdLst[-1];p.slides._sldIdLst.remove(entry)
index=[o.slide_id for o in originals].index(divider.slide_id)+1;p.slides._sldIdLst.insert(index,entry)
out=OUT/'project_midterm_update.updated.pptx';p.save(out)
check=Presentation(out);assert len(check.slides)==len(originals)+1
assert [x.slide_id for x in check.slides if x.slide_id!=s.slide_id]==[x.slide_id for x in originals]
for slide in check.slides:
 if slide.slide_id in before_xml:
  assert slide._element.xml==before_xml[slide.slide_id]
  assert slide.notes_slide.notes_text_frame.text==before_notes[slide.slide_id]
for pa in check.slides[index].shapes[1].text_frame.paragraphs:assert pa.text.strip()
with zipfile.ZipFile(out) as z:assert z.testzip() is None
qa=Presentation(out)
for slide in qa.slides:slide._element.set('show','1')
qa.save(OUT/'qa-output.pptx')
audit=dict(original_count=len(originals),output_count=len(check.slides),new_slide_number=index+1,new_slide_id=s.slide_id,
           exemplar_id=exemplar.slide_id,original_slides_and_notes_unchanged=True,
           source_sha256=hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
           output_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit))
