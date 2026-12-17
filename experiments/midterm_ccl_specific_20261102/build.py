from pathlib import Path
import json,hashlib,zipfile
from pptx import Presentation

OUT=Path(__file__).resolve().parent
p=Presentation(OUT/'drive-before.pptx');originals=list(p.slides)
target=next(s for s in originals if any(sh.has_text_frame and sh.text=='CCL: Problem + Solution' for sh in s.shapes))
before={s.slide_id:(s._element.xml,s.notes_slide.notes_text_frame.text) for s in originals}
body=target.shapes[1].text_frame
content=[
 'Problem',
 'Link counts and topology are hardcoded per model / mesh.',
 'Collective calls and axes are also manually placed.',
 'Solution',
 'Derive collective calls and axes from the chosen sharding.',
 'Choose usable link counts and ring / linear topology automatically.',
]
assert len(body.paragraphs)==len(content)
for par,text in zip(body.paragraphs,content):
 assert par.runs
 par.runs[0].text=text
 for run in list(par.runs)[1:]:run._r.getparent().remove(run._r)
target.notes_slide.notes_text_frame.text=(
 'Auto-CCL problem and solution, specific to the implementation and user clarification. '
 'Problem: number of communication links, topology, and collective calls/axes are hardcoded for each model and mesh configuration. '
 'Solution: derive collectives and their axes from chosen tensor sharding; automatically choose ring versus linear topology '
 'and usable link counts, accounting for dispatch-only wires. Fabric changes expose all physical Ethernet links as routing planes '
 'and order channels by connector type. Axis-generic all_reduce/all_gather/partition become no-ops for absent or size-one axes. '
 'Details are grounded in the following Fabric Level Changes and Runtime Level Changes slides. '
 'Keep this overview simple: two problem bullets and two solution bullets. Existing slide ID, geometry, native bullet styles, '
 'font sizes, and title are preserved. No new performance claims.')
out=OUT/'project_midterm_update.updated.pptx';p.save(out)
check=Presentation(out);assert [s.slide_id for s in check.slides]==[s.slide_id for s in originals]
for s in check.slides:
 if s.slide_id!=target.slide_id:assert (s._element.xml,s.notes_slide.notes_text_frame.text)==before[s.slide_id]
with zipfile.ZipFile(out) as z:assert z.testzip() is None
qa=Presentation(out)
for s in qa.slides:s._element.set('show','1')
qa.save(OUT/'qa-output.pptx')
audit=dict(slide_count=len(check.slides),updated_slide_id=target.slide_id,
 updated_slide_number=[s.slide_id for s in originals].index(target.slide_id)+1,
 all_other_slides_and_notes_unchanged=True,content=content,
 source_sha256=hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
 output_sha256=hashlib.sha256(out.read_bytes()).hexdigest())
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n');print(json.dumps(audit))
