from copy import deepcopy
from pathlib import Path
import hashlib
import json

import pandas as pd
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
paths = [ROOT/'experiments/memory_first_20261025/generated/results.csv',
         ROOT/'experiments/max_tp_20261026/generated/results.csv',
         ROOT/'experiments/max_tp_20261026/llama1b/generated/results.csv']
memory, max_tp, small = [pd.read_csv(path) for path in paths]
for data in [memory,max_tp,small]:
    assert data.status.eq('ok').all()
    assert data.groupby(['model','case','objective']).size().eq(3).all()
assert 'llama1b' not in set(memory.model)
assert set(memory.loc[(memory.model=='qwen')&(memory.objective=='memory_first'),'selected_mesh']) == {'1x1'}
for data in [memory,max_tp]:
    assert set(data.loc[(data.model=='qwen')&(data.objective=='analytical'),'selected_mesh']) == {'1x4'}
assert set(max_tp.loc[(max_tp.model=='qwen')&(max_tp.objective=='max_tp'),'selected_mesh']) == {'2x2'}
assert set(small.loc[small.objective=='max_tp','selected_mesh']) == {'2x2'}
short = {'short','medium','short_long_output'}
assert set(small.loc[(small.objective=='analytical')&small.case.isin(short),'selected_mesh']) == {'1x1'}
assert set(small.loc[(small.objective=='analytical')&~small.case.isin(short),'selected_mesh']) == {'1x4'}

p = Presentation(OUT/'drive-before.pptx')
originals = list(p.slides)
original_xml = {s.slide_id:s._element.xml for s in originals}
exemplar = Presentation(OUT/'drive-before-first-fetch.pptx')
source = next(s for s in exemplar.slides if any(sh.has_text_frame and sh.text.startswith('Qwen: measured throughput') for sh in s.shapes))
insert_after = next(s for s in originals if any(sh.has_text_frame and sh.text.startswith('Max-TP heuristic:') for sh in s.shapes))
s = p.slides.add_slide(next(layout for layout in p.slide_layouts if layout.name=='BLANK'))
for sh in list(s.shapes):
    s.shapes._spTree.remove(sh._element)
for sh in source.shapes:
    s.shapes._spTree.insert_element_before(deepcopy(sh._element),'p:extLst')

texts = [sh for sh in s.shapes if sh.has_text_frame]
def replace(sh,text):
    tf=sh.text_frame
    # These exemplar boxes use a single character style per paragraph.
    template=deepcopy(tf.paragraphs[0]._p)
    for par in list(tf._txBody.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}p')):
        tf._txBody.remove(par)
    for line in text.split('\n'):
        par=deepcopy(template);tf._txBody.append(par)
        runs=par.findall('{http://schemas.openxmlformats.org/drawingml/2006/main}r')
        runs[0].find('{http://schemas.openxmlformats.org/drawingml/2006/main}t').text=line
        for run in runs[1:]:par.remove(run)

replace(texts[0],'Which meshes do AUTO and the heuristics choose?')
replace(texts[1],'Qwen2.5-7B and Llama-3.2-1B · heuristic suites use host sampling and DP=1')
table_shape=next(sh for sh in s.shapes if sh.has_table)
table=table_shape.table
for row in list(table._tbl.tr_lst)[4:]:table._tbl.remove(row)
for row in table._tbl.tr_lst:row.remove(row.tc_lst[-1])
grid=table._tbl.tblGrid;grid.remove(grid.gridCol_lst[-1])
widths=[2.1,4.2,1.8,1.8,1.8]
for col,w in zip(table.columns,widths):col.width=Inches(w)
table_shape.top=Inches(1.65)
for row,h in zip(table.rows,[.65,.9,1.0,1.15]):row.height=Inches(h)
rows=[
    ['Model','Workload: prompt → decode tokens','AUTO','Memory-first','Max-TP'],
    ['Qwen2.5-7B','All 7 tested workloads','1×4\n4 chips','1×1\n1 chip','2×2\n4 chips'],
    ['Llama-3.2-1B','128 → 128, 128 → 512,\n2048 → 128; all batch 1','1×1\n1 chip','Not tested','2×2\n4 chips'],
    ['Llama-3.2-1B','8192 → 128, 16384 → 128,\n16384 → 32; all batch 1\n2048 → 128; batch 4','1×4\n4 chips','Not tested','2×2\n4 chips'],
]
for ri,values in enumerate(rows):
    for ci,value in enumerate(values):
        cell=table.cell(ri,ci);cell.text=value;cell.vertical_anchor=MSO_ANCHOR.MIDDLE
        cell.margin_left=cell.margin_right=Inches(.10)
        cell.fill.solid();cell.fill.fore_color.rgb=RGBColor.from_string('2463A6' if ri==0 else ('EDF3F7' if ri%2 else 'FFFFFF'))
        for par in cell.text_frame.paragraphs:
            par.alignment=PP_ALIGN.LEFT if ci==1 and ri>0 else PP_ALIGN.CENTER
            par.font.name='Arial';par.font.size=Pt(14 if ri==0 else (15 if ci==1 else 17))
            par.font.bold=ri==0 or ci>=2
            par.font.color.rgb=RGBColor.from_string('FFFFFF' if ri==0 else ('926019' if value=='Not tested' else '202A35'))
replace(texts[2],'Llama 1B was not included in the memory-first suite; no mesh choice is inferred.')
texts[2].top=Inches(5.75);texts[2].height=Inches(.45)
replace(texts[3],'Qwen’s AUTO choice is the same in both suites. Llama 1B AUTO choices come from the max-TP suite.\nEvery reported choice is consistent across 3 successful repeats per workload. Mesh shape counts TP chips; DP is disabled.')
texts[3].top=Inches(6.35);texts[3].height=Inches(.65)
summary=[]
for path,data in zip(paths,[memory,max_tp,small]):
    selected=data[data.model.isin(['qwen','llama1b'])]
    summary.append({'source':str(path.relative_to(ROOT)),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),
                    'selections':selected.groupby(['model','case','objective','selected_mesh']).size().reset_index(name='successful_repeats').to_dict('records')})
s.notes_slide.notes_text_frame.text=('Measured mesh selections from canonical CSVs. All seven cases: '
    'short 128/128/B1; medium 2048/128/B1; long 8192/128/B1; very_long 16384/128/B1; '
    'short_long_output 128/512/B1; long_short_output 16384/32/B1; batch4 2048/128/B4. '
    'There are no Llama-3.2-1B memory-first measurements. Do not treat Not tested as a predicted mesh.\n'+json.dumps(summary,indent=2))
new_id=s.slide_id
new_entry=p.slides._sldIdLst[-1];p.slides._sldIdLst.remove(new_entry)
idx=originals.index(insert_after)+1;p.slides._sldIdLst.insert(idx,new_entry)
dest=OUT/'tt_mapper_workshop.updated.pptx';p.save(dest)
check=Presentation(dest)
assert len(check.slides)==len(originals)+1
for slide in check.slides:
    if slide.slide_id in original_xml:assert slide._element.xml==original_xml[slide.slide_id]
# A one-slide review file renders the exact added slide, retaining source masters.
qa=Presentation(dest)
for entry in list(qa.slides._sldIdLst):
    if int(entry.get('id'))!=new_id:qa.slides._sldIdLst.remove(entry)
qa.save(OUT/'table-preview.pptx')
audit={'inserted_slide':idx+1,'total_slides':len(check.slides),'all_prior_slides_unchanged':True,
       'source_sha256':hashlib.sha256((OUT/'drive-before.pptx').read_bytes()).hexdigest(),
       'output_sha256':hashlib.sha256(dest.read_bytes()).hexdigest(),'sources':summary}
(OUT/'audit.json').write_text(json.dumps(audit,indent=2)+'\n')
print(json.dumps({k:v for k,v in audit.items() if k!='sources'},indent=2))
