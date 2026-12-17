"""Package the verified presentation, publication figures, data and provenance."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,hashlib,io,json,os,re,shutil,subprocess,unicodedata,zipfile
from datetime import datetime,timezone
from pptx import Presentation
from PIL import Image
import numpy as np

OUT=Path(__file__).resolve().parent;ROOT=OUT.parents[1]
PKG=OUT/'overleaf_project';SOURCES=OUT/'sources_and_provenance'
DECK=ROOT/'experiments/max_tp_1x4_slides_20261104/drive-verified.pptx'
RENDER=ROOT/'experiments/max_tp_1x4_slides_20261104/render-output'
for name in ['figures','figures_png','figures_svg','slides_pdf','slides_png','embedded_images','data','notes','presentation']:(PKG/name).mkdir(parents=True,exist_ok=True)
SOURCES.mkdir(exist_ok=True)
provenance=[]
def copy(src,dst):
 src=Path(src);dst=Path(dst);dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(src,dst)
 provenance.append(dict(source=str(src),destination=str(dst.relative_to(OUT)),sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),bytes=dst.stat().st_size))
def csv_write(path,rows):
 if not rows:return
 fields=list(dict.fromkeys(k for row in rows for k in row))
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
def slug(value):
 value=value.replace('×','x').replace('–','-').replace('—','-')
 return re.sub('[^a-z0-9]+','_',unicodedata.normalize('NFKD',value).encode('ascii','ignore').decode().lower()).strip('_')[:75]

copy(DECK,PKG/'presentation/tt_mapper_workshop.pptx')
copy(RENDER/'qa-all-slides.pdf',PKG/'presentation/all_46_slides.pdf')
subprocess.run(['pdfseparate',str(RENDER/'qa-all-slides.pdf'),str(PKG/'slides_pdf/slide-%d.pdf')],check=True)
for i in range(1,47):(PKG/f'slides_pdf/slide-{i}.pdf').rename(PKG/f'slides_pdf/slide_{i:02d}.pdf')
for i in range(1,47):copy(RENDER/f'slide-{i:02d}.png',PKG/f'slides_png/slide_{i:02d}.png')
p=Presentation(DECK);mapping=json.loads((OUT/'figure_map.json').read_text())
index=[];crop_jobs=[];all_content=[]
for number,s in enumerate(p.slides,1):
 texts=[sh.text for sh in s.shapes if sh.has_text_frame and sh.text.strip()]
 title=texts[0].split('\n')[0] if texts else {
 3:'Llama DP candidates at matched global batches',5:'Phi DP candidates at matched global batches',
 7:'KV cache populated tokens versus reserved capacity',8:'Prefill time versus prompt length',
 9:'Decode latency versus prompt history',10:'Original mesh selection comparison'}.get(number,f'Slide {number}')
 name=f'slide_{number:02d}_{slug(title)}';note=s.notes_slide.notes_text_frame.text
 (PKG/f'notes/slide_{number:02d}.txt').write_text(title+'\n\n'+'\n\n'.join(texts)+'\n\nSPEAKER NOTES\n'+note+'\n')
 shapes=[]
 for j,sh in enumerate(s.shapes):
  info=dict(index=j,name=sh.name,type=int(sh.shape_type),x=sh.left,y=sh.top,width=sh.width,height=sh.height)
  if sh.has_text_frame:info['text']=sh.text
  if sh.has_table:
   cells=[[cell.text for cell in row.cells] for row in sh.table.rows];info['table']=cells
   with (PKG/f'data/slide_{number:02d}_table_{j}.csv').open('w',newline='') as f:csv.writer(f).writerows(cells)
  if sh.shape_type==13:
   filename=f'embedded_images/slide_{number:02d}_image_{j}.{sh.image.ext}'
   (PKG/filename).write_bytes(sh.image.blob);info['image']=filename
  shapes.append(info)
 all_content.append(dict(slide=number,slide_id=s.slide_id,title=title,hidden=s._element.get('show')=='0',text=texts,notes=note,shapes=shapes))
 row=dict(slide=number,title=title,hidden_in_presentation=s._element.get('show')=='0',slide_pdf=f'slides_pdf/slide_{number:02d}.pdf',
          figure_pdf='',figure_png='',figure_svg='',source='',type='slide-only',notes=f'notes/slide_{number:02d}.txt')
 if str(number) in mapping:
  source=ROOT/mapping[str(number)];pdf=source.with_suffix('.pdf');png=source.with_suffix('.png')
  embedded=next(sh for sh in s.shapes if sh.shape_type==13)
  a=np.asarray(Image.open(io.BytesIO(embedded.image.blob)).convert('RGB').resize((400,240)),dtype=float)
  b=np.asarray(Image.open(png).convert('RGB').resize((400,240)),dtype=float)
  error=float(np.abs(a-b).mean());assert error<1.5,(number,error)
  row.update(figure_pdf=f'figures/{name}.pdf',figure_png=f'figures_png/{name}.png',source=str(source.relative_to(ROOT)),type='original vector plot; whitespace cropped',embedded_image_mean_abs_difference=round(error,6))
  copy(pdf,SOURCES/'original_figures'/f'{name}.pdf');copy(png,PKG/row['figure_png'])
  crop_jobs.append((pdf,PKG/row['figure_pdf']))
  svg=source.with_suffix('.svg')
  if svg.exists():row['figure_svg']=f'figures_svg/{name}.svg';copy(svg,PKG/row['figure_svg'])
 elif len(texts)>1 or any(sh.has_table for sh in s.shapes):
  row.update(figure_pdf=f'figures/{name}.pdf',figure_png=f'figures_png/{name}.png',type='native slide diagram/table/text preserved as PDF')
  copy(PKG/row['slide_pdf'],PKG/row['figure_pdf']);copy(PKG/f'slides_png/slide_{number:02d}.png',PKG/row['figure_png'])
 index.append(row)

def crop(pair):
 subprocess.run(['pdfcrop','--margins','4',str(pair[0]),str(pair[1])],stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,check=True)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(crop,crop_jobs))
csv_write(PKG/'slide_index.csv',index)
(PKG/'notes/slide_content.json').write_text(json.dumps(all_content,indent=2)+'\n')

# Canonical per-run observations and the exact comparison inputs used by the deck.
data_paths={
 'dp_fixed_global.csv':'experiments/global_batch_20261022/results.csv',
 'dp_auto.csv':'experiments/global_batch_auto_20261023/measurements.csv',
 'dp_reference.csv':'experiments/global_batch_reference_20261023/measurements.csv',
 'qwen_original_default_auto.csv':'experiments/qwen_default_sampling_20261026/auto/measurements.csv',
 'qwen_original_default_reference.csv':'experiments/qwen_default_sampling_20261026/reference/measurements.csv',
 'qwen_revised_dp.csv':'experiments/qwen_sampling_ranking_20261026/generated/dp/results.csv',
 'qwen_revised_dp_validation.json':'experiments/qwen_sampling_ranking_20261026/generated/dp/validation.json',
 'long_context_original.csv':'experiments/long_context_archive_20261028/generated/results.csv',
 'qwen_revised_long_context.csv':'experiments/qwen_sampling_ranking_20261026/generated/long_context/results.csv',
 'qwen_phase_calibrated.csv':'experiments/qwen_phase_calibrated_20261028/generated/long_context/results.csv',
 'qwen_phase_validation.json':'experiments/qwen_phase_calibrated_20261028/generated/long_context/validation.json',
 'memory_first_original.csv':'experiments/memory_first_20261025/generated/results.csv',
 'max_tp_2x2_and_auto.csv':'experiments/max_tp_20261026/generated/results.csv',
 'llama1b_max_tp_2x2_and_auto.csv':'experiments/max_tp_20261026/llama1b/generated/results.csv',
 'heuristic_followups.csv':'experiments/heuristic_followups_20261028/generated/results.csv',
 'max_tp_1x4.csv':'experiments/max_tp_1x4_20261102/generated/results.csv',
 'max_tp_1x4_previous_matched.json':'experiments/max_tp_1x4_20261102/generated/previous_results.json',
 'max_tp_1x4_plotted_values.json':'experiments/max_tp_1x4_slides_20261104/plot_data.json',
 'max_tp_1x4_summary.json':'experiments/max_tp_1x4_20261102/generated/summary.json',
 'max_tp_vs_auto_plot_input.csv':'experiments/heuristic_mesh_slides_20261028/max_tp_comparison.csv',
 'memory_first_vs_auto_plot_input.csv':'experiments/heuristic_mesh_slides_20261028/memory_first_comparison.csv',
 'heuristic_mesh_plotted_values.json':'experiments/heuristic_mesh_slides_20261028/plot_data.json',
 'default_sampling_mesh_plotted_values.json':'experiments/qwen_default_slide19_20261028/plot_data.json',
 'kv_cache_sizes.csv':'experiments/long_context_figures_20261026/data/kv_cache_sizes.csv',
 'kv_cache_model_details.json':'experiments/long_context_figures_20261026/data/kv_model_details.json',
 'long_context_summary.csv':'experiments/long_context_figures_20261026/data/summary.csv',
 'long_context_mesh_comparisons.csv':'experiments/long_context_figures_20261026/data/mesh_comparisons.csv',
 'dp_candidate_plot_values.csv':'experiments/dp_figures_20261025/data/candidate_plot_values.csv'}
for name,relative in data_paths.items():copy(ROOT/relative,PKG/'data'/name)
ext=OUT/'external_sources';ep=ext/'experiments/placement_throughput'
for name in ['qwen-results.json','mlp-study-results.json','mlp-stage-profile-results.json','mlp-accuracy-refinement-results.json','mlp-context-calibration-results.json','mlp-context-calibration-audit.json']:
 copy(ep/name,PKG/'data'/('data_placement_'+name))
qwen=json.loads((ep/'qwen-results.json').read_text())
assert len(qwen['runs'])==15 and all(r['status']=='passed' for r in qwen['runs'])
assert [r['median_tokens_per_second'] for r in qwen['summary']]==[26.05,26.89,26.68,16.26,16.18]
csv_write(PKG/'data/data_placement_qwen_runs.csv',qwen['runs'])
csv_write(PKG/'data/data_placement_qwen_summary.csv',qwen['summary'])
# Original measurement snapshots, provenance, policies and authoring scripts.
artifact_dirs=['dp_figures_20261025','long_context_figures_20261026','suite_updates_20261027','qwen_updates_20261028',
 'results_slides_20261028','qwen_default_slide19_20261028','heuristic_mesh_slides_20261028','max_tp_1x4_slides_20261104']
for dirname in artifact_dirs:
 base=ROOT/'experiments'/dirname
 for directory,dirs,files in os.walk(base):
  dirs[:]=[d for d in dirs if d not in ['cache','logs','__pycache__','drive','archive'] and not d.startswith(('render','mesh-selection'))]
  for filename in files:
   f=Path(directory)/filename
   if f.suffix in ('.py','.csv','.json','.jsonl','.md') and not filename.startswith(('source-','delivery')):
    copy(f,SOURCES/'repository'/f.relative_to(ROOT))
for relative in data_paths.values():
 f=ROOT/relative;copy(f,SOURCES/'repository'/relative)
 for filename in ['README.md','COMPARISON.md','RESULTS.md','manifest.json','status.json','source_hashes.json','attempts.jsonl','results.jsonl']:
  sibling=f.parent/filename
  if sibling.is_file():copy(sibling,SOURCES/'repository'/sibling.relative_to(ROOT))
for dirname in ['max_tp_20261026','memory_first_20261025','heuristic_followups_20261028','max_tp_1x4_20261102','qwen_phase_calibrated_20261028']:
 for f in (ROOT/'experiments'/dirname).glob('*'):
  if f.suffix in ('.py','.md','.json','.patch'):copy(f,SOURCES/'repository'/f.relative_to(ROOT))
for f in ext.rglob('*'):
 if f.is_file():copy(f,SOURCES/'data_placement_branch'/f.relative_to(ext))
copy(OUT/'figure_map.json',SOURCES/'figure_map.json')

# A slide-to-data map, separate from the full original notes and table extractions.
def data_for(n):
 if n in [3,5]:return ['dp_auto.csv','dp_reference.csv','dp_candidate_plot_values.csv']
 if n in [4,37]:return ['qwen_revised_dp.csv','qwen_revised_dp_validation.json']
 if n==7:return ['kv_cache_sizes.csv','kv_cache_model_details.json']
 if n in [8,9,10]:return ['long_context_original.csv','long_context_summary.csv','long_context_mesh_comparisons.csv']
 if n==11:return ['long_context_original.csv','qwen_phase_calibrated.csv','default_sampling_mesh_plotted_values.json']
 if n==14:return ['memory_first_vs_auto_plot_input.csv','heuristic_mesh_plotted_values.json']
 if n in [15,16,22,43,44]:return ['memory_first_original.csv','heuristic_followups.csv','llama1b_max_tp_2x2_and_auto.csv']
 if n==19:return ['max_tp_vs_auto_plot_input.csv','heuristic_mesh_plotted_values.json']
 if n in [20,21,24,26]:return ['max_tp_1x4.csv','max_tp_1x4_previous_matched.json','max_tp_1x4_plotted_values.json']
 if n in [23,25,45,46]:return ['max_tp_2x2_and_auto.csv','llama1b_max_tp_2x2_and_auto.csv']
 if n==31:return ['data_placement_qwen_runs.csv','data_placement_qwen_summary.csv','data_placement_qwen-results.json']
 if n==32:return ['data_placement_mlp-study-results.json','data_placement_mlp-stage-profile-results.json']
 if n==33:return ['data_placement_mlp-accuracy-refinement-results.json']
 if n==34:return ['data_placement_mlp-context-calibration-results.json','data_placement_mlp-context-calibration-audit.json']
 if n in [38,39,40]:return ['qwen_phase_calibrated.csv','qwen_phase_validation.json']
 if n in [41,42]:return ['heuristic_followups.csv','qwen_phase_calibrated.csv']
 return []
for row in index:row['data_files']=';'.join('data/'+f for f in data_for(row['slide']))
csv_write(PKG/'slide_index.csv',index)

readme='''# Presentation figures and data for Overleaf

Snapshot: tt_mapper_workshop.pptx, 46 slides, exported 2026-11-04.
Drive source: https://docs.google.com/presentation/d/1N_FEPkIa-1KL41UT7GrZeWHj2f6sSQZV/edit

## Quick start

Upload `overleaf_project.zip` using Overleaf → New Project → Upload Project.
Select `main.tex` and pdfLaTeX. It is a working atlas of all 46 slides, including
slides hidden in the original presentation. The original PowerPoint is preserved.
For your paper, use the standalone PDFs in `figures/` with `\\includegraphics`.
See `example_figure.tex` for a copyable snippet and `slide_index.csv` for the
slide title, plot PDF, PNG/SVG alternatives, and corresponding data files.

## Contents

- `figures/`: original vector plot PDFs with whitespace cropped; native diagrams,
  tables, and text compositions are provided as faithful slide PDFs.
- `figures_png/`: original-resolution plot PNGs or slide previews.
- `figures_svg/`: original SVGs where the source authoring pipeline produced them.
- `slides_pdf/`, `slides_png/`: every slide, including hidden appendix material.
- `embedded_images/`: exact original embedded bitmap bytes from the PowerPoint.
- `data/`: per-run CSVs, plotted values, numerical JSON, validation summaries,
  and CSV exports of native PowerPoint tables.
- `notes/`: full slide text, original speaker notes, and native shape/table data.
- `presentation/`: the verified PPTX and a full PDF with all 46 slides visible.

The separate `sources_and_provenance.zip` includes the original authoring scripts,
input snapshots, manifests, source hashes, measurement journals, method reports,
and cited data-placement source files pinned to a Git commit. Existing authoring
scripts may reference the original repository/worktrees and are retained as
provenance; they are not claimed to run standalone. No scripts are needed for
LaTeX inclusion. `SHA256SUMS.txt` verifies the files in each ZIP.

## Interpreting the data

Keep forced-host and default sampling separate. Historical AUTO baselines may be
reused and temporally separated. Latest per-ID canonical CSVs are authoritative;
append-only journals can contain prior failed attempts. Do not concatenate data
snapshots as independent observations. Timed-phase proxy = batch * TTFT +
(decode_steps - 1) * decode_ms; compilation and the first decode step are excluded.
Three successful repetitions underlie each complete configuration. Whiskers are
observed min/max, not confidence intervals. KV-size plots are analytical estimates,
not hardware memory measurements. Speaker notes preserve limitations and versions.

New max-TP results are slides 20, 21, 24, and 26. All 105 fresh runs selected 1x4
and passed; earlier max-TP selected 2x2. Qwen default sampling behaves differently
from forced-host sampling. Data-placement results are separate single-chip studies.
Its original per-run JSON and reports were retrieved from the branch cited by the
deck, pinned to the commit recorded in `external_source_provenance.json`.

The ZIPs contain numerical observations and provenance, not model weights, tensor
caches, or full hardware log trees. Original raw-log paths and hashes remain in
the measurement records where available. Use the CSV/JSON for analysis and plotting.
'''
(PKG/'README.md').write_text(readme)
copy(ext/'PROVENANCE.json',PKG/'external_source_provenance.json')
(PKG/'example_figure.tex').write_text(r'''% Add \usepackage{graphicx} to your preamble.
\begin{figure}[htbp]
  \centering
  \includegraphics[width=\linewidth]{figures/slide_21_max_tp_topology_change_all_105_reruns_passed.pdf}
  \caption{New max-TP 1x4 median timed-phase cost relative to the prior 2x2
  median. Three repetitions per configuration; lower is faster. Forced-host
  and default sampling are reported separately.}
  \label{fig:max-tp-topology}
\end{figure}
''')
def tex_escape(s):
 s=s.replace('×','x').replace('–','-').replace('—','-').replace('“','"').replace('”','"')
 s=unicodedata.normalize('NFKD',s).encode('ascii','ignore').decode()
 for c,v in [('&',r'\&'),('%',r'\%'),('_',r'\_'),('#',r'\#')]:s=s.replace(c,v)
 return s
tex=[r'\documentclass{article}',r'\usepackage[a4paper,landscape,margin=14mm]{geometry}',r'\usepackage{graphicx}',r'\usepackage[T1]{fontenc}',r'\pagestyle{empty}',r'\begin{document}']
for row in index:
 tex += [r'\section*{Slide '+str(row['slide'])+': '+tex_escape(row['title'])+'}',
         r'\begin{center}\includegraphics[width=\linewidth,height=.76\textheight,keepaspectratio]{'+row['slide_pdf']+r'}\end{center}',
         r'{\small '+('Hidden appendix slide in the original presentation. ' if row['hidden_in_presentation'] else '')+r'Figure and data mapping: \texttt{slide\_index.csv}.}',r'\clearpage']
tex += [r'\end{document}'];(PKG/'main.tex').write_text('\n'.join(tex)+'\n')
# Checksums generated after LaTeX compilation by finalize.py.
(OUT/'file_provenance.json').write_text(json.dumps(provenance,indent=2)+'\n')
(SOURCES/'README.md').write_text('Original authoring/source snapshots for the presentation export.\nSee the project README and slide_index.csv. Historical scripts retain original paths.\nThe data-placement Git commit is recorded in data_placement_branch/PROVENANCE.json.\n')
copy(OUT/'file_provenance.json',SOURCES/'file_provenance.json')
summary=dict(slides=46,standalone_figure_pdfs=len(list((PKG/'figures').glob('*.pdf'))),original_vector_plots=len(crop_jobs),data_files=len(list((PKG/'data').iterdir())),source_files=len([p for p in SOURCES.rglob('*') if p.is_file()]))
(OUT/'package_summary.json').write_text(json.dumps(summary,indent=2)+'\n');print(json.dumps(summary,indent=2))
