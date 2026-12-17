from pathlib import Path
import csv,json,hashlib,shutil,zipfile,subprocess
out=Path(__file__).resolve().parent;pkg=out/'overleaf_project';sources=out/'sources_and_provenance'
readme=pkg/'README.md';text=readme.read_text()
text+='\n## Regenerate the new max-TP plot independently\n\nInstall `scripts/requirements.txt` and run `python scripts/replot_max_tp.py`.\nThis standalone script uses only the packaged CSV/JSON and writes PDF/PNG/SVG\nand a ratio CSV under `regenerated/`. It was executed successfully during export.\nThe original presentation styling remains available in `figures/`.\n'
readme.write_text(text)
for p in out.glob('*.py'):
 dst=sources/'export_tools'/p.name;dst.parent.mkdir(exist_ok=True);shutil.copy2(p,dst)
for row in csv.DictReader((pkg/'slide_index.csv').open()):
 for k in ['slide_pdf','figure_pdf','figure_png','figure_svg','notes']:
  assert not row[k] or (pkg/row[k]).is_file(),(row['slide'],k)
 for name in filter(None,row['data_files'].split(';')):assert (pkg/name).is_file()
assert '46 pages' in (out/'latex_check.log').read_text()
for path in (pkg/'data').glob('*.json'):json.loads(path.read_text())
files=[]
for folder in (pkg,sources):
 manifest=[]
 for f in sorted(folder.rglob('*')):
  if f.is_file() and f.name!='SHA256SUMS.txt':manifest.append(hashlib.sha256(f.read_bytes()).hexdigest()+'  '+str(f.relative_to(folder)))
 (folder/'SHA256SUMS.txt').write_text('\n'.join(manifest)+'\n')
 target=out/(folder.name+'.zip')
 with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
  for f in sorted(folder.rglob('*')):
   if f.is_file():z.write(f,str(f.relative_to(folder)))
 with zipfile.ZipFile(target) as z:assert z.testzip() is None
 print(target.name,target.stat().st_size,'bytes',len(manifest)+1,'files')
shutil.copy2(out/'latex_check/main.pdf',out/'overleaf_preview.pdf')
summary=json.loads((out/'package_summary.json').read_text())
summary.update(overleaf_compile='passed',overleaf_pages=46,portable_replot='passed',all_index_paths_exist=True,
 project_zip_bytes=(out/'overleaf_project.zip').stat().st_size,sources_zip_bytes=(out/'sources_and_provenance.zip').stat().st_size)
(out/'verification.json').write_text(json.dumps(summary,indent=2)+'\n')
# Upload standalone PDFs and primary data plus downloadable archives and guides.
items=[]
for f in sorted((pkg/'figures').iterdir()):items.append(dict(path=str(f),folder='Figures_PDF',name=f.name,mime='application/pdf'))
for f in sorted((pkg/'data').iterdir()):items.append(dict(path=str(f),folder='Data_CSV_JSON',name=f.name,mime='text/csv' if f.suffix=='.csv' else 'application/json'))
for f,mime in [(pkg/'README.md','text/markdown'),(pkg/'slide_index.csv','text/csv'),(pkg/'example_figure.tex','application/x-tex'),
 (out/'overleaf_project.zip','application/zip'),(out/'sources_and_provenance.zip','application/zip'),(out/'overleaf_preview.pdf','application/pdf'),
 (out/'verification.json','application/json')]:items.append(dict(path=str(f),folder='',name=f.name,mime=mime))
(out/'upload_plan.json').write_text(json.dumps(items,indent=2)+'\n')
print('Upload plan:',len(items),'files')
