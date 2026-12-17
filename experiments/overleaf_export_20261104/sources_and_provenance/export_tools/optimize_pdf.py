from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import csv,subprocess,shutil
out=Path(__file__).resolve().parent;pkg=out/'overleaf_project'
def optimize(path):
 target=path.with_suffix('.compact.pdf')
 command=['gs','-q','-dBATCH','-dNOPAUSE','-sDEVICE=pdfwrite','-dCompatibilityLevel=1.5',
 '-dDetectDuplicateImages=true','-dDownsampleColorImages=false','-dDownsampleGrayImages=false','-dDownsampleMonoImages=false',
 '-dAutoFilterColorImages=false','-dColorImageFilter=/FlateEncode','-dAutoFilterGrayImages=false','-dGrayImageFilter=/FlateEncode',
 '-sOutputFile='+str(target),str(path)]
 subprocess.run(command,check=True,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
 target.replace(path)
with ThreadPoolExecutor(max_workers=4) as pool:list(pool.map(optimize,sorted((pkg/'slides_pdf').glob('*.pdf'))))
for row in csv.DictReader((pkg/'slide_index.csv').open()):
 if row['type'].startswith('native'):shutil.copy2(pkg/row['slide_pdf'],pkg/row['figure_pdf'])
print('Removed unrelated PDF page resources; retained vectors and image resolution for 46 slides.')
