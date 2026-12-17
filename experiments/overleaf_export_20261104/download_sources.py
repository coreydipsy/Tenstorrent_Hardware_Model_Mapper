from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import hashlib,json,subprocess
out=Path(__file__).resolve().parent
commit=(out/'data_placement_commit.txt').read_text().strip()
entries=json.loads((out/'data_placement_listing.json').read_text())
base=out/'external_sources'
def download(entry):
 if entry['type']!='file':return None
 path=entry['path'];target=base/path;target.parent.mkdir(parents=True,exist_ok=True)
 raw=subprocess.check_output(['gh','api',f'repos/coreydipsy/tt-metal-mapper/contents/{path}?ref={commit}','-H','Accept: application/vnd.github.raw+json'])
 blob=hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\0'+raw).hexdigest()
 if blob!=entry['sha']:raise RuntimeError('Git blob hash changed: '+path)
 target.write_bytes(raw)
 return dict(path=path,git_blob_sha1=blob,sha256=hashlib.sha256(raw).hexdigest(),bytes=len(raw))
with ThreadPoolExecutor(max_workers=4) as pool:records=[r for r in pool.map(download,entries) if r]
for folder in ['docs/data-placement']:
 data=json.loads(subprocess.check_output(['gh','api',f'repos/coreydipsy/tt-metal-mapper/contents/{folder}?ref={commit}']))
 with ThreadPoolExecutor(max_workers=4) as pool:records += [r for r in pool.map(download,data) if r]
(base/'PROVENANCE.json').write_text(json.dumps(dict(repository='https://github.com/coreydipsy/tt-metal-mapper',commit=commit,files=records),indent=2)+'\n')
print('Downloaded and Git-blob-verified',len(records),'cited data-placement source files;',sum(r['bytes'] for r in records),'bytes')
