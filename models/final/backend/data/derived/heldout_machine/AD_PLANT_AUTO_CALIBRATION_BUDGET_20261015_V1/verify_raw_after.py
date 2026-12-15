"""Read-only post-run integrity check of every originally frozen raw source."""
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC,datetime
import hashlib,json
from pathlib import Path
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
f=read(OUT/'FREEZE.json');manifest=read(OUT/'RAW_MANIFEST.json');raw=Path(f['rawroot'])
def verify(row):
    p=raw/row['path']
    if not p.exists():return {'path':row['path'],'reason':'missing_after_freeze'}
    with p.open('rb') as stream:actual=hashlib.file_digest(stream,'sha256').hexdigest()
    return None if actual==row['sha256'] else {'path':row['path'],'reason':'sha256_changed'}
failures=[]
with ThreadPoolExecutor(max_workers=4) as pool:
    for i,issue in enumerate(pool.map(verify,manifest)):
        if issue:failures.append(issue)
        if i%10000==0:print('RAW AFTER',i+1,'/',len(manifest),flush=True)
appeared=[p for p in f['missing'] if (raw/p).exists()]
result={'status':'PASS' if not failures and not appeared else 'FAIL','at':datetime.now(UTC).isoformat(),'raw_files_rehashed':len(manifest),'missing_paths_checked':len(f['missing']),'changed_or_missing':failures,'previously_missing_appeared':appeared}
(OUT/'RAW_AFTER_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
assert result['status']=='PASS',result
print({k:v for k,v in result.items() if not isinstance(v,list)},flush=True)
