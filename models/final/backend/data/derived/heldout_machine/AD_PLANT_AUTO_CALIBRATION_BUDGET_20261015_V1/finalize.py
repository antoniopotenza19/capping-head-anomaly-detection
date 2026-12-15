"""Seal only this new descriptive run after numerical and delivery audits."""
from datetime import UTC,datetime
import hashlib,json
from pathlib import Path
OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if p.name=='backend').parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not (OUT/'COMPLETE.json').exists(),'Closed run: verify only'
f=read(OUT/'FREEZE.json')
for kind in ('code','protected','models'):
    for name,h in f[kind].items():assert sha(ROOT/name)==h,name
assert sha(OUT/'RAW_MANIFEST.json')==f['raw_manifest_sha256']
for name in ('UNIT_TESTS.json','INDEPENDENT_AUDIT.json','SCORE_AUDIT.json','RAW_AFTER_AUDIT.json','OPTIMIZATION_PARITY.json','VECTORIZED_PARITY.json','RESUME_PARITY.json'):
    assert read(OUT/name)['status']=='PASS',name
for name in ('VECTORIZED_FREEZE.json','RESUME_FREEZE.json','ANALYSIS_FREEZE.json'):
    for path,h in read(OUT/name)['code'].items():assert sha(OUT/path)==h,path
for name,key,file in [('SCORE_AUDIT_FREEZE.json','sha256','audit_scores.py'),('QUEUE_FREEZE.json','sha256','finish_pipeline.py')]:
    assert sha(OUT/file)==read(OUT/name)[key]
for ep in f['epochs']:
    assert read(OUT/'epochs'/ep['id']/'EVALUATION.json')['status'] in ('COMPLETE_QUALIFIED_FUTURE','N/D_ALL_POLICIES')
assert read(OUT/'ANALYSIS_PIPELINE.json')['status']=='COMPLETE_AWAITING_DELIVERY_QA'
delivery=read(OUT/'DELIVERY_QA.json')
assert delivery['artifact_validation']=='PASS'
for name in ('RESULTS.md','artifact.json'):assert (OUT/name).exists(),name
if delivery['mode']=='html':assert (OUT/'report_preview_unverified.html').exists()
validation={'status':'PASS_NUMERICAL_DESCRIPTIVE_ONLY','at':datetime.now(UTC).isoformat(),'decision':'KEEP_PILOT_NO_POLICY_ADOPTION','epochs':len(f['epochs']),'machines':7,'raw_files':read(OUT/'RAW_AFTER_AUDIT.json')['raw_files_rehashed'],'neural_refit':False,'production_code_unchanged':True,'protected_thesis_documents_unchanged':True,'q99_and_metrics_replayed':True,'delivery_status':delivery['status'],'fault_accuracy_not_claimed':True}
dump(OUT/'VALIDATION_FINAL.json',validation)
dump(OUT/'STATUS.json',{'status':'COMPLETE_DESCRIPTIVE_ONLY','decision':'KEEP_PILOT','no_policy_adoption':True,'delivery_status':delivery['status']})
outputs={}
for p in sorted(OUT.rglob('*')):
    if p.is_file() and '__pycache__' not in p.parts and p.name!='COMPLETE.json':outputs[str(p.relative_to(OUT))]=sha(p)
dump(OUT/'COMPLETE.json',{'at':datetime.now(UTC).isoformat(),'status':'COMPLETE_DESCRIPTIVE_ONLY','outputs':outputs,'model_hashes':f['models'],'protected_hashes':f['protected'],'no_changes_to_closed_prior_runs':True})
print({'status':'COMPLETE_DESCRIPTIVE_ONLY','outputs':len(outputs),'delivery':delivery['status']},flush=True)
