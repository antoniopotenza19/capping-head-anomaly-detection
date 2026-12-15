"""Bounded local execution queue; no scheduled task or operational policy."""
from datetime import UTC,datetime
import hashlib,json,subprocess,sys,time
from pathlib import Path
OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
assert not (OUT/'QUEUE_FREEZE.json').exists()
dump(OUT/'QUEUE_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'sha256':sha(__file__),'purpose':'Bounded execution dependency queue; no changes to frozen calculations'})
start=time.monotonic();children={};handles={}
try:
    epochs=read(OUT/'FREEZE.json')['epochs']
    while True:
        if time.monotonic()-start>10800:raise TimeoutError('Three-hour queue bound; preserve partial output')
        for name in ('M5_U02','M6_PROVISIONAL_U00'):
            folder=OUT/'epochs'/name
            if (folder/'POLICIES.json').exists() and not (folder/'EVALUATION.json').exists() and name not in children:
                handle=(OUT/(name+'_execution.log')).open('w',encoding='utf-8');handles[name]=handle
                children[name]=subprocess.Popen([sys.executable,str(OUT/'evaluate_resume.py'),'evaluate','--epochs',name],stdout=handle,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
                print('LAUNCHED',name,flush=True)
        for name,child in children.items():
            if child.poll() not in (None,0):raise RuntimeError(f'{name} evaluator failed; see log')
        if all((OUT/'epochs'/e['id']/'EVALUATION.json').exists() for e in epochs):break
        time.sleep(20)
    for child in children.values():
        if child.wait()!=0:raise RuntimeError('Evaluator failed')
    for script,args in [('analyze.py',[]),('validate_independent.py',[]),('audit_scores.py',['verify']),('report.py',[])]:
        print('START',script,flush=True)
        with (OUT/(script+'.log')).open('w',encoding='utf-8') as handle:
            completed=subprocess.run([sys.executable,str(OUT/script),*args],stdout=handle,stderr=subprocess.STDOUT,creationflags=subprocess.CREATE_NO_WINDOW)
        if completed.returncode:raise RuntimeError(f'{script} failed; see log')
        print('DONE',script,flush=True)
    dump(OUT/'ANALYSIS_PIPELINE.json',{'status':'COMPLETE_AWAITING_DELIVERY_QA','at':datetime.now(UTC).isoformat()})
except Exception as exc:
    dump(OUT/'ANALYSIS_PIPELINE.json',{'status':'FAILED_PRESERVED','error':repr(exc),'at':datetime.now(UTC).isoformat()})
    raise
finally:
    for handle in handles.values():handle.close()
