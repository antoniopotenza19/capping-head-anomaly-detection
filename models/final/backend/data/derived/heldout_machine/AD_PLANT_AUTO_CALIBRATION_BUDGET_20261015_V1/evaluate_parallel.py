"""Bounded day prefetch; no change to calculation, input scope or chronology."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC,datetime
import hashlib,importlib.util,json
from pathlib import Path
import sys
import pandas as pd

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('prefetch_budget',OUT/'evaluate_fast.py');fast=importlib.util.module_from_spec(spec);sys.modules[spec.name]=fast;spec.loader.exec_module(fast)
run=fast.run
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','evaluate']);ap.add_argument('--epochs',nargs='*');args=ap.parse_args()
    if args.stage=='freeze':
        assert not (OUT/'PREFETCH_FREEZE.json').exists()
        dump(OUT/'PREFETCH_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'code_sha256':sha(__file__),'runner_sha256':sha(OUT/'run.py'),'fast_sha256':sha(OUT/'evaluate_fast.py'),'workers':3,'prefetch_days':3,'note':'Only raw/window I/O for current epoch is parallel; immutable states/inference remain chronological; never cross epoch end'})
    else:
        fz=read(OUT/'PREFETCH_FREEZE.json');assert sha(__file__)==fz['code_sha256'] and sha(OUT/'run.py')==fz['runner_sha256'] and sha(OUT/'evaluate_fast.py')==fz['fast_sha256']
        assert read(OUT/'OPTIMIZATION_PARITY.json')['status']=='PASS'
        original_open=run.open_run;original_windows=run.windows_for
        def filtered_open():
            f=original_open()
            f['epochs']=[e for e in f['epochs'] if (OUT/'epochs'/e['id']/'POLICIES.json').exists() and not (OUT/'epochs'/e['id']/'EVALUATION.json').exists() and (not args.epochs or e['id'] in args.epochs)]
            return f
        pool=ThreadPoolExecutor(max_workers=3);pending={};active=None
        def prefetch(ep,day,f,req):
            global active
            if active!=ep['id']:
                for value in pending.values():value.result()
                pending.clear();active=ep['id']
            for ahead in range(3):
                nextday=(pd.Timestamp(day)+pd.Timedelta(days=ahead)).strftime('%Y%m%d')
                if nextday>ep['end']:continue
                if nextday not in pending:pending[nextday]=pool.submit(original_windows,ep,nextday,f,req)
            return pending.pop(day).result()
        run.open_run=filtered_open;run.transform=fast.anchored;run.windows_for=prefetch
        try:run.evaluate()
        finally:pool.shutdown(wait=True)
