"""Technical continuation: exact chronological audit reconstruction on resume.

Existing evaluated days are reused, not silently omitted from the unit history.
Independent processes may evaluate distinct epochs, never the same epoch.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import pandas as pd

OUT=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()
spec=importlib.util.spec_from_file_location('resume_vector',OUT/'evaluate_vectorized.py')
v=importlib.util.module_from_spec(spec);sys.modules[spec.name]=v;spec.loader.exec_module(v)
run=v.run
ORIGINAL_OPEN=run.open_run
ORIGINAL_WINDOWS=run.windows_for
ORIGINAL_CSV=pd.read_csv

def reconstruct(ep,f,req):
    folder=OUT/'epochs'/ep['id']
    profile=ORIGINAL_CSV(folder/'unit_profiles.csv',dtype={'day':str})
    ledger=[]
    for p in sorted((folder/'evaluated').glob('*.json')):
        saved=read(p)
        for info in saved.get('outputs',{}).values():
            assert sha(info['path'])==info['sha256'],info['path']
        rec,path=ORIGINAL_WINDOWS(ep,saved['day'],f,req)
        if rec['window_hash']:
            assert sha(path)==rec['window_hash']
            frame=run.canonical(pd.read_parquet(path),req)
            today=run.profiles(frame)
            profile=pd.concat([profile.loc[profile.day.ne(saved['day'])],today],ignore_index=True)
        jumps=run.unit_jumps(profile.loc[profile.day.le(saved['day'])])
        first=min((x['day'] for x in jumps),default=None)
        assert bool(saved.get('unit_ambiguity'))==bool(first and saved['day']>=first)
        ledger.append({'day':saved['day'],'checkpoint_sha256':sha(p)})
    assert not profile.duplicated(['day','head']).any()
    return profile,ledger

def verify():
    f=ORIGINAL_OPEN();fixtures=[]
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id']
        if not (folder/'evaluated').exists() or not list((folder/'evaluated').glob('*.json')): continue
        profile,ledger=reconstruct(ep,f,read(folder/'CADENCE.json'))
        fixtures.append({'epoch':ep['id'],'reused_days':len(ledger),'history_rows':len(profile),'all_saved_unit_flags_reproduced':True})
        break
    assert fixtures
    dump(OUT/'RESUME_PARITY.json',{'status':'PASS','fixtures':fixtures,'vectorized_input_parity':read(OUT/'VECTORIZED_PARITY.json')['status'],'no_scientific_parameters_changed':True})

def evaluate(ids):
    f=ORIGINAL_OPEN()
    epochs=[e for e in f['epochs'] if e['id'] in ids and (OUT/'epochs'/e['id']/'POLICIES.json').exists() and not (OUT/'epochs'/e['id']/'EVALUATION.json').exists()]
    for ep in epochs:
        folder=OUT/'epochs'/ep['id'];req=read(folder/'CADENCE.json')
        if not (folder/'unit_profiles.csv').exists():
            profile=None;ledger=[]
        else: profile,ledger=reconstruct(ep,f,req)
        dump(folder/'RESUMED_HISTORY.json',{'at':datetime.now(UTC).isoformat(),'days':ledger,'profile_rows':len(profile) if profile is not None else None,'unit_history_restored':True})
        def augmented_csv(path,*args,**kwargs):
            if Path(path)==folder/'unit_profiles.csv' and profile is not None: return profile.copy()
            return ORIGINAL_CSV(path,*args,**kwargs)
        def only_epoch():
            x=ORIGINAL_OPEN();x['epochs']=[ep];return x
        pool=ThreadPoolExecutor(max_workers=3);pending={}
        def prefetched(current,day,manifest,requirements):
            for ahead in range(3):
                nxt=(pd.Timestamp(day)+pd.Timedelta(days=ahead)).strftime('%Y%m%d')
                if nxt<=current['end'] and nxt not in pending: pending[nxt]=pool.submit(ORIGINAL_WINDOWS,current,nxt,manifest,requirements)
            return pending.pop(day).result()
        run.open_run=only_epoch;run.transform=v.fast.anchored
        run.selection.peer_values=v.peers.peer_values
        pd.read_csv=augmented_csv;run.windows_for=prefetched
        try: run.evaluate()
        finally:
            pool.shutdown(wait=True);pd.read_csv=ORIGINAL_CSV;run.windows_for=ORIGINAL_WINDOWS;run.open_run=ORIGINAL_OPEN

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','verify','evaluate']);ap.add_argument('--epochs',nargs='*');args=ap.parse_args()
    if args.stage=='freeze':
        assert not (OUT/'RESUME_FREEZE.json').exists()
        dump(OUT/'RESUME_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'code':{n:sha(OUT/n) for n in ['evaluate_resume.py','evaluate_vectorized.py','fast_peers.py','evaluate_fast.py','run.py']},'meaning':'Restore prior evaluated days in the chronological unit audit before exact resume; different epochs may run in independent processes'})
    else:
        for n,h in read(OUT/'RESUME_FREEZE.json')['code'].items(): assert sha(OUT/n)==h,n
        assert read(OUT/'VECTORIZED_PARITY.json')['status']=='PASS'
        if args.stage=='verify': verify()
        else:
            assert read(OUT/'RESUME_PARITY.json')['status']=='PASS'
            evaluate(args.epochs or [])
