"""Technical continuation: exact vectorized peer medians + bounded I/O prefetch."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC,datetime
import hashlib,importlib.util,json
from pathlib import Path
import sys
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
fast=module('vector_anchor',OUT/'evaluate_fast.py');run=fast.run
peers=module('vector_peers',OUT/'fast_peers.py')
original_peer=run.selection.peer_values
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def parity():
    rng=np.random.default_rng(42);fixtures=0
    for hcount in [4,7,15,36]:
        for trial in range(10):
            g=pd.DataFrame([{'head':f'H{h:02d}','endpoint':t,'Signal1':rng.integers(-3,4),'supported':rng.random()>.2,'peer_allowed':rng.random()>.2,'warmup':False,'boundary':False,'ambiguous':False} for t in range(12) for h in range(hcount)])
            providers=set(g['head'].unique()[:max(1,hcount-2)])
            a=original_peer(g,'Signal1',providers,3);b=peers.peer_values(g,'Signal1',providers,3)
            for x,y in zip(a,b):assert np.array_equal(x,y,equal_nan=True)
            fixtures+=1
    f=run.open_run();real=[]
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];cal=folder/'R200/Q200.parquet'
        if not cal.exists():continue
        pol=read(folder/'R200/Q200.json')
        if pol['status']!='AVAILABLE_PROVISIONAL':continue
        first=str(pd.read_parquet(cal,columns=['day']).day.min());req=read(folder/'CADENCE.json')
        _,path=run.windows_for(ep,first,f,req)
        g=run.canonical(pd.read_parquet(path),req);g=g.loc[g.endpoint.ge(pol['fit_end']+60)].copy()
        ps=read(folder/'R200/peer.json');cs=read(folder/'R200/current.json')
        run.selection.peer_values=original_peer
        a=fast.anchored(g,ps,cs,'calibration').sort_values(['head','endpoint']).reset_index(drop=True)
        run.selection.peer_values=peers.peer_values
        b=fast.anchored(g,ps,cs,'calibration').sort_values(['head','endpoint']).reset_index(drop=True)
        cols=['z_'+v for v in run.CORE]+['peer_'+v for v in run.CORE]+['peers_'+v for v in run.CORE]+['sig1_common_raw','sig1_expected_raw','sig1_raw_z']
        assert a[['head','endpoint']].equals(b[['head','endpoint']])
        assert np.array_equal(a[cols].to_numpy(float),b[cols].to_numpy(float),equal_nan=True)
        assert a.scoreable.equals(b.scoreable)
        real.append({'epoch':ep['id'],'rows':len(a),'day':first,'exact':True})
        break
    assert real
    dump(OUT/'VECTORIZED_PARITY.json',{'status':'PASS','synthetic_fixtures':fixtures,'real_fixtures':real,'no_numerical_tolerance_relaxed':True,'formula_and_population_unchanged':True})

def archive_partial_checkpoints(epochs):
    for ep in epochs:
        folder=OUT/'epochs'/ep['id']
        if (folder/'EVALUATION.json').exists():continue
        old=sorted((folder/'evaluated').glob('*.json'))
        if not old:continue
        target=OUT/'optimization_checkpoint_archive'/ep['id'];target.mkdir(parents=True,exist_ok=True)
        ledger=[]
        for p in old:
            info=read(p);ledger.append({'checkpoint':str(p.relative_to(OUT)),'sha256':sha(p),'outputs':info.get('outputs',{})})
            dest=target/p.name
            assert p.resolve().is_relative_to(OUT.resolve()) and dest.resolve().is_relative_to(OUT.resolve())
            assert not dest.exists()
            p.replace(dest)
        dump(target/'MANIFEST.json',{'reason':'Restart partial evaluation from first day to preserve chronological unit audit; old checkpoint metadata retained, generated score files deterministically rewritten','checkpoints':ledger})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','parity','evaluate']);ap.add_argument('--epochs',nargs='*');args=ap.parse_args()
    if args.stage=='freeze':
        assert not (OUT/'VECTORIZED_FREEZE.json').exists()
        dump(OUT/'VECTORIZED_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'code':{n:sha(OUT/n) for n in ['evaluate_vectorized.py','fast_peers.py','evaluate_fast.py','run.py']},'workers':3,'meaning':'Algebraically identical leave-one-out medians, exact parity required; no original scientific code changed'})
    else:
        for n,h in read(OUT/'VECTORIZED_FREEZE.json')['code'].items():assert sha(OUT/n)==h,n
        if args.stage=='parity':parity()
        else:
            assert read(OUT/'VECTORIZED_PARITY.json')['status']=='PASS'
            original_open=run.open_run;original_windows=run.windows_for
            f=original_open();selected=[e for e in f['epochs'] if (OUT/'epochs'/e['id']/'POLICIES.json').exists() and not (OUT/'epochs'/e['id']/'EVALUATION.json').exists() and (not args.epochs or e['id'] in args.epochs)]
            archive_partial_checkpoints(selected)
            def filtered_open():
                value=original_open();value['epochs']=selected;return value
            pool=ThreadPoolExecutor(max_workers=3);pending={};active=None
            def prefetch(ep,day,f,req):
                global active
                if active!=ep['id']:
                    for v in pending.values():v.result()
                    pending.clear();active=ep['id']
                for ahead in range(3):
                    nxt=(pd.Timestamp(day)+pd.Timedelta(days=ahead)).strftime('%Y%m%d')
                    if nxt<=ep['end'] and nxt not in pending:pending[nxt]=pool.submit(original_windows,ep,nxt,f,req)
                return pending.pop(day).result()
            run.open_run=filtered_open;run.transform=fast.anchored;run.selection.peer_values=peers.peer_values;run.windows_for=prefetch
            try:run.evaluate()
            finally:pool.shutdown(wait=True)
