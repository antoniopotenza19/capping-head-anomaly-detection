"""Exact endpoint-pruning optimization: all heads share the UTC-source minute grid.

The frozen runner stays immutable. Only evaluation execution is accelerated.
All simultaneous provider heads at retained endpoints remain, including FLAG1 OK.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys
from datetime import UTC,datetime
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('fast_budget_run',OUT/'run.py');run=importlib.util.module_from_spec(spec);sys.modules[spec.name]=run;spec.loader.exec_module(run)
ORIGINAL_TRANSFORM=run.transform
ORIGINAL_OPEN=run.open_run
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')

def anchored(g,peer,current,role='evaluation'):
    assert g.anchor.eq(g.endpoint.mod(60).eq(0)).all(),'Anchor grid differs; optimization is not allowed'
    kept=g.loc[g.anchor].copy()
    if kept.empty:
        # Preserve the schema returned by the original transformer for a caller
        # that will apply the anchor target mask immediately afterwards.
        return ORIGINAL_TRANSFORM(g,peer,current,role)
    return ORIGINAL_TRANSFORM(kept,peer,current,role)

def parity():
    f=ORIGINAL_OPEN();checked=[]
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];cal=folder/'R200/Q200.parquet'
        if not cal.exists():continue
        policy=read(folder/'R200/Q200.json')
        if policy['status']!='AVAILABLE_PROVISIONAL':continue
        first=pd.read_parquet(cal,columns=['day']).day.min();req=read(folder/'CADENCE.json')
        rec,path=run.windows_for(ep,str(first),f,req)
        g=run.canonical(pd.read_parquet(path),req);g=g.loc[g.endpoint.ge(policy['fit_end']+60)].copy()
        if g.empty:continue
        ps=read(folder/'R200/peer.json');cs=read(folder/'R200/current.json')
        a=ORIGINAL_TRANSFORM(g,ps,cs,'calibration');a=a.loc[a.anchor].sort_values(['head','endpoint']).reset_index(drop=True)
        b=anchored(g,ps,cs,'calibration').sort_values(['head','endpoint']).reset_index(drop=True)
        assert a[['head','endpoint']].equals(b[['head','endpoint']])
        cols=['z_'+x for x in run.CORE]+['sig1_expected_raw','sig1_common_raw','sig1_residual_raw','sig1_raw_z','sig1_peer_count','sig1_consensus_fraction']
        assert np.array_equal(a[cols].to_numpy(float),b[cols].to_numpy(float),equal_nan=True)
        assert a.sig1_common_reason.equals(b.sig1_common_reason)
        assert a.scoreable.equals(b.scoreable)
        checked.append({'epoch':ep['id'],'day':str(first),'anchor_rows':len(a),'full_rows':len(g),'exact_equality':True})
        # One deterministic first available fixture; the per-call grid assertion
        # guards every later input. No numerical tolerance has been relaxed.
        break
    assert checked,'No prepared source fixture available'
    dump(OUT/'OPTIMIZATION_PARITY.json',{'status':'PASS','cases':checked,'grid_guard_on_every_call':True,'formulas_weights_thresholds_unchanged':True})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','parity','evaluate']);ap.add_argument('--epochs',nargs='*');args=ap.parse_args()
    if args.stage=='freeze':
        assert not (OUT/'OPTIMIZATION_FREEZE.json').exists()
        dump(OUT/'OPTIMIZATION_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'code_sha256':sha(__file__),'runner_sha256':sha(OUT/'run.py'),'meaning':'Keep only global minute endpoints before instantaneous peer transform; no provider omitted at those endpoints; evaluation contract unchanged'})
    else:
        frozen=read(OUT/'OPTIMIZATION_FREEZE.json');assert sha(__file__)==frozen['code_sha256'] and sha(OUT/'run.py')==frozen['runner_sha256']
        if args.stage=='parity':parity()
        else:
            assert read(OUT/'OPTIMIZATION_PARITY.json')['status']=='PASS'
            def filtered_open():
                f=ORIGINAL_OPEN()
                f['epochs']=[e for e in f['epochs'] if (OUT/'epochs'/e['id']/'POLICIES.json').exists() and not (OUT/'epochs'/e['id']/'EVALUATION.json').exists() and (not args.epochs or e['id'] in args.epochs)]
                return f
            run.open_run=filtered_open;run.transform=anchored;run.evaluate()
