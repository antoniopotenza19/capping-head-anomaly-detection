"""Independent outcome and summary replay; never calls runner statistics."""
import hashlib
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import polars as pl

OUT=Path(__file__).resolve().parent
def digest(p):
    with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()

def main():
    p=pd.read_parquet(OUT/'pairs.parquet')
    s=pd.read_csv(OUT/'summary.csv')
    checks=[]; replayed=0
    for key,g in p.groupby(['machine','branch','error_type','horizon']):
        row=s.loc[(s.machine==key[0])&(s.branch==key[1])&(s.error_type==key[2])&(s.horizon==key[3])&(s.sensitivity=='ALL')].iloc[0]
        delta=(np.count_nonzero(g.s_errors)/len(g)-np.count_nonzero(g.c_errors)/len(g))*100
        checks.append(bool(abs(delta-row.delta_pp)<1e-10 and len(g)==row.pairs and g.s_errors.sum()==row.signal_errors and g.c_errors.sum()==row.control_errors))
        replayed+=len(g)
    sampled=p.sort_values(['machine','head','branch','error_type','horizon','signal_endpoint']).groupby(['machine','branch','error_type','horizon'],group_keys=False).head(2)
    for m,mg in sampled.groupby('machine'):
        q=pl.read_parquet(OUT/'ticks'/m/'*.parquet').to_pandas()
        for row in mg.itertuples():
            data=q.loc[q['head']==row.head].sort_values('bucket')
            col='errors' if row.error_type=='WITHOUT_STANDBY' else 'all_errors'
            for prefix,ep in [('s',row.signal_endpoint),('c',row.control_endpoint)]:
                future=data.loc[data.bucket>=ep+60].head(row.horizon*6)
                checks.append(bool(len(future)==row.horizon*6 and int(future[col].sum())==getattr(row,prefix+'_errors') and int(future.readings.sum())==getattr(row,prefix+'_readings') and int(future.bucket.iloc[-1]+10)==getattr(row,prefix+'_end')))
                wash=data.loc[data.bucket+10<=ep].tail(90)
                checks.append(bool(len(wash)==90 and wash[col].sum()==0 and ep-int(wash.bucket.iloc[0])<=3600))
    result={'status':'PASS' if all(checks) else 'FAIL','checks':len(checks),'pairs_metrics_replayed':replayed,'sampled_pairs_outcomes_replayed':len(sampled),'validator_sha256':digest(__file__),'not_fault_validation':True}
    (OUT/'INDEPENDENT_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert all(checks),result
    print(result,flush=True)
if __name__=='__main__':
    if '--freeze' in sys.argv:
        target=OUT/'INDEPENDENT_AUDIT_FREEZE.json'
        assert not target.exists()
        target.write_text(json.dumps({'validator_sha256':digest(__file__),'before_independent_audit':True},indent=2)+'\n',encoding='utf-8')
    else:
        assert json.loads((OUT/'INDEPENDENT_AUDIT_FREEZE.json').read_text())['validator_sha256']==digest(__file__)
        main()
