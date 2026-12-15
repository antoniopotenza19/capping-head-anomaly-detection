"""Independent SQL replay of saved alert/S1 counts and paired populations."""
import argparse
from datetime import UTC, datetime
import hashlib,json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x): Path(p).write_text(json.dumps(x,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def sqlpath(p):return str(p).replace('\\','/').replace("'","''")
def verify():
    assert sha(__file__)==read(OUT/'SCORE_AUDIT_FREEZE.json')['sha256']
    db=duckdb.connect();db.execute('SET threads=2')
    summary=pd.read_csv(OUT/'summary.csv');checks=[];queries={};thresholds={};outputs=0
    f=read(OUT/'FREEZE.json')
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];ev=read(folder/'EVALUATION.json')
        checks.append(ev['status'] in ('COMPLETE_QUALIFIED_FUTURE','N/D_ALL_POLICIES'))
        plans=read(folder/'POLICIES.json')['policies'];valid={}
        for rb,ref in plans.items():
            for qb,pol in ref.get('policies',{}).items():
                if pol['status']=='AVAILABLE_PROVISIONAL':valid[f'R{rb}Q{qb}']=pol
        for checkpoint in sorted((folder/'evaluated').glob('*.json')):
            for record in read(checkpoint).get('outputs',{}).values():
                checks.append(sha(record['path'])==record['sha256']);outputs+=1
        for row in summary.loc[summary.epoch.eq(ep['id'])].itertuples():
            p=valid[row.policy]
            files=folder/'scores'/f'R{p["reference_budget"]}'/'*.parquet'
            where=f"endpoint >= {p['last_endpoint']+60}"
            common=''
            if row.scope=='COMMON3':
                assert all(f'R{b}Q{b}' in valid for b in (200,300,600))
                where=f"endpoint >= {max(x['last_endpoint'] for x in valid.values())+60}"
                common=' AND '+ ' AND '.join(f"EXISTS (SELECT 1 FROM read_parquet('{sqlpath(folder/'scores'/f'R{b}'/'*.parquet')}') x WHERE x.head=s.head AND x.endpoint=s.endpoint)" for b in (200,300,600))
            bands=pd.DataFrame([{'head':h,'lo':v[0],'hi':v[1]} for h,v in p['bands'].items()]);db.register('bands',bands)
            t=repr(p['threshold'])
            sql=f"""WITH eligible AS (
                SELECT s.*,b.lo,b.hi FROM read_parquet('{sqlpath(files)}') s LEFT JOIN bands b USING(head)
                WHERE {where}{common}
            ), flags AS (
                SELECT *, score > {t} AS a,
                score > {t} AND abs(z_Signal1)>=greatest(abs(z_Signal2),abs(z_Signal3),abs(z_Signal4)) AS c,
                score > {t} AND squared_Signal1>=greatest(squared_Signal2,squared_Signal3,squared_Signal4) AS r
                FROM eligible
            ) SELECT count(*) n, count_if(a) alerts,count_if(c) sig1_tags,count_if(r) reconstruction_tags,
                count_if(c<>r) tag_disagreement,count_if(c AND lo IS NOT NULL AND hi IS NOT NULL) sig1_band_known,
                count_if(c AND sig1_residual_raw BETWEEN lo AND hi) sig1_inside_band,
                count_if(c AND z_Signal1>0) positive_sig1_tags,
                count_if(c AND z_Signal1<0) negative_sig1_tags
                FROM flags"""
            result=db.execute(sql).df().iloc[0]
            for key,val in result.items():checks.append(int(val)==getattr(row,key))
            queries[ep['id']+'_'+row.policy+'_'+row.scope]=sql
    result={'status':'PASS' if all(checks) else 'FAIL','checks':len(checks),'failures':[i for i,x in enumerate(checks) if not x],'summary_rows_replayed':len(summary),'score_outputs_hashed':outputs,'independent_engine':'DuckDB SQL, predicates and common keys recomputed, no analysis helper imported'}
    dump(OUT/'SCORE_AUDIT.json',result);dump(OUT/'SCORE_AUDIT_QUERIES.json',queries)
    assert all(checks),result
    print(result,flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','verify']);args=ap.parse_args()
    if args.stage=='freeze':
        assert not (OUT/'SCORE_AUDIT_FREEZE.json').exists()
        dump(OUT/'SCORE_AUDIT_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'sha256':sha(__file__),'before_replay':True})
    else:verify()
