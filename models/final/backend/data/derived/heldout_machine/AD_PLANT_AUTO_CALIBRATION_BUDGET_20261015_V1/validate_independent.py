"""Independent literal-weight threshold replay and chronological population audit."""
from pathlib import Path
import hashlib,json
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def weighted_q99(g):
    g=g.sort_values('score',kind='stable');counts=g.groupby('head').score.transform('size').to_numpy();w=1/(g['head'].nunique()*counts)
    return float(np.interp(.99,np.cumsum(w)-w/2,g.score.to_numpy()))

def main():
    frozen=read(OUT/'ANALYSIS_FREEZE.json');assert sha(__file__)==frozen['code']['validate_independent.py']
    f=read(OUT/'FREEZE.json');tests=[];policies=0;poprows=0
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];plans=read(folder/'POLICIES.json')['policies']
        for b,ref in plans.items():
            selection=folder/f'R{b}'/'reference_selection.parquet'
            if selection.exists():
                r=pd.read_parquet(selection)
                tests.append(bool(r.groupby('head').size().eq(int(b)).all()))
                tests.append(bool(r.endpoint.max()==ref['fit_end']))
                tests.append(not r.duplicated(['head','endpoint']).any())
            for q,pol in ref.get('policies',{}).items():
                if pol['status']!='AVAILABLE_PROVISIONAL':continue
                c=pd.read_parquet(folder/f'R{b}'/f'Q{q}.parquet');policies+=1
                tests += [bool(c.groupby('head').size().eq(int(q)).all()),bool(c.endpoint.min()>=pol['fit_end']+60),bool(c.endpoint.max()==pol['last_endpoint']),abs(weighted_q99(c)-pol['threshold'])<max(1e-10,pol['threshold']*1e-10)]
                allcal=pd.read_parquet(folder/f'R{b}'/'calibration_candidates.parquet').sort_values(['endpoint','head'])
                ranks=allcal.groupby('head').cumcount();completions=allcal.loc[ranks.eq(int(q)-1)].sort_values(['endpoint','head'])
                need=max(4,int(np.ceil(.7*pol['eligible_reference_heads'])))
                tests.append(bool(completions.endpoint.iloc[need-1]==pol['last_endpoint']))
        p=folder/'population_audit.parquet'
        if p.exists():
            pop=pd.read_parquet(p);poprows+=len(pop);tests.append(not pop.duplicated(['head','endpoint']).any())
        common=folder/'common_keys.parquet'
        if common.exists():
            keys=pd.read_parquet(common);tests.append(not keys.duplicated().any())
    s=pd.read_csv(OUT/'summary.csv')
    tests += [bool((s.alerts<=s.n).all()),bool((s.sig1_tags<=s.alerts).all()),bool((s.sig1_inside_band<=s.sig1_band_known).all()),bool((s.n<=s.qualified_anchors).all())]
    for _,row in s.iterrows():
        tests.append(abs(row.alert_pct-row.alerts/row.n*100)<1e-9)
        tests.append(abs(row.coverage_pct-row.n/row.qualified_anchors*100)<1e-9)
    root=next(p for p in OUT.parents if p.name=='backend').parent
    for p,h in f['protected'].items():tests.append(sha(root/p)==h)
    for p,h in f['models'].items():tests.append(sha(root/p)==h)
    result={'status':'PASS' if all(tests) else 'FAIL','checks':len(tests),'failed':[i for i,x in enumerate(tests) if not x],'policies_q99_replayed':policies,'population_rows':poprows,'summary_rows':len(s),'validator_sha256':sha(__file__),'fault_accuracy_not_claimed':True}
    (OUT/'INDEPENDENT_AUDIT.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf-8')
    assert all(tests),result
    print(result,flush=True)
if __name__=='__main__':main()
