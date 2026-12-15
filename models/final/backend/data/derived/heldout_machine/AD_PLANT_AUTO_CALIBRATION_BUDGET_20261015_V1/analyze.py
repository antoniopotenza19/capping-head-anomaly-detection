"""Post-scoring diagnostics; no thresholds changed, no industrial fault labels."""
import hashlib
import json
from pathlib import Path
import sys
from datetime import UTC,datetime
import importlib.util
import math
import duckdb
import numpy as np
import pandas as pd
import polars as pl

OUT=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('budget_reader',OUT/'run.py');run=importlib.util.module_from_spec(spec);sys.modules[spec.name]=run;spec.loader.exec_module(run)
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def safe(x):return float(x) if pd.notna(x) and np.isfinite(x) else None
def digest(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def sqlp(p):return str(p).replace('\\','/').replace("'","''")

def freeze():
    assert not (OUT/'ANALYSIS_FREEZE.json').exists()
    dump(OUT/'ANALYSIS_FREEZE.json',{'at':datetime.now(UTC).isoformat(),'code':{Path(__file__).name:digest(__file__), 'validate_independent.py':digest(OUT/'validate_independent.py')},'protocol':digest(OUT/'PROTOCOL.md'),'before_analysis':True})

def quantile(x,w,q=.99):
    order=np.argsort(x,kind='stable');x=np.asarray(x)[order];w=np.asarray(w)[order]
    return float(np.interp(q,(np.cumsum(w)-w/2)/sum(w),x))

def loho(c,t):
    values=[]
    for h in sorted(c['head'].unique()):
        d=c.loc[c['head'].ne(h)]
        if len(d):values.append(abs(run.DayCalibration(d[['day','head','score']]).threshold()/t-1))
    return max(values,default=None)

def diagnostics(c,pol):
    dc=run.DayCalibration(c[['day','head','score']]);result={'day_ci_low':None,'day_ci_high':None,'day_relative_ci_width':None,'lodo_max':None,'loho_max':loho(c,pol['threshold'])}
    if c.day.nunique()>=2:
        d=dc.diagnostics(replicates=500,seed=42)
        result.update(day_ci_low=d['ci_low'],day_ci_high=d['ci_high'],day_relative_ci_width=d['relative_ci_width'],lodo_max=max(abs(x['relative_change']) for x in d['leave_one_day_out']))
    hourly=c[['day','head','score']].copy();hourly['day']=(c.endpoint.to_numpy()//3600).astype(str)
    result['hour_blocks']=int(hourly.day.nunique())
    if hourly.day.nunique()>=2:
        h=run.DayCalibration(hourly).diagnostics(replicates=500,seed=42)
        result.update(hour_ci_low=h['ci_low'],hour_ci_high=h['ci_high'],hour_relative_ci_width=h['relative_ci_width'])
    else:result.update(hour_ci_low=None,hour_ci_high=None,hour_relative_ci_width=None)
    result['stability_gate']=bool(result['day_relative_ci_width'] is not None and result['day_relative_ci_width']<=.2 and result['lodo_max'] is not None and result['lodo_max']<=.1 and result['loho_max'] is not None and result['loho_max']<=.1 and pol['seed_cv']<=.1)
    return result

def input_tags(g,pol):
    alert=g.score.gt(pol['threshold']).to_numpy()
    z=g[['z_'+x for x in run.CORE]].to_numpy(float);sq=g[['squared_'+x for x in run.CORE]].to_numpy(float)
    tag=alert&(np.abs(z[:,0])>=np.max(np.abs(z[:,1:]),axis=1))
    recon=alert&(sq[:,0]>=np.max(sq[:,1:],axis=1))
    lows=g['head'].map({h:v[0] for h,v in pol['bands'].items()}).to_numpy(float)
    highs=g['head'].map({h:v[1] for h,v in pol['bands'].items()}).to_numpy(float)
    known=np.isfinite(lows)&np.isfinite(highs)
    inside=known&g.sig1_residual_raw.ge(lows).to_numpy()&g.sig1_residual_raw.le(highs).to_numpy()
    delta=g.Signal1.to_numpy()-g.sig1_expected_raw.to_numpy()
    pct=np.divide(np.abs(delta)*100,np.abs(g.sig1_expected_raw),out=np.full(len(g),np.nan),where=np.abs(g.sig1_expected_raw)>1e-9)
    return pd.DataFrame({'alert':alert,'sig1_tag':tag,'sig1_reconstruction_tag':recon,'band_known':known,'inside_band':inside,'delta_raw':delta,'delta_pct':pct,'abs_z':np.abs(z[:,0]),'positive':z[:,0]>0,'negative':z[:,0]<0},index=g.index)

def measures(g,pol):
    tags=input_tags(g,pol);n=len(g);curr=tags.sig1_tag;known=curr&tags.band_known
    r={'n':n,'alerts':int(tags.alert.sum()),'alert_pct':float(tags.alert.mean()*100),'sig1_tags':int(curr.sum()),'sig1_pct':float(curr.mean()*100),'reconstruction_tags':int(tags.sig1_reconstruction_tag.sum()),'tag_disagreement':int((tags.sig1_tag!=tags.sig1_reconstruction_tag).sum()),'sig1_band_known':int(known.sum()),'sig1_inside_band':int((known&tags.inside_band).sum()),'inside_band_pct':float(tags.loc[known,'inside_band'].mean()*100) if known.any() else None,'positive_sig1_tags':int((curr&tags.positive).sum()),'negative_sig1_tags':int((curr&tags.negative).sum()),'delta_abs_median_raw':safe(tags.loc[curr,'delta_raw'].abs().median()),'delta_abs_q95_raw':safe(tags.loc[curr,'delta_raw'].abs().quantile(.95)),'delta_pct_median':safe(tags.loc[curr,'delta_pct'].median()),'abs_z_median':safe(tags.loc[curr,'abs_z'].median())}
    flags=[]
    for seed,t in zip((42,2026,7),pol['seed_thresholds']):flags.append(g['score_'+str(seed)].to_numpy()>t)
    for i,j in ((0,1),(0,2),(1,2)):
        union=int((flags[i]|flags[j]).sum());r[f'seed_jaccard_{i}_{j}']=float((flags[i]&flags[j]).sum()/union) if union else None
        r[f'seed_agreement_{i}_{j}']=float((flags[i]==flags[j]).mean())
    return r,tags

def population(ep,folder,f,req):
    records=[]
    for p in sorted((folder/'evaluated').glob('*.json')):
        info=read(p);day=info['day'];key=ep['machine']+'/'+day
        cached=f['cache'].get(key)
        if cached and all(x['gap']==30 for x in req.values()):rawpath=Path(cached['parquet'])
        else:
            suffix='base' if {x['gap'] for x in req.values()}=={30} else 'g'+run.extract.kernel_hash({h:x['gap'] for h,x in req.items()})[:12]
            rawpath=OUT/'windows'/ep['id']/ep['machine']/'windows'/f'{day}_{suffix}.parquet'
        if not rawpath.exists():continue
        columns=['machine','head','endpoint','day','anchor','fit_allowed','peer_allowed','flag0_rows','flag1_rows','own_ok','n','warmup','boundary','ambiguous',*run.CORE,*[k+'_count' for k in run.CORE]]
        g=run.canonical(pd.read_parquet(rawpath,columns=columns),req)
        good=g.loc[run.clean(g)&g.anchor,['machine','head','endpoint','day']].copy()
        good['unit_ambiguous']=bool(info.get('unit_ambiguity'));records.append(good)
    if not records:return pd.DataFrame(columns=['machine','head','endpoint','day','unit_ambiguous'])
    result=pd.concat(records,ignore_index=True);assert not result.duplicated(['head','endpoint']).any()
    result.to_parquet(folder/'population_audit.parquet',index=False)
    return result

def analyze():
    frozen=read(OUT/'ANALYSIS_FREEZE.json')
    for p,h in frozen['code'].items():assert digest(OUT/p)==h,p
    f=run.open_run();summaries=[];coverage=[];head_rows=[];day_rows=[];diagnostic_rows=[];agreements=[];cases=[];queries={}
    db=duckdb.connect();db.execute('SET threads=2')
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];policies=read(folder/'POLICIES.json')['policies'];valid={}
        for b,v in policies.items():
            for q,pol in v.get('policies',{}).items():
                if pol['status']=='AVAILABLE_PROVISIONAL':valid[f'R{b}Q{q}']=pol
        for b in run.BUDGETS:
            v=policies.get(str(b),{});p=v.get('policies',{}).get(str(b),v)
            coverage.append({'epoch':ep['id'],'machine':ep['machine'],'budget':b,'status':p.get('status','N/D'),'expected_heads':len(ep['heads']),'heads':p.get('heads',0),'calibration_rows':p.get('rows',0),'start':ep['start'],'threshold':p.get('threshold')})
        if not valid:continue
        req=read(folder/'CADENCE.json');pop=population(ep,folder,f,req)
        commonkeys=None;allthree=all(f'R{b}Q{b}' in valid for b in run.BUDGETS)
        common_end=max(p['last_endpoint'] for p in valid.values())+60
        if allthree:
            a,b,c=[str(folder/'scores'/f'R{x}'/'*.parquet').replace('\\','/') for x in run.BUDGETS]
            if all(list((folder/'scores'/f'R{x}').glob('*.parquet')) for x in run.BUDGETS):
                sql=f"SELECT a.head,a.endpoint FROM read_parquet('{a}') a JOIN read_parquet('{b}') b USING(head,endpoint) JOIN read_parquet('{c}') c USING(head,endpoint) WHERE a.endpoint>={common_end}"
                keys=db.execute(sql).df();queries[ep['id']+'_common']=sql;assert not keys.duplicated().any()
                keys.to_parquet(folder/'common_keys.parquet',index=False);commonkeys=pd.MultiIndex.from_frame(keys)
        frames={}
        for name,pol in valid.items():
            rb=pol['reference_budget'];qb=pol['calibration_budget'];cal=pd.read_parquet(folder/f'R{rb}'/f'Q{qb}.parquet')
            diag=diagnostics(cal,pol)
            diag.update(epoch=ep['id'],machine=ep['machine'],policy=name,reference_budget=rb,calibration_budget=qb,threshold=pol['threshold'],seed_cv=pol['seed_cv'],calibration_heads=pol['heads'],calibration_days=pol['days'],calibration_rows=len(cal),fit_last=pol['fit_end'],calibration_last=pol['last_endpoint'],duration_days=(pol['last_endpoint']-pd.Timestamp(ep['start']).timestamp())/86400)
            diagnostic_rows.append(diag)
            paths=sorted((folder/'scores'/f'R{rb}').glob('*.parquet'))
            if not paths:continue
            g=pd.concat([pd.read_parquet(p) for p in paths],ignore_index=True)
            g=g.loc[g.endpoint.ge(pol['last_endpoint']+60)].reset_index(drop=True)
            if g.empty:continue
            assert not g.duplicated(['head','endpoint']).any();frames[name]=g
            for scope,x in [('OWN',g),('COMMON3',g.loc[pd.MultiIndex.from_frame(g[['head','endpoint']]).isin(commonkeys)] if commonkeys is not None else g.iloc[:0])]:
                if x.empty:continue
                vals,tags=measures(x,pol);qualified=pop.loc[pop.endpoint.ge(pol['last_endpoint']+60 if scope=='OWN' else common_end)]
                vals.update(epoch=ep['id'],machine=ep['machine'],policy=name,scope=scope,reference_budget=rb,calibration_budget=qb,qualified_anchors=len(qualified),coverage_pct=len(x)/len(qualified)*100 if len(qualified) else None)
                summaries.append(vals)
                for h,hg in x.groupby('head'):
                    hm,_=measures(hg,pol);hm.update(epoch=ep['id'],machine=ep['machine'],policy=name,scope=scope,head=h);head_rows.append(hm)
                for day,dg in x.groupby('day'):
                    dm,_=measures(dg,pol);dm.update(epoch=ep['id'],machine=ep['machine'],policy=name,scope=scope,day=str(day));day_rows.append(dm)
                if scope=='COMMON3' and rb==qb:
                    t=x[['machine','head','endpoint','day',*run.CORE,'sig1_expected_raw','sig1_raw_z','sig1_residual_raw']].join(tags)
                    t=t.loc[t.sig1_tag&t.band_known&t.inside_band]
                    if len(t):
                        case=t.groupby('head').size().sort_values(ascending=False,kind='stable').index[0]
                        first=t.loc[t['head'].eq(case)].sort_values('endpoint').iloc[0]
                        cases.append({'epoch':ep['id'],'machine':ep['machine'],'policy':name,'head':case,'endpoint':int(first.endpoint),'day':str(first.day),'selection':'MAX_TAG_SIG1_INSIDE_CAL_BAND_HEAD_THEN_FIRST_TIME','raw_sig1':float(first.Signal1),'expected':float(first.sig1_expected_raw),'z_sig1':float(first.sig1_raw_z)})
            print('ANALYZED',ep['id'],name,flush=True)
        for left,right in [('R200Q200','R300Q300'),('R200Q200','R600Q600'),('R300Q300','R600Q600'),('R600Q200','R600Q600'),('R600Q300','R600Q600')]:
            if left not in frames or right not in frames:continue
            a=frames[left][['head','endpoint','score']];b=frames[right][['head','endpoint','score']]
            joined=a.merge(b,on=['head','endpoint'],suffixes=('_left','_right'),validate='1:1')
            joined=joined.loc[joined.endpoint.ge(common_end)]
            if joined.empty:continue
            l=joined.score_left.to_numpy()>valid[left]['threshold'];r=joined.score_right.to_numpy()>valid[right]['threshold'];union=(l|r).sum()
            agreements.append({'epoch':ep['id'],'machine':ep['machine'],'left':left,'right':right,'n':len(joined),'jaccard':float((l&r).sum()/union) if union else None,'agreement':float((l==r).mean()),'left_only':int((l&~r).sum()),'right_only':int((r&~l).sum()),'both':int((l&r).sum())})
    for name,records in [('summary',summaries),('availability',coverage),('head_metrics',head_rows),('day_metrics',day_rows),('calibration_diagnostics',diagnostic_rows),('budget_agreement',agreements),('case_candidates',cases)]:
        pd.DataFrame(records).to_csv(OUT/(name+'.csv'),index=False)
    dump(OUT/'ANALYSIS_QUERIES.json',queries)
    print('ANALYSIS COMPLETE',len(summaries),'summary rows',flush=True)

if __name__=='__main__':
    if '--freeze' in sys.argv:freeze()
    else:analyze()
