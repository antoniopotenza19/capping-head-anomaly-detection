"""Frozen retrospective minute-resolution audit. No fit or policy adoption."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC, datetime
import hashlib
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd
import polars as pl

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if p.name == 'backend').parent
BASE = OUT.parent
D = BASE/'AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1'
F = BASE/'AD_PLANT_HEAD_SIG1_RAW_SHIFT_20261014_V2'
MACHINES = ('M0','M1','M2','M4','M5')
CORE = ('Signal1','Signal2','Signal3','Signal4')

def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x): Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as s: return hashlib.file_digest(s,'sha256').hexdigest()
def sqlpath(p): return str(p).replace('\\','/').replace("'","''")

def freeze():
    assert not (OUT/'FREEZE.json').exists()
    source=read(D/'FREEZE.json'); rawroot=Path(source['source_root'])
    status=pd.read_csv(D/'status_counts.csv',dtype={'day':str})
    jobs=sorted(set(zip(status.machine,status.day)))
    selected=[]; manifest=read(D/'RAW_MANIFEST.json')
    for x in manifest:
        path=Path(x['path']); m=x['machine']; day=path.name[:8] if 'Daily status' in str(path) else path.parent.name
        if (m,day) in set(jobs): selected.append(x)
    def rawcheck(x):
        p=rawroot/x['path']; actual=sha(p)
        assert actual==x['sha256'],f'RAW_CHANGED: {p}'
        return x
    with ThreadPoolExecutor(max_workers=4) as pool: selected=list(pool.map(rawcheck,selected))
    paths=[OUT/'run.py',OUT/'test_minutes.py',OUT/'PROTOCOL.md',D/'FREEZE.json',D/'RAW_MANIFEST.json',D/'status_counts.csv',D/'POLICIES.json',F/'POLICIES.json',F/'raw_reference.csv']
    for m in MACHINES:
        paths += sorted((D/'scores'/m/'D').glob('*.parquet'))
        paths += sorted((F/'scores'/m).glob('*.parquet'))
    protected=[ROOT/x for x in ('docs/THESIS_DECISIONS.md','docs/CHANGELOG_THESIS.md','docs/THESIS_WORKLOG.md','backend/README.md','thesis/README.md')]
    protected+=list((ROOT/'thesis').rglob('*.tex'))
    dump(OUT/'RAW_MANIFEST.json',selected)
    paths.append(OUT/'RAW_MANIFEST.json')
    dump(OUT/'FREEZE.json',{'at':datetime.now(UTC).isoformat(),'run_id':OUT.name,'authorization':'approved by the author','inputs':{str(p.relative_to(ROOT)):sha(p) for p in paths},'protected':{str(p.relative_to(ROOT)):sha(p) for p in protected},'jobs':jobs,'rawroot':str(rawroot),'plans':source['plans'],'raw_verified':len(selected)})
    dump(OUT/'STATUS.json',{'status':'FROZEN_BEFORE_RESULTS'})
    print('FROZEN',len(paths),'derived inputs,',len(selected),'raw files',flush=True)

def integrity():
    f=read(OUT/'FREEZE.json')
    for cat in ('inputs','protected'):
        for p,h in f[cat].items(): assert sha(ROOT/p)==h,p
    return f

def time_expr(): return pl.col('Time').cast(pl.String).str.to_datetime(strict=False).dt.epoch('us')
def valid(c):
    x=pl.col(c).cast(pl.Float64,strict=False)
    return (x.is_not_null() & x.is_finite() & (x>=0) & (x<2**53) & (x==x.floor())).fill_null(False)

def context(raw,m,day,heads):
    p=raw/f'Macchina {m[1:]}'/'Daily status'/f'{day}_status.parquet'
    if not p.exists(): return pl.DataFrame(schema={'bucket':pl.Int64,'complete':pl.Boolean,'all_standby':pl.Boolean})
    schema=pl.read_parquet_schema(p)
    if 'Time' not in schema: return pl.DataFrame(schema={'bucket':pl.Int64,'complete':pl.Boolean,'all_standby':pl.Boolean})
    df=pl.read_parquet(p,columns=['Time',*[h for h in heads if h in schema]])
    df=df.with_columns(*[pl.lit(None,dtype=pl.Float64).alias(h) for h in heads if h not in schema],time_us=time_expr())
    df=df.filter(pl.col('time_us').is_not_null() & (pl.col('Time').cast(pl.String).str.slice(0,10).str.replace_all('-','')==day)).with_columns(bucket=pl.col('time_us')//10_000_000*10)
    ag=[]
    for h in heads: ag += [valid(h).any().alias(h+'_seen'),(valid(h)&pl.col(h).cast(pl.Float64,strict=False).is_in([2.,3.])).any().alias(h+'_nl')]
    return df.group_by('bucket').agg(ag).select('bucket',pl.all_horizontal(*[pl.col(h+'_seen') for h in heads]).alias('complete'),pl.all_horizontal(*[pl.col(h+'_nl') for h in heads]).alias('all_standby'))

def extract_job(job):
    m,day=job; f=read(OUT/'FREEZE.json'); raw=Path(f['rawroot']); heads=sorted(f['plans'][m]['cadence'])
    target=OUT/'ticks'/m/f'{day}.parquet'; auditpath=target.with_suffix('.json')
    if target.exists(): return read(auditpath)
    target.parent.mkdir(parents=True,exist_ok=True)
    ctx=context(raw,m,day,heads); parts=[]; audits=[]
    for h in heads:
        p=raw/f'Macchina {m[1:]}'/'Daily data'/day/f'{h}_{day}.parquet'
        counts=dict(machine=m,head=h,day=day,readings=0,nonok=0,standby=0,nonok_without_standby=0,flag1_readings=0,flag1_nonok=0,flag1_standby=0,flag1_nonok_without_standby=0,raw_rows=0,duplicates=0,incomplete=0,all_standby=0,nonproduction=0)
        cols=['Time','Machine flag',h+' Status']
        if not p.exists() or not all(c in pl.read_parquet_schema(p) for c in cols):
            audits.append(counts); continue
        g=pl.read_parquet(p,columns=cols).with_columns(time_us=time_expr(),valid=valid(h+' Status'))
        g=g.filter(pl.col('time_us').is_not_null() & (pl.col('Time').str.slice(0,10).str.replace_all('-','')==day)).with_columns(bucket=pl.col('time_us')//10_000_000*10,duplicate=pl.col('time_us').is_duplicated())
        before=len(g); g=g.join(ctx,on='bucket',how='left',validate='m:1')
        assert len(g)==before
        counts.update(raw_rows=len(g),duplicates=g['duplicate'].sum(),incomplete=g['complete'].fill_null(False).not_().sum(),all_standby=g['all_standby'].fill_null(False).sum(),nonproduction=g['Machine flag'].is_in(['FLAG0','FLAG1']).not_().sum())
        g=g.filter(pl.col('Machine flag').is_in(['FLAG0','FLAG1']) & pl.col('valid') & ~pl.col('duplicate') & pl.col('complete').fill_null(False) & ~pl.col('all_standby').fill_null(False))
        g=g.with_columns(norm=pl.col(h+' Status').cast(pl.Int64)&pl.lit(-2)).with_columns(nonok=pl.col('norm')!=0,standby=pl.col('norm')==2,err=(pl.col('norm')!=0)&(pl.col('norm')!=2),flag1=pl.col('Machine flag')=='FLAG1')
        counts.update(readings=len(g),nonok=g['nonok'].sum(),standby=g['standby'].sum(),nonok_without_standby=g['err'].sum(),flag1_readings=g['flag1'].sum(),flag1_nonok=(g['flag1']&g['nonok']).sum(),flag1_standby=(g['flag1']&g['standby']).sum(),flag1_nonok_without_standby=(g['flag1']&g['err']).sum())
        if len(g):
            parts.append(g.group_by('bucket').agg(pl.len().alias('readings'),pl.col('err').sum().alias('errors'),pl.col('nonok').sum().alias('all_errors'),pl.col('standby').sum().alias('standby'),pl.col('time_us').filter(pl.col('err')).min().alias('first_error_us'),pl.col('time_us').filter(pl.col('nonok')).min().alias('first_all_us')).with_columns(pl.lit(m).alias('machine'),pl.lit(h).alias('head'),pl.lit(day).alias('day')))
        audits.append(counts)
    if parts: pl.concat(parts).sort(['head','bucket']).write_parquet(target)
    else: pl.DataFrame(schema={'bucket':pl.Int64,'readings':pl.UInt32,'errors':pl.UInt32,'all_errors':pl.UInt32,'standby':pl.UInt32,'first_error_us':pl.Int64,'first_all_us':pl.Int64,'machine':pl.String,'head':pl.String,'day':pl.String}).write_parquet(target)
    dump(auditpath,audits)
    return audits

def extract():
    f=integrity(); jobs=f['jobs']; audits=[]
    with ThreadPoolExecutor(max_workers=3) as pool:
        for i,rows in enumerate(pool.map(extract_job,jobs)):
            audits+=rows
            if i%25==0: print('RAW',i+1,'/',len(jobs),flush=True)
    a=pd.DataFrame(audits); a.to_csv(OUT/'raw_audit.csv',index=False)
    source=pd.read_csv(D/'status_counts.csv',dtype={'day':str})
    joined=source.merge(a,on=['machine','head','day'],validate='1:1',suffixes=('_source','_new'))
    cols=['readings','nonok','standby','nonok_without_standby','flag1_readings','flag1_nonok','flag1_standby','flag1_nonok_without_standby']
    mismatches={c:int(joined[c+'_source'].ne(joined[c+'_new']).sum()) for c in cols}
    dump(OUT/'RAW_QA.json',{'rows':len(joined),'source_rows':len(source),'mismatches':mismatches,'status':'PASS' if not any(mismatches.values()) and len(joined)==len(source) else 'FAIL'})
    assert len(joined)==len(source) and not any(mismatches.values()),mismatches

def interval(t,readings,errors,endpoint,horizon):
    """Future excludes trailing window and a 60s wall-clock guard."""
    lo=int(np.searchsorted(t,endpoint+60,'left')); hi=lo+horizon*6
    if hi>len(t) or t[hi-1]+10>endpoint+86400: return None
    section=t[lo:hi]; gaps=np.diff(np.r_[endpoint+60,section])
    return dict(lo=lo,hi=hi,start=int(section[0]),end=int(section[-1]+10),readings=int(readings[lo:hi].sum()),errors=int(errors[lo:hi].sum()),max_gap=int(gaps.max(initial=0)),elapsed_min=float((section[-1]+10-endpoint)/60))

def washout(t,r,e,endpoint):
    hi=int(np.searchsorted(t,endpoint-10,'right')); lo=hi-90
    if lo<0 or endpoint-t[lo]>3600 or hi<=lo: return None
    return dict(start=int(t[lo]),readings=int(r[lo:hi].sum()),errors=int(e[lo:hi].sum()))

def flags_to_triggers(g,branch):
    t=g.endpoint.to_numpy(np.int64); seg=g.segment.to_numpy(); pos=g['sig1_'+branch].to_numpy(bool)
    run=zero=0; triggers=[]; controls=[]; prev=None; lastseg=None
    for i,(ti,s,p) in enumerate(zip(t,seg,pos)):
        adjacent=prev is not None and ti-prev==60 and s==lastseg
        run=run+1 if adjacent and p else int(p)
        zero=zero+1 if adjacent and not p else int(not p)
        if run>=3: triggers.append(i)
        if zero>=15: controls.append(i)
        prev,lastseg=ti,s
    return np.array(triggers,dtype=int),np.array(controls,dtype=int)

def build_signals():
    integrity(); db=duckdb.connect(); db.execute('SET threads=4'); queries={}
    for m in MACHINES:
        query=f"""SELECT f.*, d.segment, d.z_Signal1, d.z_Signal2,d.z_Signal3,d.z_Signal4,
          f.alert_d AND abs(d.z_Signal1)>=greatest(abs(d.z_Signal2),abs(d.z_Signal3),abs(d.z_Signal4)) sig1_d,
          f.alert_e AND abs(f.sig1_raw_z)>=greatest(abs(d.z_Signal2),abs(d.z_Signal3),abs(d.z_Signal4)) sig1_f
          FROM read_parquet('{sqlpath(F/'scores'/m/'*.parquet')}') f
          JOIN read_parquet('{sqlpath(D/'scores'/m/'D'/'*.parquet')}') d USING(machine,head,endpoint)
          WHERE f.cohort='FLAG0' AND f.anchor AND d.original_flag0_clean AND isfinite(f.score_d) AND isfinite(f.score_e) AND isfinite(d.score)
          ORDER BY f.head,f.endpoint"""
        g=db.execute(query).df(); assert not g.duplicated(['head','endpoint']).any()
        folder=OUT/'signals'; folder.mkdir(exist_ok=True); g.to_parquet(folder/f'{m}.parquet',index=False)
        queries[m]=query; print('SIGNALS',m,len(g),flush=True)
    dump(OUT/'QUERIES.json',queries)

def compare():
    integrity(); allpairs=[]; counts=[]; episodes=[]
    for m in MACHINES:
        sg=pd.read_parquet(OUT/'signals'/f'{m}.parquet')
        ticks=pl.read_parquet(OUT/'ticks'/m/'*.parquet').to_pandas()
        for h,g in sg.groupby('head',sort=True):
            g=g.sort_values('endpoint').reset_index(drop=True); q=ticks.loc[ticks['head'].eq(h)].sort_values('bucket')
            t=q.bucket.to_numpy(np.int64); r=q.readings.to_numpy(np.int64)
            assert np.all(np.diff(t)>0)
            for branch in ('d','f'):
                candidates,controls=flags_to_triggers(g,branch)
                trigger=[]; until=-1
                for idx in candidates:
                    ep=int(g.endpoint.iloc[idx])
                    if ep<until: continue
                    future=interval(t,r,r*0,ep,240)
                    until=future['end'] if future else ep+86400
                    trigger.append(idx); episodes.append(dict(machine=m,head=h,branch=branch,endpoint=ep,refractory_end=until))
                for kind,field in (('WITHOUT_STANDBY','errors'),('WITH_STANDBY','all_errors')):
                    e=q[field].to_numpy(np.int64)
                    sw={}; cw={}
                    for i in trigger:
                        w=washout(t,r,e,int(g.endpoint.iloc[i]))
                        if w and w['errors']==0: sw[i]=w
                    for i in controls:
                        w=washout(t,r,e,int(g.endpoint.iloc[i]))
                        if w and w['errors']==0: cw[i]=w
                    for horizon in (15,60,240):
                        cf={i:interval(t,r,e,int(g.endpoint.iloc[i]),horizon) for i in cw}
                        cf={i:v for i,v in cf.items() if v}
                        available=np.array(sorted(cf),dtype=int); used=[]; matched=0; censored=0
                        for i,w in sw.items():
                            ep=int(g.endpoint.iloc[i]); fs=interval(t,r,e,ep,horizon)
                            if not fs: censored+=1; continue
                            eligible=available[(g.endpoint.to_numpy()[available]>=ep-28*86400)&(g.endpoint.to_numpy()[available]<w['start'])]
                            choice=None
                            for j in eligible[::-1]:
                                fc=cf[j]
                                if fc['end']>=w['start']: continue
                                if not .5*w['readings']<=cw[j]['readings']<=2*w['readings']: continue
                                if not .5*fs['readings']<=fc['readings']<=2*fs['readings']: continue
                                if any(fc['start']<b and fc['end']>a for a,b in used): continue
                                choice=j; break
                            if choice is None: continue
                            j=choice; fc=cf[j]; used.append((fc['start'],fc['end'])); matched+=1
                            row=dict(machine=m,head=h,branch=branch,error_type=kind,horizon=horizon,signal_endpoint=ep,control_endpoint=int(g.endpoint.iloc[j]),washout_start=w['start'],washout_readings=w['readings'],control_washout_readings=cw[j]['readings'])
                            for prefix,x in (('s',fs),('c',fc)):
                                for k,v in x.items(): row[prefix+'_'+k]=v
                                positives=np.flatnonzero(e[x['lo']:x['hi']]>0)
                                row[prefix+'_lead_prod_min']=float((positives[0]+1)/6) if len(positives) else np.nan
                                row[prefix+'_lead_wall_min']=float((t[x['lo']+positives[0]]-row['signal_endpoint' if prefix=='s' else 'control_endpoint'])/60) if len(positives) else np.nan
                                row[prefix+'_standby']=int(q.standby.iloc[x['lo']:x['hi']].sum())
                            allpairs.append(row)
                        counts.append(dict(machine=m,head=h,branch=branch,error_type=kind,horizon=horizon,raw_candidates=len(candidates),episodes=len(trigger),washout_pass=len(sw),censored=censored,matched=matched))
            print('COMPARED',m,h,flush=True)
    pd.DataFrame(allpairs).to_parquet(OUT/'pairs.parquet',index=False)
    pd.DataFrame(episodes).to_parquet(OUT/'episodes.parquet',index=False)
    pd.DataFrame(counts).to_csv(OUT/'coverage.csv',index=False)
    summarize()

def statistics(g):
    n=len(g); delta=(g.s_errors.gt(0).astype(int)-g.c_errors.gt(0).astype(int)).to_numpy()
    groups=g.assign(delta=delta).groupby('head').agg(delta=('delta','sum'),n=('delta','size'))
    rng=np.random.default_rng(42); a=groups.to_numpy(); idx=rng.integers(0,len(a),size=(500,len(a))); sampled=a[idx].sum(axis=1); ci=np.quantile(sampled[:,0]/sampled[:,1]*100,[.025,.975])
    return dict(pairs=n,heads=g['head'].nunique(),risk_signal=float(g.s_errors.gt(0).mean()*100),risk_control=float(g.c_errors.gt(0).mean()*100),delta_pp=float(delta.mean()*100),ci_low=float(ci[0]),ci_high=float(ci[1]),signal_errors=int(g.s_errors.sum()),control_errors=int(g.c_errors.sum()),signal_readings=int(g.s_readings.sum()),control_readings=int(g.c_readings.sum()),signal_rate=float(g.s_errors.sum()/g.s_readings.sum()*10000),control_rate=float(g.c_errors.sum()/g.c_readings.sum()*10000),lead_prod_median=float(g.s_lead_prod_min.median()) if g.s_lead_prod_min.notna().any() else None,lead_wall_median=float(g.s_lead_wall_min.median()) if g.s_lead_wall_min.notna().any() else None)

def summarize():
    pairs=pd.read_parquet(OUT/'pairs.parquet'); rows=[]
    for key,g in pairs.groupby(['machine','branch','error_type','horizon']):
        top=g.groupby('head').s_errors.sum().idxmax()
        for label,x in (('ALL',g),('NO_GAPS_GT30',g.loc[g.s_max_gap.le(30)&g.c_max_gap.le(30)]),('WITHOUT_TOP_HEAD',g.loc[g['head'].ne(top)])):
            if len(x): rows.append(dict(zip(['machine','branch','error_type','horizon'],key))|{'sensitivity':label,'top_head':top}|statistics(x))
    pd.DataFrame(rows).to_csv(OUT/'summary.csv',index=False)
    print('SUMMARY',len(pairs),'pairs',flush=True)

def verify():
    integrity(); p=pd.read_parquet(OUT/'pairs.parquet'); checks={}
    checks['future_strict']=bool((p.s_start>=p.signal_endpoint+60).all() and (p.c_start>=p.control_endpoint+60).all())
    checks['controls_before_signal_washout']=bool((p.c_end<p.washout_start).all())
    checks['no_control_reuse']=not p.duplicated(['machine','head','branch','error_type','horizon','control_endpoint']).any()
    checks['exposure_ticks']=bool((p.s_hi-p.s_lo).eq(p.horizon*6).all() and (p.c_hi-p.c_lo).eq(p.horizon*6).all())
    checks['censor_24h']=bool((p.s_end<=p.signal_endpoint+86400).all() and (p.c_end<=p.control_endpoint+86400).all())
    checks['raw_reconciliation']=read(OUT/'RAW_QA.json')['status']=='PASS'
    checks['nonoverlap_controls']=True
    for _,g in p.groupby(['machine','head','branch','error_type','horizon']):
        x=g.sort_values('c_start'); checks['nonoverlap_controls'] &= bool(np.all(x.c_start.to_numpy()[1:]>=x.c_end.to_numpy()[:-1]))
    dump(OUT/'VALIDATION.json',{'status':'PASS' if all(checks.values()) else 'FAIL','checks':checks,'pairs':len(p)})
    assert all(checks.values()),checks
    print('VALIDATED',len(p),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser(); ap.add_argument('stage',choices=['freeze','extract','signals','compare','verify']); args=ap.parse_args()
    {'freeze':freeze,'extract':extract,'signals':build_signals,'compare':compare,'verify':verify}[args.stage]()
