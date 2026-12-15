"""Finite chronological onboarding, frozen neural weights, no best-period search."""
from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import asdict
from datetime import UTC, datetime
import hashlib
import importlib.util
import json
import math
from functools import lru_cache
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import polars as pl
import torch

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if p.name=='backend').parent
BACK=ROOT/'backend';sys.path.insert(0,str(BACK))
from app.analytics.production_preprocessing import PreprocessingConfig
from app.analytics.head_signal1_raw_shift import RawShiftConfig
from app.analytics.head_signal1_raw_shift_v2 import fit_raw_shift,apply_raw_shift
from app.analytics.segmented_windows import support_requirement
from app.analytics.week_calibration import DayCalibration
from app.ml.pooled_masked_60s import MaskedEnsemble
from scripts import run_plant_normalized_periods as extract

BASE=OUT.parent; D=BASE/'AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1'; F=BASE/'AD_PLANT_HEAD_SIG1_RAW_SHIFT_20261014_V2'
REP=BACK/'data/derived/representative_period'; SOURCE=REP/'AD_PLANT_REPRESENTATIVE_PERIODS_20261006_V1'
CORE=('Signal1','Signal2','Signal3','Signal4'); BUDGETS=(200,300,600)
COUNTS={'M0':20,'M1':10,'M2':10,'M3':30,'M4':36,'M5':36,'M6':15}
MODEL=F/'models/E_R1'; EPS=1e-9

def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):
    Path(p).parent.mkdir(parents=True,exist_ok=True)
    Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def module(name,p):
    spec=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

selection_path=REP/'AD_PLANT_TRAIN_BLOCK_SELECTION_20261008_V1/select_blocks.py'
selection=module('auto_cal_selection_readonly',selection_path)
# Importing the historical module must never direct writes to its old output.
extract.OUT=OUT/'windows';selection.base.OUT=extract.OUT
PeerP1=selection.PeerP1

def open_run():
    assert not (OUT/'COMPLETE.json').exists(),'Closed run: read/verify only'
    f=read(OUT/'FREEZE.json')
    assert sha(OUT/'RAW_MANIFEST.json')==f['raw_manifest_sha256']
    for kind in ('code','protected','models'):
        for p,h in f[kind].items():assert sha(ROOT/p)==h,p
    return f

def freeze():
    assert not (OUT/'FREEZE.json').exists()
    rawroot=Path(read(D/'FREEZE.json')['source_root'])
    seg=pd.read_csv(REP/'AD_PLANT_UNIT_AUDIT_20261008_V1/unit_segments.csv',dtype={'start':str,'end':str})
    epochs=[]
    for row in seg.itertuples():
        end=min(row.end,{'M0':'20260614','M4':'20250921'}.get(row.machine,row.end))
        if row.start>end:continue
        epochs.append({'id':row.segment,'machine':row.machine,'start':row.start,'end':end,'unit_scope':'SOURCE_DOCUMENTED_INTERNAL_CONSISTENCY_NOT_SI_CERTIFIED'})
    epochs.append({'id':'M6_PROVISIONAL_U00','machine':'M6','start':'20260506','end':'20260920','unit_scope':'PROVISIONAL_NO_CONVERSION_UNIT_JUMP_AUDIT_REQUIRED'})
    rawpaths=[];missing=[];jobs=[]
    for ep in epochs:
        ep['heads']=[f'H{i:02d}' for i in range(1,COUNTS[ep['machine']]+1)]
        ep['onboarding_end']=(pd.Timestamp(ep['start'])+pd.Timedelta(days=27)).strftime('%Y%m%d')
        for day in pd.date_range(ep['start'],ep['end']).strftime('%Y%m%d'):
            jobs.append((ep['id'],day))
            paths=[rawroot/f'Macchina {ep["machine"][1:]}'/'Daily data'/day/f'{h}_{day}.parquet' for h in ep['heads']]
            paths.append(rawroot/f'Macchina {ep["machine"][1:]}'/'Daily status'/f'{day}_status.parquet')
            for p in paths:
                if p.exists():rawpaths.append(p)
                else:missing.append(str(p.relative_to(rawroot)))
    rawpaths=sorted(set(rawpaths));manifest=[]
    def record(p):return {'path':str(p.relative_to(rawroot)),'sha256':sha(p),'bytes':p.stat().st_size}
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,item in enumerate(pool.map(record,rawpaths)):
            manifest.append(item)
            if i%5000==0:print('FREEZE RAW',i+1,'/',len(rawpaths),flush=True)
    current={x['path']:x['sha256'] for x in manifest};legacy={}
    for p in (D/'RAW_MANIFEST.json',SOURCE/'RAW_MANIFEST.json'):
        for x in read(p):legacy[str(Path(x['path']))]=x['sha256']
    # Only identical raw input permits historical window reuse.
    candidates={}
    cache_roots=[BACK/'data/derived/normalized_periods',REP,BASE]
    for cr in cache_roots:
        for p in cr.rglob('*_base.json'):
            if OUT in p.parents or 'windows' not in p.parts:continue
            m=p.parent.parent.name;day=p.stem[:8]
            if m not in COUNTS:continue
            key=m+'/'+day
            candidates.setdefault(key,[]).append(p)
    cache={}
    for ep,day in jobs:
        e=next(x for x in epochs if x['id']==ep);m=e['machine'];key=m+'/'+day
        names=[str(Path(f'Macchina {m[1:]}')/'Daily data'/day/f'{h}_{day}.parquet') for h in e['heads']]
        names.append(str(Path(f'Macchina {m[1:]}')/'Daily status'/f'{day}_status.parquet'))
        if not all((n in current)==(n in legacy) and current.get(n)==legacy.get(n) for n in names):continue
        if not any(n in current for n in names):continue
        for p in sorted(candidates.get(key,[])):
            rec=read(p)
            if set(rec.get('gap_by_head',{}).values())!={30}:continue
            data=p.with_suffix('.parquet')
            if rec.get('window_hash') and data.exists() and sha(data)==rec['window_hash']:
                cache[key]={'json':str(p),'json_sha256':sha(p),'parquet':str(data),'sha256':rec['window_hash']};break
    dump(OUT/'RAW_MANIFEST.json',manifest)
    code=[OUT/'run.py',OUT/'PROTOCOL.md',OUT/'test_budget.py',selection_path]
    code+=list((BACK/'app/analytics').glob('*.py'))+list((BACK/'app/ml').glob('*.py'))
    code += [BACK/'scripts'/n for n in ('run_plant_normalized_periods.py','run_m0_representative_period.py','run_m2_segmented_windows.py')]
    protected=[ROOT/n for n in ('docs/THESIS_DECISIONS.md','docs/CHANGELOG_THESIS.md','docs/THESIS_WORKLOG.md','backend/README.md','thesis/README.md')]
    protected+=list((ROOT/'thesis').rglob('*.tex'))
    dump(OUT/'FREEZE.json',{'at':datetime.now(UTC).isoformat(),'authorization':'approved by the author','rawroot':str(rawroot),'epochs':epochs,'jobs':jobs,'missing':missing,'raw_manifest_sha256':sha(OUT/'RAW_MANIFEST.json'),'cache':cache,'code':{str(p.relative_to(ROOT)):sha(p) for p in sorted(set(code))},'protected':{str(p.relative_to(ROOT)):sha(p) for p in protected},'models':{str(p.relative_to(ROOT)):sha(p) for p in MODEL.glob('*')},'no_neural_fit':True,'retrospective':True})
    dump(OUT/'STATUS.json',{'status':'FROZEN_BEFORE_RESULTS'})
    print('FROZEN',len(epochs),'epochs',len(rawpaths),'raw files',len(cache),'reusable days',flush=True)

@lru_cache(maxsize=1)
def raw_map():return {x['path']:x['sha256'] for x in read(OUT/'RAW_MANIFEST.json')}

def raw_verify(ep,day,f):
    # Hash only the exact day about to be read; avoid rehashing all history per stage.
    manifest=raw_map()
    raw=Path(f['rawroot']);m=ep['machine']
    names=[str(Path(f'Macchina {m[1:]}')/'Daily data'/day/f'{h}_{day}.parquet') for h in ep['heads']]
    names.append(str(Path(f'Macchina {m[1:]}')/'Daily status'/f'{day}_status.parquet'))
    for n in names:
        p=raw/n
        if n in manifest:assert p.exists() and sha(p)==manifest[n],n
        else:assert not p.exists(),'Missing source appeared: '+n

def cadence(ep,f):
    raw=Path(f['rawroot'])/f'Macchina {ep["machine"][1:]}'
    result={}
    for h in ep['heads']:
        times=[]
        for day in pd.date_range(ep['start'],ep['onboarding_end']).strftime('%Y%m%d'):
            p=raw/'Daily data'/day/f'{h}_{day}.parquet';cols=['Time','Machine flag',h+' Status']
            if not p.exists() or not all(n in pl.read_parquet_schema(p) for n in cols):continue
            g=pl.read_parquet(p,columns=cols).with_columns(time_us=extract.time_expr())
            g=g.filter((pl.col('Machine flag')=='FLAG0')&pl.col(h+' Status').cast(pl.Float64,strict=False).is_in([0.,1.])&pl.col('time_us').is_not_null()&(pl.col('Time').str.slice(0,10).str.replace_all('-','')==day)).sort('time_us')
            times+=g['time_us'].head(200-len(times)).to_list()
            if len(times)>=200:break
        delta=np.diff(np.unique(times))/1e6;delta=delta[(delta>0)&(delta<=30)]
        value=float(np.median(delta)) if len(delta) else None
        result[h]={'cadence':value,'samples':len(times),'last_us':int(max(times)) if times else None,'gap':max(30,math.ceil(5*value)) if value else 30,'minimum':support_requirement(value,60,.5,3) if value else 3}
    return result

def windows_for(ep,day,f,req):
    key=ep['machine']+'/'+day;c=f['cache'].get(key)
    if c and all(x['gap']==30 for x in req.values()):
        assert sha(c['json'])==c['json_sha256'] and sha(c['parquet'])==c['sha256']
        return read(c['json']),Path(c['parquet'])
    raw_verify(ep,day,f)
    raw=Path(f['rawroot'])/f'Macchina {ep["machine"][1:]}'
    extract.OUT=OUT/'windows'/ep['id'];extract.kernel.RAW=raw;extract.kernel.HEADS=ep['heads']
    gaps={h:x['gap'] for h,x in req.items()};suffix='base' if set(gaps.values())=={30} else 'g'+extract.kernel_hash(gaps)[:12]
    rec=extract.extract_day(ep['machine'],day,raw,ep['heads'],gaps,suffix)
    raw_verify(ep,day,f)
    return rec,extract.OUT/ep['machine']/'windows'/f'{day}_{suffix}.parquet'

def canonical(g,req):
    if g.empty:return g
    g=g.copy();dup=g.duplicated(['machine','head','endpoint'],keep=False)
    if dup.any():
        assert g.loc[dup,'ambiguous'].all()
        g=g.drop_duplicates(['machine','head','endpoint'])
    g['minimum_readings']=g['head'].map({h:x['minimum'] for h,x in req.items()})
    g['window_seconds']=60
    for c in ('anchor','warmup','boundary','ambiguous','fit_allowed','peer_allowed'):g[c]=g[c].fillna(False).astype(bool)
    return g.reset_index(drop=True)

def clean(g):
    mask=g.fit_allowed&g.flag0_rows.gt(0)&g.flag1_rows.eq(0)&g.own_ok.eq(g.n)&~g.warmup&~g.boundary&~g.ambiguous
    for feature in CORE:mask &= g[feature+'_count'].ge(g.minimum_readings)&np.isfinite(g[feature])
    return mask
def provider(g):return g.peer_allowed&g.own_ok.eq(g.n)&~g.warmup&~g.boundary&~g.ambiguous
def prefix(g,mask,b):
    x=g.loc[mask].sort_values(['endpoint','head']);count=x.groupby('head').size();heads=set(count.index[count>=b]);x=x.loc[x['head'].isin(heads)]
    return x.groupby('head',sort=False).head(b).copy()

def quorum_prefix(g,mask,b,required):
    x=g.loc[mask].sort_values(['endpoint','head'])
    rank=x.groupby('head').cumcount()
    completed=x.loc[rank.eq(b-1)].sort_values(['endpoint','head'])
    if len(completed)<required:return x.iloc[:0].copy()
    stop=int(completed.endpoint.iloc[required-1])
    return prefix(x,x.endpoint.le(stop),b)

def unit_jumps(profiles):
    flags=[];previous=None;previous_day=None
    for day,g in profiles.sort_values('day').groupby('day',sort=True):
        if previous is not None:
            now=g.set_index('head');both=now.index.intersection(previous.index)
            for feature in CORE:
                a=previous.reindex(both)[feature].to_numpy(float);b=now.reindex(both)[feature].to_numpy(float)
                ok=np.isfinite(a)&np.isfinite(b)&(np.abs(a)>EPS)&(np.abs(b)>EPS)
                if ok.sum()<4:continue
                ratio=np.abs(b[ok]/a[ok]);fraction=float(((ratio>=100)|(ratio<=.01)).mean())
                if fraction>=.8:flags.append({'day':str(day),'previous_day':str(previous_day),'feature':feature,'heads':int(ok.sum()),'fraction':fraction,'median_ratio':float(np.median(ratio))})
        previous=g.set_index('head');previous_day=day
    return flags

def profiles(g):
    x=g.loc[clean(g)&g.anchor]
    return x.groupby(['day','head'],as_index=False)[list(CORE)].median()

def transform(g,peer_state,sig1_state,role='evaluation'):
    g=g.copy();g['phase']=role
    p=PeerP1.restore(peer_state).transform(g)
    x=apply_raw_shift(g,sig1_state,provider(g))
    for c in x.columns:
        if c.startswith('sig1_'):p[c]=x[c]
    p['z_Signal1']=p.sig1_raw_z
    p['scoreable']=np.isfinite(p[['z_'+v for v in CORE]].to_numpy()).all(axis=1)
    return p

def score(g,model):
    x=g.loc[clean(g)&g.anchor&g.scoreable].copy()
    if x.empty:return x
    pred=model.score(x)
    return x.merge(pred.drop(columns=['day','anchor']),on=['machine','head','endpoint'],validate='1:1')

def calibration(g,b,eligible_heads):
    c=quorum_prefix(g,np.ones(len(g),dtype=bool),b,max(4,math.ceil(.7*eligible_heads)))
    if c['head'].nunique()<4:return {'status':'N/D_INSUFFICIENT_CAL_HEADS','heads':int(c['head'].nunique()),'rows':len(c)},c
    threshold=DayCalibration(c[['day','head','score']]).threshold()
    if not np.isfinite(threshold) or threshold<=EPS:return {'status':'N/D_DEGENERATE_SCORE_THRESHOLD','heads':int(c['head'].nunique()),'rows':len(c)},c
    seeds=[DayCalibration(c[['day','head','score_'+str(s)]].rename(columns={'score_'+str(s):'score'})).threshold() for s in (42,2026,7)]
    bands={}
    for h,q in c.groupby('head'):
        lo,hi=np.quantile(q.sig1_residual_raw,[.01,.99]);bands[h]=[float(lo),float(hi)]
    return {'status':'AVAILABLE_PROVISIONAL','threshold':threshold,'seed_thresholds':seeds,'seed_cv':float(np.std(seeds)/np.mean(seeds)),'heads':int(c['head'].nunique()),'rows':len(c),'days':int(c.day.nunique()),'last_endpoint':int(c.endpoint.max()),'bands':bands},c

def prepare():
    f=open_run();torch.set_num_threads(1);model=MaskedEnsemble.load(MODEL)
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];folder.mkdir(parents=True,exist_ok=True)
        if (folder/'POLICIES.json').exists():continue
        req=cadence(ep,f);dump(folder/'CADENCE.json',req)
        frames=[];audit=[]
        for day in pd.date_range(ep['start'],ep['onboarding_end']).strftime('%Y%m%d'):
            rec,p=windows_for(ep,day,f,req);audit+=rec['audit']
            if rec['window_hash']:frames.append(canonical(pd.read_parquet(p),req))
        pd.DataFrame(audit).to_csv(folder/'raw_audit_onboarding.csv',index=False)
        if not frames:
            dump(folder/'POLICIES.json',{'status':'N/D_NO_WINDOWS','policies':{}});continue
        full=pd.concat(frames,ignore_index=True);full['phase']='fit';full.to_parquet(folder/'onboarding_windows.parquet',index=False)
        profile=profiles(full);profile.to_csv(folder/'unit_profiles.csv',index=False)
        jumps=unit_jumps(profile);dump(folder/'UNIT_AUDIT_ONBOARDING.json',{'flags':jumps,'physical_units_certified':False})
        if jumps:full=full.loc[full.day.astype(str).lt(min(x['day'] for x in jumps))].copy()
        policies={};support=[]
        for b in BUDGETS:
            selected=quorum_prefix(full,clean(full)&full.anchor,b,max(4,math.ceil(.7*len(ep['heads']))))
            if selected['head'].nunique()<4:
                policies[str(b)]={'status':'N/D_INSUFFICIENT_REFERENCE_HEADS','heads':int(selected['head'].nunique())};continue
            endpoint=int(selected.endpoint.max());fit=full.loc[full.endpoint.le(endpoint)].copy().reset_index(drop=True)
            keys=pd.MultiIndex.from_frame(selected[['head','endpoint']]);fitmask=pd.MultiIndex.from_frame(fit[['head','endpoint']]).isin(keys)
            fit['fit_allowed']=fit['fit_allowed']&fitmask
            peer=PeerP1(PreprocessingConfig(machine=ep['machine'],heads=tuple(ep['heads']),minimum_provider_windows=50,minimum_reference_windows=20)).fit(fit)
            _,state=fit_raw_shift(fit,fit_mask=pd.Series(fitmask,index=fit.index),provider_mask=provider(fit),config=RawShiftConfig())
            eligible_refs=sum(state['residual_references'].get(h) is not None and all(peer.state['references'].get(h,{}).get(k) is not None for k in CORE[1:]) for h in ep['heads'])
            budget_folder=folder/f'R{b}';budget_folder.mkdir(exist_ok=True)
            dump(budget_folder/'peer.json',peer.state);dump(budget_folder/'current.json',state)
            selected[['machine','head','endpoint','day']].to_parquet(budget_folder/'reference_selection.parquet',index=False)
            for h in ep['heads']:
                ref=state['individual_references'].get(h);rr=state['residual_references'].get(h)
                support.append({'epoch':ep['id'],'machine':ep['machine'],'budget':b,'head':h,'selected':int((selected['head']==h).sum()),'raw_center':ref['center'] if ref else None,'raw_scale':ref['scale'] if ref else None,'residual_scale':rr['scale'] if rr else None,'sig1_valid':rr is not None,'other_valid':all(peer.state['references'].get(h,{}).get(k) is not None for k in CORE[1:])})
            later=full.loc[full.endpoint.ge(endpoint+60)].copy()
            if later.empty:policies[str(b)]={'status':'N/D_NO_CALIBRATION_FUTURE','fit_end':endpoint};continue
            transformed=transform(later,peer.state,state,'calibration');scored=score(transformed,model)
            policies[str(b)]={'fit_end':endpoint,'policies':{}}
            if scored.empty:
                policies[str(b)]['status']='N/D_NO_SCOREABLE_CALIBRATION';continue
            scored.to_parquet(budget_folder/'calibration_candidates.parquet',index=False)
            for qbudget in ((200,300,600) if b==600 else (b,)):
                pol,cal=calibration(scored,qbudget,eligible_refs);pol.update(reference_budget=b,calibration_budget=qbudget,fit_end=endpoint,eligible_reference_heads=eligible_refs)
                dump(budget_folder/f'Q{qbudget}.json',pol)
                if len(cal):cal.to_parquet(budget_folder/f'Q{qbudget}.parquet',index=False)
                policies[str(b)]['policies'][str(qbudget)]=pol
            policies[str(b)]['status']='PREPARED'
            print('PREPARED',ep['id'],b,{k:v['status'] for k,v in policies[str(b)]['policies'].items()},flush=True)
        pd.DataFrame(support,columns=['epoch','machine','budget','head','selected','raw_center','raw_scale','residual_scale','sig1_valid','other_valid']).to_csv(folder/'reference_support.csv',index=False)
        dump(folder/'POLICIES.json',{'status':'PREPARED','policies':policies})

def evaluate():
    f=open_run();torch.set_num_threads(1);model=MaskedEnsemble.load(MODEL)
    for ep in f['epochs']:
        folder=OUT/'epochs'/ep['id'];policies=read(folder/'POLICIES.json')['policies'];req=read(folder/'CADENCE.json')
        valid={}
        for b,v in policies.items():
            for q,pol in v.get('policies',{}).items():
                if pol['status']=='AVAILABLE_PROVISIONAL':valid[f'R{b}Q{q}']=pol
        if not valid:
            dump(folder/'EVALUATION.json',{'status':'N/D_ALL_POLICIES','epochs':ep['id']});print('N/D',ep['id'],flush=True);continue
        states={int(p['reference_budget']):(read(folder/f'R{p["reference_budget"]}'/'peer.json'),read(folder/f'R{p["reference_budget"]}'/'current.json')) for p in valid.values()}
        common_end=max(p['last_endpoint'] for p in valid.values())+60
        dump(folder/'EVALUATION_PLAN.json',{'common_first_endpoint':common_end,'policies':list(valid),'all_three_diagonal_available':all(f'R{b}Q{b}' in valid for b in BUDGETS)})
        first=pd.to_datetime(min(p['last_endpoint'] for p in valid.values())+60,unit='s').strftime('%Y%m%d')
        unit_profile=pd.read_csv(folder/'unit_profiles.csv',dtype={'day':str})
        initial_flags=read(folder/'UNIT_AUDIT_ONBOARDING.json')['flags'];first_jump=min((x['day'] for x in initial_flags),default=None)
        for day in pd.date_range(first,ep['end']).strftime('%Y%m%d'):
            done=folder/'evaluated'/f'{day}.json'
            if done.exists():continue
            rec,path=windows_for(ep,day,f,req);audit={'day':day,'raw_audit':rec['audit'],'outputs':{}}
            if rec['window_hash']:
                full=canonical(pd.read_parquet(path),req);full['phase']='evaluation';eligible=clean(full)&full.anchor
                day_profile=profiles(full)
                unit_profile=pd.concat([unit_profile.loc[unit_profile.day.ne(day)],day_profile],ignore_index=True)
                jumps=unit_jumps(unit_profile.loc[unit_profile.day.le(day)])
                if jumps:first_jump=min(x['day'] for x in jumps)
                if first_jump and day>=first_jump:
                    audit['unit_ambiguity']='COMMON_SCALE_JUMP_NO_RESTART';audit['unit_jump_flags']=jumps
                    dump(done,audit);continue
                base=full.loc[eligible].copy();audit['qualified_flag0_anchors']=len(base)
                for b,(ps,cs) in states.items():
                    later=full.loc[full.endpoint.gt(ps['fit_last_endpoint'])].copy()
                    if later.empty:continue
                    frame=score(transform(later,ps,cs),model)
                    if frame.empty:continue
                    frame['epoch']=ep['id'];frame['reference_budget']=b;frame['common_future']=frame.endpoint.ge(common_end)
                    frame=frame.loc[frame.endpoint.ge(min(p['last_endpoint'] for p in valid.values() if p['reference_budget']==b)+60)].copy()
                    if frame.empty:continue
                    cols=['machine','head','endpoint','day','epoch','reference_budget','common_future','score','score_42','score_2026','score_7',*CORE,*['z_'+v for v in CORE],*['squared_'+v for v in CORE],'sig1_expected_raw','sig1_history_raw','sig1_common_raw','sig1_residual_raw','sig1_raw_z','sig1_common_reason']
                    dest=folder/'scores'/f'R{b}'/f'{day}.parquet';dest.parent.mkdir(parents=True,exist_ok=True)
                    frame[cols].to_parquet(dest,index=False);audit['outputs'][str(b)]={'path':str(dest),'sha256':sha(dest),'rows':len(frame)}
            dump(done,audit)
            if int(day[-2:])%10==0:print('EVALUATED',ep['id'],day,flush=True)
        unit_profile.to_csv(folder/'unit_profiles_full.csv',index=False)
        dump(folder/'EVALUATION.json',{'status':'COMPLETE_QUALIFIED_FUTURE','common_end':common_end,'policies':list(valid),'unit_ambiguity_from':first_jump})

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['freeze','prepare','evaluate']);args=ap.parse_args()
    {'freeze':freeze,'prepare':prepare,'evaluate':evaluate}[args.stage]()
