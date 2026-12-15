import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('budget_run',Path(__file__).with_name('run.py'))
run=importlib.util.module_from_spec(spec);spec.loader.exec_module(run)

def test_prefix_temporal_not_values():
    f=pd.DataFrame({'head':['H01']*4+['H02']*4,'endpoint':[30,10,40,20]*2,'score':[0,999,0,1]*2})
    x=run.prefix(f,np.ones(len(f),bool),2)
    assert set(x.endpoint)=={10,20} and len(x)==4 and x.score.max()==999

def test_incomplete_head_not_backfilled():
    f=pd.DataFrame({'head':['H01']*3+['H02'],'endpoint':[10,20,30,10]})
    assert set(run.prefix(f,np.ones(4,bool),2)['head'])=={'H01'}

def test_quorum_cannot_use_future_heads():
    f=pd.DataFrame({'head':['A','A','B','B','C','C'],'endpoint':[1,2,1,3,100,200]})
    x=run.quorum_prefix(f,np.ones(6,bool),2,2)
    assert x.endpoint.max()==3 and set(x['head'])=={'A','B'}
    later=pd.concat([f,pd.DataFrame({'head':['D','D'],'endpoint':[300,400]})],ignore_index=True)
    pd.testing.assert_frame_equal(x,run.quorum_prefix(later,np.ones(8,bool),2,2))

def test_mad_null_never_scored():
    from app.analytics.head_signal1_regimes import robust_reference
    assert robust_reference(np.ones(200),epsilon=1e-9) is None

def test_reference_calibration_guard():
    f=pd.DataFrame({'head':['H01']*5,'endpoint':[0,60,120,180,240]})
    ref=run.prefix(f,np.ones(5,bool),2);end=ref.endpoint.max()
    cal=run.prefix(f,f.endpoint.ge(end+60),2)
    assert ref.endpoint.max()+60<=cal.endpoint.min() and not set(ref.endpoint)&set(cal.endpoint)

def test_quantile_equal_heads():
    from app.analytics.week_calibration import DayCalibration
    f=pd.DataFrame({'head':['A']*20+['B']*2,'day':['20260101']*22,'score':[0.]*20+[10.]*2})
    assert DayCalibration(f).threshold(q=.5)>0

def test_unit_jump_does_not_convert():
    f=pd.DataFrame([{'head':h,'day':d,**{k:v for k in run.CORE}} for d,v in [('20260101',1.),('20260102',1000.)] for h in ['A','B','C','D']])
    flags=run.unit_jumps(f)
    assert len(flags)==4 and all(x['day']=='20260102' for x in flags)
    assert f.Signal1.max()==1000

def test_sig1_common_excludes_target_and_local_segments():
    from app.analytics.head_signal1_raw_shift_v2 import apply_raw_shift
    from dataclasses import asdict
    from app.analytics.head_signal1_raw_shift import RawShiftConfig
    g=pd.DataFrame({'machine':['M0']*5,'head':['H01','H02','H03','H04','H05'],'endpoint':[100]*5,'segment':[1,2,3,4,5],'Signal1':[100,12,12,12,12]})
    s={'version':'head_signal1_raw_shift_v1','config':asdict(RawShiftConfig()),'individual_references':{h:{'center':10.,'scale':1.,'n':200} for h in g['head']},'residual_references':{h:{'center':0.,'scale':1.,'n':200} for h in g['head']}}
    z=apply_raw_shift(g,s,pd.Series(True,index=g.index))
    assert z.sig1_common_raw.iloc[0]==2 and z.sig1_raw_z.iloc[0]==88
