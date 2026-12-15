import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd

spec=importlib.util.spec_from_file_location('minute_run',Path(__file__).with_name('run.py'))
run=importlib.util.module_from_spec(spec); spec.loader.exec_module(run)

def test_future_guard_and_ticks():
    t=np.arange(0,20000,10); r=np.ones(len(t),dtype=int)
    f=run.interval(t,r,r*0,600,15)
    assert f['start']==660 and f['hi']-f['lo']==90 and f['end']==1560

def test_gap_clock_and_censor():
    t=np.r_[np.arange(0,700,10),np.arange(2000,4000,10)]; r=np.ones(len(t),dtype=int)
    f=run.interval(t,r,r*0,600,15)
    assert f['max_gap']==1310 and f['elapsed_min']>15
    assert run.interval(t,r,r*0,600,240) is None

def test_washout_no_future():
    t=np.arange(0,3000,10); r=np.ones(len(t),dtype=int); e=r*0; e[100]=1
    assert run.washout(t,r,e,1000)['errors']==0
    assert run.washout(t,r,e,1010)['errors']==1
    assert run.washout(t,r,e,100) is None

def test_trigger_resets_on_gap_and_segment():
    g=pd.DataFrame({'endpoint':[60,120,180,300,360,420,480,540], 'segment':[1,1,1,1,1,2,2,2], 'sig1_f':[True]*8})
    triggers,_=run.flags_to_triggers(g,'f')
    assert list(triggers)==[2,7]

def test_control_past_only():
    g=pd.DataFrame({'endpoint':np.arange(60,1260,60),'segment':[1]*20,'sig1_f':[False]*19+[True]})
    _,controls=run.flags_to_triggers(g,'f')
    assert list(controls)==list(range(14,19))
