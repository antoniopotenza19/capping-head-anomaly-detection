import test from 'node:test';
import assert from 'node:assert/strict';
import {pages,readState,stateUrl,sourceTime,sourceIso} from '../results-state.js';
import {pipelineFromForm} from '../workspace-settings.js';
import {WorkspaceView} from '../workspace-view.js';

test('only the final-model workspace is routable and old deep links lose stale scope',()=>{
  assert.deepEqual(Object.keys(pages),['execution','analyses','files','sources']);
  for(const hash of ['', 'overview','events','detail','heads','signals','report','head-detail','unknown']){
    const state=readState(`http://local/?run_id=old&source=history#${hash}`);
    assert.equal(state.view,'execution');
    assert.equal(stateUrl(state),'/#execution');
    assert.equal(state.redirected,true);
  }
  assert.equal(readState('http://local/#analyses').view,'analyses');
  assert.equal(readState('http://local/#analyses').redirected,false);
});

test('source clock remains stable and rejects mixed qualified timestamps',()=>{
  const t=sourceTime('2026-04-01T12:00:00');
  assert.equal(t,Date.UTC(2026,3,1,12));
  assert.equal(sourceIso(t),'2026-04-01T12:00:00');
  assert.ok(Number.isNaN(sourceTime('2026-04-01T12:00:00+02:00')));
});

test('saved-analysis navigation excludes historical and unrelated studies',async()=>{
  const rows=[{id:'G',family:'model_inference'},{id:'old',family:'v7_history'},{id:'study',family:'saved_run'}];
  const view=new WorkspaceView({repo:{request:async()=>({items:rows})}});
  assert.deepEqual((await view.pageData('analyses')).items,[rows[0]]);
});

test('saving inference settings preserves hidden training settings and frozen model identity',()=>{
  const pipeline={model:{profile:'G'},training:{max_epochs:60,prepared_root:'/existing'},inference:{},production:{}};
  const form=new FormData();
  form.set('inference_minimum_file_age_seconds','120');form.set('inference_max_days_per_job','30');
  form.set('inference_machines','M0');
  const next=pipelineFromForm(pipeline,form);
  assert.deepEqual(next.training,pipeline.training);
  assert.deepEqual(next.model,pipeline.model);
  assert.deepEqual(next.inference.machines,['M0']);
});
