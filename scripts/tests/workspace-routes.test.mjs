import assert from 'node:assert/strict';
import {test} from 'node:test';
import {routeAllowed} from '../portal-server.mjs';

const root='/api/product/workspace';
const id='a'.repeat(32);
test('only the local operator can prepare or execute inference',()=>{
  for(const mode of ['collaborative','technician_read_only']) {
    for(const path of ['/inference/plan','/inference/jobs',`/inference/jobs/${id}/resume`]) {
      assert.equal(routeAllowed('POST',root+path,mode),false);
    }
  }
  assert.equal(routeAllowed('POST',root+'/inference/plan','local_operator'),true);
  assert.equal(routeAllowed('POST',root+'/inference/replay-plan','local_operator'),true);
  assert.equal(routeAllowed('POST',root+'/inference/production-plan','local_operator'),true);
  assert.equal(routeAllowed('PUT',root+'/raw-folder','local_operator'),true);
  assert.equal(routeAllowed('POST',root+'/inference/replay-plan','technician_read_only'),false);
  assert.equal(routeAllowed('POST',root+'/inference/production-plan','technician_read_only'),false);
  assert.equal(routeAllowed('PUT',root+'/raw-folder','technician_read_only'),false);
  assert.equal(routeAllowed('POST',root+'/inference/jobs','local_operator'),true);
  assert.equal(routeAllowed('POST',root+`/inference/jobs/${id}/stop`,'local_operator'),true);
});
test('local endpoints accept only the intended methods and identifier shapes',()=>{
  assert.equal(routeAllowed('PUT',root+'/configuration','local_operator'),true);
  assert.equal(routeAllowed('GET',root+'/configuration','local_operator'),false);
  assert.equal(routeAllowed('GET',root+'/inference/jobs','local_operator'),true);
  assert.equal(routeAllowed('GET',root+'/inference/plan','local_operator'),false);
  assert.equal(routeAllowed('POST',root+'/inference/jobs/not-an-id/stop','local_operator'),false);
  assert.equal(routeAllowed('DELETE',root+`/inference/jobs/${id}`,'local_operator'),false);
});
test('there is no generic command runner or training endpoint',()=>{
  for(const path of ['/training','/train','/execute','/inference/jobs/'+id+'/train']) {
    assert.equal(routeAllowed('POST',root+path,'local_operator'),false);
  }
});
test('saved window series are a local read-only operation',()=>{
  const path=root+'/runs/'+'a'.repeat(24)+'/windows';
  assert.equal(routeAllowed('GET',path,'local_operator'),true);
  assert.equal(routeAllowed('GET',path,'technician_read_only'),false);
  assert.equal(routeAllowed('POST',path,'local_operator'),false);
});

test('the final-model gateway excludes historical and experimental resources',()=>{
  for(const path of ['/api/history/overview','/api/product/history/events',
    '/api/product/results','/api/product/technician-context','/api/experiments']) {
    assert.equal(routeAllowed('GET',path,'local_operator'),false);
  }
  assert.equal(routeAllowed('GET','/health','local_operator'),true);
});
