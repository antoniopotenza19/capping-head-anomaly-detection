import test from 'node:test';
import assert from 'node:assert/strict';
import {WorkspaceExecutionView} from '../workspace-execution-view.js';
import {WorkspaceFolderBrowser} from '../workspace-folder-browser.js';
import {executionPage, hasActiveJobs, planPanel} from '../workspace-execution-templates.js';
import {WorkspaceTemplates} from '../workspace-templates.js';
import {ViewSession} from '../workspace-view-session.js';
import {WorkspaceView} from '../workspace-view.js';
import {seriesChart} from '../workspace-saved-series.js';
import {apiErrorMessage} from '../http-errors.js';

function deferred() {
  let resolve, reject;
  const promise = new Promise((a, b) => {resolve = a; reject = b;});
  return {promise, resolve, reject};
}

test('saved charts use persisted flags and render missing heads as unavailable', () => {
  const data = {
    head: 'H08', heads: [{head: 'H08', alerts: 1, scoreable: 1, unscoreable: 0}],
    offset: 0, total: 1, page_size: 240,
    points: [{window_start: '2026-11-22T07:00:00', window_end: '2026-11-22T07:01:00',
      score: 0.31, threshold: 0.22, alert: true, Signal4: 350}],
  };
  assert.match(seriesChart(data, 'score'), /Soglia salvata/);
  assert.match(seriesChart(data, 'Signal4'), /Finestra oltre soglia/);
  assert.doesNotMatch(seriesChart(data, 'Signal4'), /Soglia salvata/);
  assert.match(seriesChart({...data, points: []}, 'score'), /Grafico non disponibile/);
});

function container() {
  const nodes = new Map();
  return {
    isConnected: true,
    querySelector(selector) {
      if (!nodes.has(selector)) nodes.set(selector, {
        value: '{}', textContent: '', disabled: false, close() {},
      });
      return nodes.get(selector);
    },
  };
}

test('session expires even when routing reuses the same DOM container', () => {
  const session = new ViewSession(), root = container();
  const first = session.begin(root);
  assert.ok(session.active(first));
  session.invalidate();
  const next = session.begin(root);
  assert.ok(!session.active(first) && session.active(next));
  root.isConnected = false;
  assert.equal(session.active(next), false);
});

test('late action errors cannot change a newer page or reenable its buttons', async () => {
  const view = new WorkspaceExecutionView({});
  view.container = container();
  const version = view.session.begin(view.container);
  const pending = deferred(), button = {disabled: false, isConnected: true};
  const result = view.action(version, button, () => pending.promise);
  view.deactivate();
  view.session.begin(view.container);
  view.message('new page');
  pending.reject(new Error('old request'));
  await result;
  assert.equal(view.container.querySelector('#execution-message').textContent, 'new page');
  assert.equal(button.disabled, true);
});

test('saving settings after navigation never renders the previous page', async () => {
  const pending = deferred();
  const view = new WorkspaceExecutionView({request: () => pending.promise});
  view.container = container();
  view.config = {revision: 1};
  const version = view.session.begin(view.container);
  let renders = 0;
  view.render = async () => ++renders;
  const saving = view.saveSettings(version, new FormData());
  view.deactivate();
  pending.resolve({});
  await saving;
  assert.equal(renders, 0);
});

test('late preview and folder errors are ignored after navigation', async () => {
  const pending = deferred();
  const view = new WorkspaceExecutionView({request: () => pending.promise});
  view.container = container();
  const version = view.session.begin(view.container);
  const preview = view.preview(version);
  view.deactivate();
  pending.resolve({id: 'old'});
  await preview;
  assert.equal(view.plan, null);
  const folders = deferred(), root = container();
  const browser = new WorkspaceFolderBrowser({request: () => folders.promise}, root);
  const loading = browser.load('');
  browser.deactivate();
  folders.reject(new Error('old folder request'));
  await loading;
  assert.equal(root.querySelector('#ws-browser-error').textContent, '');
});

test('templates retain final-model identity and diagnostic guard without training controls', () => {
  const html = executionPage({config_file: '<unsafe>', pipeline: {},
    model_name: 'Autoencoder condiviso con compensazione comune limitata'}, []);
  assert.match(html, /Autoencoder condiviso con compensazione comune limitata/);
  assert.match(html, /Inferenza diagnostica/);
  assert.match(html, /type="radio" name="mode" value="production"/);
  assert.match(html, /type="radio" name="mode" value="archive"/);
  assert.match(html, /data-browse="results"/);
  assert.doesNotMatch(html, /<select\b/);
  assert.doesNotMatch(html, /model:train|training_root|training_max_epochs|Addestramento separato/);
  assert.ok(html.includes('&lt;unsafe&gt;') && !html.includes('<unsafe>'));
  assert.equal(hasActiveJobs([{status: 'RUNNING'}]), true);
  assert.equal(hasActiveJobs([{status: 'COMPLETE'}]), false);
});

test('changing the result folder saves the destination with the current source revision', async () => {
  const paths = {data: '/raw', status: '/raw', models: '/model', results: '/old'};
  const expected = {...paths, results: '/new'};
  const view = new WorkspaceExecutionView({request: async (url, options) => {
    assert.equal(url, '/sources');
    assert.deepEqual(options, {method: 'PUT', body: {paths: expected, revision: 2}});
    return {paths: expected, revision: 3};
  }});
  view.container = container();
  view.config = {paths, revision: 2};
  const version = view.session.begin(view.container);
  assert.equal(await view.saveResultsFolder(version, '/new', view.previewRequest), true);
  assert.equal(view.config.revision, 3);
  assert.equal(view.container.querySelector('#active-results-path').textContent, '/new');
});

test('empty plan cannot enable inference and explains protected periods', () => {
  const html = planPanel({ready_days: 0, blocked_days: 3, machines: [],
    profile: {id: 'fixture:G', name: 'Autoencoder condiviso con compensazione comune limitata',
      window_seconds: 60, stride_seconds: 10}});
  assert.match(html, /<details><summary>Identificativo del modello<\/summary>[\s\S]*Autoencoder condiviso con compensazione comune limitata[\s\S]*fixture:G/);
  assert.match(html, /id="inference-ack" type="checkbox" disabled/);
  assert.match(html, /id="inference-start" disabled/);
  assert.match(html, /non riapre il blind/);
});

test('saved-analysis templates remain escaped and independent from transport', () => {
  const templates = new WorkspaceTemplates();
  const html = templates.analyses({items: [
    {id: 'fixture', name: '<script>', status: '<unsafe>', family: 'saved_run'},
  ]}, '');
  assert.ok(html.includes('&lt;script&gt;') && !html.includes('<script>'));
  assert.ok(html.includes('data-run-open="fixture"'));
  const config = {paths: {}, availability: {}, roots: [], revision: 0};
  for (const role of ['data', 'status', 'models', 'results']) {
    config.paths[role] = '<unsafe>';
    config.availability[role] = 'unavailable';
  }
  const sources = templates.sources(config);
  assert.equal((sources.match(/data-browse=/g) || []).length, 4);
  assert.ok(sources.includes('id="workspace-browser"') && !sources.includes('<unsafe>'));
  const files = templates.files({items: [], counts: {}, offset: 0, total: 0},
    {q: '', change: '', kind: '', machine: ''});
  assert.ok(files.includes('id="workspace-search"') && files.includes('id="workspace-scan"'));
});

test('shared action lifecycle restores buttons and returns operation values', async () => {
  const session = new ViewSession(), root = container();
  const version = session.begin(root), button = {disabled: false, isConnected: true};
  const result = await session.run(version, button, async () => {
    assert.equal(button.disabled, true);
    return 'saved';
  }, () => assert.fail('unexpected error'));
  assert.equal(result, 'saved');
  assert.equal(button.disabled, false);
  let message;
  await session.run(version, button, async () => {throw new Error('fixture');}, error => {message = error.message;});
  assert.equal(message, 'fixture');
  assert.equal(button.disabled, false);
});

test('the management page shares stale-response protection with execution', async () => {
  const pending = deferred();
  const view = new WorkspaceView({repo: {request: () => pending.promise}});
  view.container = container();
  view.config = {revision: 4};
  const version = view.session.begin(view.container);
  let renders = 0;
  view.render = async () => ++renders;
  const saving = view.saveSources({data: 'fixture'}, version);
  view.session.invalidate();
  pending.resolve({});
  await saving;
  assert.equal(renders, 0);
});

test('scanning remains a metadata operation with a reusable refresh handler', async () => {
  const calls = [];
  const view = new WorkspaceView({repo: {request: async path => {
    calls.push(path);
    return {complete: false, resumable: true, visited_files: 12};
  }}});
  view.container = container();
  const version = view.session.begin(view.container);
  let refreshed;
  view.refreshWithMessage = async (...args) => {refreshed = args;};
  await view.scan(version);
  assert.deepEqual(calls, ['/scan']);
  assert.equal(refreshed[0], 'files');
  assert.match(refreshed[2], /da continuare.*12 file/);
});

test('saved-run detail is a template, not a model execution callback', () => {
  const html = new WorkspaceTemplates().runDetail({name: '<script>', path: 'fixture',
    summary: [{feature: '<unsafe>'}], notes: '<img>', status: 'COMPLETE', completed: true});
  assert.ok(html.includes('&lt;script&gt;') && html.includes('&lt;unsafe&gt;'));
  assert.ok(html.includes('&lt;img&gt;') && html.includes('workspace-select-run'));
  assert.ok(!html.includes('<script>') && !html.includes('/inference'));
});

test('both API transports use the same readable validation-error formatter', () => {
  const payload = {detail: [{loc: ['body', 'training'], msg: 'Invalid value'}]};
  assert.equal(apiErrorMessage(payload, 'fallback'), 'Invalid value');
  assert.equal(apiErrorMessage(payload, 'fallback', {includeLocation: true}), 'body.training: Invalid value');
  assert.equal(apiErrorMessage({detail: {}}, 'fallback'), 'fallback');
  assert.equal(apiErrorMessage({detail: 'Missing'}, 'fallback'), 'Missing');
});
