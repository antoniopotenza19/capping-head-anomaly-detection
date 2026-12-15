// Browser smoke test with synthetic operator responses and a real production bundle.
import assert from 'node:assert/strict';
import { once } from 'node:events';
import { createServer } from 'node:net';
import { fileURLToPath } from 'node:url';
import { chromium, expect } from '@playwright/test';
import { createPortalServer } from '../../scripts/portal-server.mjs';

const distRoot = fileURLToPath(new URL('../dist/', import.meta.url));
const probe = createServer();
probe.listen(0, '127.0.0.1');
await once(probe, 'listening');
const { port } = probe.address();
await new Promise(resolve => probe.close(resolve));
const server = createPortalServer({
  distRoot,
  backendUrl: 'http://127.0.0.1:1',
  port,
  accessMode: 'local_operator',
});
const browser = await chromium.launch();
try {
  server.listen(port, '127.0.0.1');
  await once(server, 'listening');
  const page = await browser.newPage();
  const errors = [];
  const requests = [];
  page.on('pageerror', error => errors.push(error.message));
  const roles = ['data', 'status', 'models', 'results'];
  const prefix = '/api/product/workspace';
  const start = new URL(`http://127.0.0.1:${server.address().port}/`);
  await page.route(`${start.origin}/api/**`, async route => {
    const request = route.request();
    const path = new URL(request.url()).pathname;
    requests.push([request.method(), path]);
    if (path === `${prefix}/capabilities`) {
      return route.fulfill({ json: { token: 'synthetic-test-token' } });
    }
    if (path === `${prefix}/sources`) {
      return route.fulfill({
        json: {
          paths: Object.fromEntries(roles.map(role => [role, ''])),
          availability: Object.fromEntries(roles.map(role => [role, 'unavailable'])),
          revision: 0,
          roots: [],
        },
      });
    }
    if (path === `${prefix}/inference/jobs`) return route.fulfill({json: {items: []}});
    return route.fulfill({ status: 404, json: {} });
  });
  await page.goto(new URL('#sources', start).href);
  await expect(page.getByRole('heading', { name: 'Cartelle del progetto' })).toBeVisible();
  await expect(page.locator('#workspace-sources input')).toHaveCount(4);
  await expect(page.getByRole('link', { name: 'Esecuzioni e modello' })).toBeVisible();
  assert.deepEqual(requests, [['GET', `${prefix}/capabilities`], ['GET', `${prefix}/sources`]]);
  await expect(page.locator('#navigation a')).toHaveText([
    'Esecuzioni e modello', 'Analisi salvate', 'Nuovi file', 'Cartelle',
  ]);
  for (const hash of ['', 'overview', 'events', 'detail', 'heads', 'signals', 'report', 'unknown']) {
    const target = new URL(`/?source=history&run_id=retired#${hash}`, start);
    await page.goto(target.href);
    await expect(page.getByRole('heading', {name: 'Esecuzioni e modello', exact: true})).toBeVisible();
    await expect(page).toHaveURL(new URL('/#execution', start).href);
    await expect(page.locator('#pipeline-settings [name^="training_"]')).toHaveCount(0);
  }
  assert.ok(requests.every(([, path]) => path.startsWith(prefix)), 'No historical browser requests');
  await page.setViewportSize({width: 390, height: 844});
  await page.getByRole('button', {name: 'Menu', exact: true}).click();
  await expect(page.locator('#navigation')).toHaveClass(/open/);
  assert.deepEqual(errors, []);
} finally {
  await browser.close();
  server.close();
}
