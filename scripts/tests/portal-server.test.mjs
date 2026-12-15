import assert from "node:assert/strict";
import { mkdtempSync, mkdirSync, rmSync, writeFileSync } from "node:fs";
import http from "node:http";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";

import { createPortalServer, routeAllowed, validatedUrl } from "../portal-server.mjs";

let directory;
let backend;
let gateway;
let port;
let origin;
let requests;

async function listen(server, listenPort = 0) {
  await new Promise((done) => server.listen(listenPort, "127.0.0.1", done));
  return server.address().port;
}

async function stop(server) {
  server.closeAllConnections();
  await new Promise((done) => server.close(done));
}

before(async () => {
  directory = mkdtempSync(join(tmpdir(), "plant-portal-test-"));
  mkdirSync(join(directory, "assets"));
  writeFileSync(join(directory, "index.html"), "<!doctype html><html><body>Portale collaboratori</body></html>");
  writeFileSync(join(directory, "assets", "app-123.js"), "window.portal = true;");
  writeFileSync(join(directory, ".plant-build.json"), '{"mode":"full-product"}');
  requests = [];
  backend = http.createServer(async (req, res) => {
    const body = [];
    for await (const chunk of req) body.push(chunk);
    requests.push({ path: req.url, method: req.method, headers: req.headers, body: Buffer.concat(body).toString() });
    res.writeHead(req.url.includes("conflict") ? 409 : 200, { "content-type": "application/json" });
    res.end(JSON.stringify({ path: req.url, method: req.method }));
  });
  const backendPort = await listen(backend);
  // Reserve a free port to configure the gateway's exact origin allow-list.
  const probe = http.createServer();
  port = await listen(probe);
  await stop(probe);
  origin = `http://127.0.0.1:${port}`;
  gateway = createPortalServer({ distRoot: directory, backendUrl: `http://127.0.0.1:${backendPort}`, port,
    publicOrigin: "https://portal.company.example", reviewUrl: "https://review.company.example/?review_mode=blinded#review" });
  await listen(gateway, port);
});

after(async () => {
  await stop(gateway);
  await stop(backend);
  rmSync(directory, { recursive: true, force: true });
});

test("serves built static assets and only non-sensitive portal configuration", async () => {
  const home = await fetch(`${origin}/`);
  assert.equal(home.status, 200);
  assert.match(await home.text(), /Portale collaboratori/);
  assert.equal(home.headers.get("cache-control"), "no-cache");
  assert.equal(home.headers.get("x-frame-options"), "DENY");
  const asset = await fetch(`${origin}/assets/app-123.js`);
  assert.match(asset.headers.get("cache-control"), /immutable/);
  assert.deepEqual(await (await fetch(`${origin}/portal-config.json`)).json(), {
    review_url: "https://review.company.example/?review_mode=blinded#review",
    deployment: "intranet", analysis_execution_enabled: false,
    workspace_management_enabled: false,
    access_mode: "collaborative", run_id: null, review_writes_enabled: true,
  });
  assert.equal((await fetch(`${origin}/.plant-build.json`)).status, 404);
  assert.equal((await fetch(`${origin}/app.js`)).status, 404);
});

test("proxies product reads and bounded queries without exposing the analytical surface", async () => {
  const result = await fetch(`${origin}/api/product/runs/run-1/review?limit=20&offset=40`);
  assert.equal(result.status, 200);
  assert.deepEqual(await result.json(), { path: "/product/runs/run-1/review?limit=20&offset=40", method: "GET" });
  assert.equal(result.headers.get("cache-control"), "no-store");
  const beforeCount = requests.length;
  for (const path of ["/api/experiments/run-1", "/api/analysis/runs", "/api/jobs/inventory", "/api/product-evil", "/api/docs"]) {
    assert.equal((await fetch(`${origin}${path}`)).status, 404);
  }
  assert.equal(requests.length, beforeCount);
});

test("preserves audited review bodies, idempotency and version-conflict responses", async () => {
  const body = JSON.stringify({ expected_version: 2, reviewer_label: "Synthetic reviewer", label: "uncertain" });
  const response = await fetch(`${origin}/api/product/runs/run-1/events/event-1/review`, {
    method: "POST", headers: { origin, "content-type": "application/json", "idempotency-key": "test-key", "x-forwarded-user": "ignored" }, body,
  });
  assert.equal(response.status, 200);
  const forwarded = requests.at(-1);
  assert.equal(forwarded.body, body);
  assert.equal(forwarded.headers["idempotency-key"], "test-key");
  assert.equal(forwarded.headers["x-forwarded-user"], undefined);
  const conflict = await fetch(`${origin}/api/product/runs/conflict/evaluation-items/item-1/review`, {
    method: "PUT", headers: { origin, "content-type": "application/json" }, body,
  });
  assert.equal(conflict.status, 409);
});

test("rejects cross-site writes, non-JSON writes, oversized reviews and analysis launches", async () => {
  const path = `${origin}/api/product/runs/run-1/events/event-1/review`;
  const beforeCount = requests.length;
  for (const headers of [{ "content-type": "application/json" }, { origin: "https://other.example", "content-type": "application/json" }, { origin, "content-type": "application/json", "sec-fetch-site": "cross-site" }]) {
    assert.equal((await fetch(path, { method: "POST", headers, body: "{}" })).status, 403);
  }
  assert.equal((await fetch(path, { method: "POST", headers: { origin, "content-type": "text/plain" }, body: "{}" })).status, 415);
  assert.equal((await fetch(path, { method: "POST", headers: { origin, "content-type": "application/json" }, body: "x".repeat(65_537) })).status, 413);
  assert.equal((await fetch(`${origin}/api/product/new-analysis`, { method: "POST", headers: { origin, "content-type": "application/json" }, body: "{}" })).status, 404);
  assert.equal(requests.length, beforeCount);
});

test("validates Host, encoded traversal and public URL configuration", async () => {
  const hostileHost = await new Promise((done) => {
    http.get({ hostname: "127.0.0.1", port, path: "/", headers: { host: "attacker.example" } }, (response) => { response.resume(); done(response.statusCode); });
  });
  assert.equal(hostileHost, 421);
  const rawStatus = await new Promise((done) => {
    http.get({ hostname: "127.0.0.1", port, path: "/assets/%2e%2e%2findex.html" }, (response) => { response.resume(); done(response.statusCode); });
  });
  assert.equal(rawStatus, 400);
  for (const value of ["javascript:alert(1)", "https://user:pass@example.com/", "file:///tmp/test"]) {
    assert.throws(() => validatedUrl(value, "test"));
  }
  assert.throws(() => validatedUrl("https://portal.example/subpath", "test", { originOnly: true }));
  assert.equal(validatedUrl(null, "test"), null);
  assert.equal(routeAllowed("DELETE", "/api/product/runs/run-1/events/event-1/review"), false);
});

test("supports the published HTTPS origin while keeping loopback backend and safe defaults", async () => {
  const status = await new Promise((done) => {
    const request = http.request({ hostname: "127.0.0.1", port, path: "/api/product/runs/run-1/events/event-1/review",
      method: "POST", headers: { host: "portal.company.example", origin: "https://portal.company.example", "content-type": "application/json" } }, (response) => { response.resume(); done(response.statusCode); });
    request.end("{}");
  });
  assert.equal(status, 200);
  assert.throws(() => createPortalServer({ distRoot: directory, backendUrl: "http://remote.example:8001", port }));
});

test("technician mode proxies only neutral reads and blocks every write before upstream", async () => {
  const probe = http.createServer();
  const technicianPort = await listen(probe);
  await stop(probe);
  const backendPort = backend.address().port;
  const server = createPortalServer({
    distRoot: directory,
    backendUrl: `http://127.0.0.1:${backendPort}`,
    port: technicianPort,
    accessMode: "technician_read_only",
  });
  await listen(server, technicianPort);
  const technicianOrigin = `http://127.0.0.1:${technicianPort}`;
  try {
    const config = await (await fetch(`${technicianOrigin}/portal-config.json`)).json();
    assert.equal(config.access_mode, "technician_read_only");
    assert.equal(config.review_writes_enabled, false);
    assert.equal(config.review_url, null);
    assert.equal(config.run_id, null);
    const beforeCount = requests.length;
    assert.equal((await fetch(`${technicianOrigin}/api/product/technician-context`)).status, 200);
    assert.equal((await fetch(`${technicianOrigin}/api/product/technician-workspace?view=overview&method=M1`)).status, 200);
    assert.equal((await fetch(`${technicianOrigin}/api/history/events?limit=25&offset=50`)).status, 200);
    assert.equal(requests.at(-1).path, "/history/events?limit=25&offset=50");
    for (const route of ["drift", "episodes", "head-episodes", "timeline", "context"]) {
      assert.equal((await fetch(`${technicianOrigin}/api/history/${route}?machine=M`)).status, 200);
      assert.equal(requests.at(-1).path, `/history/${route}?machine=M`);
    }
    assert.equal(requests.length, beforeCount + 8);
    for (const [method, path] of [
      ["GET", "/api/product/runs"],
      ["GET", "/api/product/runs/private-run/review"],
      ["POST", "/api/product/runs/private-run/events/E-1/review"],
      ["PUT", "/api/product/review-set/items/P-001"],
      ["POST", "/api/history/events"],
      ["DELETE", "/api/history/cases"],
    ]) {
      assert.equal((await fetch(`${technicianOrigin}${path}`, {
        method,
        headers: { origin: technicianOrigin, "content-type": "application/json" },
        ...(method === "GET" ? {} : { body: "{}" }),
      })).status, 404);
    }
    assert.equal(requests.length, beforeCount + 8);
  } finally {
    await stop(server);
  }
});
