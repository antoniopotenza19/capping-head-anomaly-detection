// Local gateway: serves the built frontend and forwards only allowed API routes to FastAPI.
import { createReadStream, existsSync, realpathSync, statSync } from "node:fs";
import http from "node:http";
import { extname, isAbsolute, relative, resolve, sep } from "node:path";

const TYPES = {
  ".html": "text/html; charset=utf-8", ".js": "text/javascript; charset=utf-8",
  ".css": "text/css; charset=utf-8", ".svg": "image/svg+xml", ".png": "image/png",
  ".jpg": "image/jpeg", ".webp": "image/webp", ".ico": "image/x-icon",
  ".woff": "font/woff", ".woff2": "font/woff2", ".json": "application/json; charset=utf-8",
};
const REVIEW_WRITE = /^\/api\/product\/runs\/[A-Za-z0-9][A-Za-z0-9._:-]{0,255}\/(events\/[A-Za-z0-9][A-Za-z0-9._:-]{0,255}\/review|evaluation-items\/[A-Za-z0-9][A-Za-z0-9._:-]{0,255}\/review)$/;
const REQUEST_HEADERS = ["accept", "content-type", "content-length", "idempotency-key", "if-match", "origin", "sec-fetch-site", "x-plant-workspace-token"];
const RESPONSE_HEADERS = ["content-type", "content-disposition", "retry-after", "etag"];

/** Accept only HTTP(S) URLs without credentials, optionally origin-only. */
export function validatedUrl(value, name, { originOnly = false } = {}) {
  if (!value) return null;
  let url;
  try { url = new URL(value); } catch { throw new Error(`${name}: URL HTTP(S) non valida.`); }
  if (!["http:", "https:"].includes(url.protocol) || url.username || url.password) {
    throw new Error(`${name}: usare HTTP(S) senza credenziali nella URL.`);
  }
  if (originOnly && (url.pathname !== "/" || url.search || url.hash)) {
    throw new Error(`${name}: specificare soltanto l'origine, senza percorso o query.`);
  }
  return originOnly ? url.origin : url.href;
}

/** Decide whether the browser may reach a backend route in the given access mode. */
export function routeAllowed(method, pathname, accessMode = "collaborative") {
  const workspace = /^\/api\/product\/workspace\/(capabilities|sources|raw-folder|configuration|directories|scan|files|runs(?:\/[a-f0-9]{24}(?:\/(?:select|windows))?)?|inference\/(plan|replay-plan|production-plan|jobs(?:\/[a-f0-9]{32}(?:\/(stop|resume))?)?))$/.test(pathname);
  if (pathname.startsWith('/api/product/workspace') && !workspace) return false;
  if (workspace) {
    if (accessMode !== "local_operator") return false;
    if (["GET", "HEAD"].includes(method)) return !/\/(select|scan|configuration|raw-folder|plan|replay-plan|production-plan|stop|resume)$/.test(pathname);
    return (method === "PUT" && /\/(sources|raw-folder|configuration)$/.test(pathname)) || (method === "POST" && /\/(scan|select|plan|replay-plan|production-plan|jobs|stop|resume)$/.test(pathname));
  }
  // The final-model application has no historical or experimental browser surface.
  if (accessMode === "local_operator") {
    return ["GET", "HEAD"].includes(method) && pathname === "/health";
  }
  if (/^\/api\/product\/history\/(overview|coverage|provenance|drift|episodes|head-episodes|timeline|context|events|cases|scores|windows|signals|thresholds|references|explanations|model-comparison)$/.test(pathname)) {
    return ["GET", "HEAD"].includes(method);
  }
  if (accessMode === "technician_read_only") {
    return ["GET", "HEAD"].includes(method) && ([
      "/health",
      "/api/product/technician-context",
      "/api/product/technician-workspace",
      "/api/product/ad-v2-export",
      "/api/product/results",
      "/api/product/results-artifact",
    ].includes(pathname) || /^\/api\/history\/(overview|coverage|provenance|drift|episodes|head-episodes|timeline|context|events|cases|scores|windows|signals|thresholds|references|explanations|model-comparison)$/.test(pathname));
  }
  if (["GET", "HEAD"].includes(method)) {
    return pathname === "/health" || /^\/api\/product(?:\/[A-Za-z0-9._:-]+)*\/?$/.test(pathname);
  }
  if (accessMode === "local_operator") return false;
  const match = REVIEW_WRITE.exec(pathname);
  return Boolean(match && (
    (method === "POST" && match[1].startsWith("events/"))
    || (method === "PUT" && match[1].startsWith("evaluation-items/"))
  ));
}

/** Send a JSON response that the browser must not cache. */
function json(response, status, body) {
  response.writeHead(status, { "content-type": "application/json; charset=utf-8", "cache-control": "no-store" });
  response.end(JSON.stringify(body));
}

/** Send a structured, non-retryable error. */
function reject(response, status, code, message) {
  json(response, status, { error: { code, message, retryable: false, details: {} } });
}

/** Production static gateway. It deliberately binds only to loopback in the launcher. */
export function createPortalServer({ distRoot, backendUrl, port, publicOrigin = null, reviewUrl = null, accessMode = "collaborative", runId = null }) {
  const root = realpathSync(distRoot);
  const backend = new URL(backendUrl);
  if (backend.protocol !== "http:" || !["127.0.0.1", "localhost", "[::1]"].includes(backend.hostname)) {
    throw new Error("Il backend del portale deve essere HTTP su loopback.");
  }
  const publishedOrigin = validatedUrl(publicOrigin, "PLANT_PORTAL_ORIGIN", { originOnly: true });
  if (accessMode === "local_operator" && publishedOrigin) throw new Error("La gestione delle cartelle non può essere pubblicata sul portale intranet.");
  const config = Object.freeze({
    review_url: accessMode === "collaborative" ? validatedUrl(reviewUrl, "PLANT_BLINDED_REVIEW_URL") : null,
    deployment: publishedOrigin ? "intranet" : "local",
    analysis_execution_enabled: accessMode === "local_operator",
    workspace_management_enabled: accessMode === "local_operator",
    access_mode: accessMode,
    run_id: accessMode === "technician_read_only" ? runId : null,
    review_writes_enabled: accessMode === "collaborative",
  });
  const origins = new Set([
    `http://localhost:${port}`, `http://127.0.0.1:${port}`, `http://[::1]:${port}`,
    ...(publishedOrigin ? [publishedOrigin] : []),
  ]);
  const hosts = new Set([...origins].map((origin) => new URL(origin).host));

  const server = http.createServer(async (request, response) => {
    response.setHeader("X-Content-Type-Options", "nosniff");
    response.setHeader("Referrer-Policy", "no-referrer");
    response.setHeader("X-Frame-Options", "DENY");
    response.setHeader("Cross-Origin-Resource-Policy", "same-origin");
    if (!hosts.has(request.headers.host)) {
      reject(response, 421, "PORTAL_HOST_REJECTED", "Host non configurato per il portale.");
      return;
    }
    let url;
    let pathname;
    try {
      // Inspect the original path before URL normalization removes dot segments.
      const rawPath = decodeURIComponent(request.url.split("?")[0]);
      if (rawPath.includes("\\") || rawPath.split("/").some((part) => part === ".." || part === ".") || rawPath.includes("//")) {
        throw new Error("Invalid path");
      }
      url = new URL(request.url, `http://${request.headers.host}`);
      pathname = decodeURIComponent(url.pathname);
    } catch {
      reject(response, 400, "PORTAL_PATH_REJECTED", "Percorso non valido.");
      return;
    }
    if (pathname === "/portal-config.json" && ["GET", "HEAD"].includes(request.method)) {
      json(response, 200, config);
      return;
    }
    if (pathname.startsWith("/api") || pathname === "/health") {
      if (!routeAllowed(request.method, pathname, accessMode)) {
        reject(response, 404, "PORTAL_ROUTE_BLOCKED", "Operazione non disponibile dal portale collaboratori.");
        return;
      }
      if (!["GET", "HEAD"].includes(request.method)) {
        if (!origins.has(request.headers.origin) || request.headers["sec-fetch-site"] === "cross-site") {
          reject(response, 403, "PORTAL_ORIGIN_REJECTED", "Salvare la review dalla pagina del portale.");
          return;
        }
        if (!/^application\/json(?:\s*;|$)/i.test(request.headers["content-type"] || "")) {
          reject(response, 415, "PORTAL_JSON_REQUIRED", "La review richiede un documento JSON.");
          return;
        }
      }
      let size = 0;
      if (Number(request.headers["content-length"] || 0) > 65_536) {
        reject(response, 413, "PORTAL_BODY_TOO_LARGE", "La review supera la dimensione massima consentita.");
        return;
      }
      const chunks = [];
      try {
        for await (const chunk of request) {
          size += chunk.length;
          if (size > 65_536) {
            reject(response, 413, "PORTAL_BODY_TOO_LARGE", "La review supera la dimensione massima consentita.");
            return;
          }
          chunks.push(chunk);
        }
      } catch { return; }
      const headers = Object.fromEntries(REQUEST_HEADERS.filter((name) => request.headers[name] !== undefined).map((name) => [name, request.headers[name]]));
      const upstream = http.request({
        hostname: backend.hostname, port: backend.port,
        path: `${pathname.replace(/^\/api(?=\/)/, "")}${url.search}`,
        method: request.method, headers, timeout: 120_000,
      }, (upstreamResponse) => {
        for (const name of RESPONSE_HEADERS) {
          if (upstreamResponse.headers[name] !== undefined) response.setHeader(name, upstreamResponse.headers[name]);
        }
        response.setHeader("Cache-Control", "no-store");
        response.writeHead(upstreamResponse.statusCode || 502);
        upstreamResponse.on("error", () => response.destroy());
        upstreamResponse.pipe(response);
      });
      upstream.once("timeout", () => upstream.destroy(new Error("Backend timeout")));
      upstream.once("error", () => {
        if (!response.headersSent) reject(response, 502, "PORTAL_BACKEND_UNAVAILABLE", "Backend temporaneamente non disponibile. Riprovare.");
        else response.destroy();
      });
      response.once("close", () => { if (!response.writableEnded) upstream.destroy(); });
      upstream.end(Buffer.concat(chunks));
      return;
    }
    if (!["GET", "HEAD"].includes(request.method)) {
      reject(response, 405, "PORTAL_METHOD_BLOCKED", "Metodo non disponibile.");
      return;
    }
    const file = resolve(root, pathname === "/" ? "index.html" : `.${pathname}`);
    if (pathname.split("/").some((part) => part.startsWith(".")) || !existsSync(file)) {
      reject(response, 404, "PORTAL_FILE_NOT_FOUND", "Risorsa non disponibile.");
      return;
    }
    let actual;
    let info;
    try { actual = realpathSync(file); info = statSync(actual); } catch {
      reject(response, 404, "PORTAL_FILE_NOT_FOUND", "Risorsa non disponibile.");
      return;
    }
    const relativePath = relative(root, actual);
    if (isAbsolute(relativePath) || relativePath.startsWith(`..${sep}`) || relativePath === ".." || !info.isFile() || !TYPES[extname(actual)]) {
      reject(response, 404, "PORTAL_FILE_NOT_FOUND", "Risorsa non disponibile.");
      return;
    }
    response.writeHead(200, {
      "content-type": TYPES[extname(actual)], "content-length": info.size,
      "cache-control": pathname.startsWith("/assets/") ? "public, max-age=31536000, immutable" : "no-cache",
    });
    if (request.method === "HEAD") response.end();
    else createReadStream(actual).on("error", () => response.destroy()).pipe(response);
  });
  server.headersTimeout = 15_000;
  server.requestTimeout = 30_000;
  return server;
}
