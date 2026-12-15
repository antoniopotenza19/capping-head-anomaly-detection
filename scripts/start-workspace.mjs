// Avvio locale del frontend e del backend del solo modello finale.
// npm start; npm run start:check. Opzioni: --no-open, --skip-build.
import { spawn, spawnSync } from "node:child_process";
import { existsSync, readFileSync } from "node:fs";
import net from "node:net";
import { dirname, join } from "node:path";
import { fileURLToPath } from "node:url";

import { createPortalServer } from "./portal-server.mjs";

const repoRoot = dirname(dirname(fileURLToPath(import.meta.url)));
const backendDir = join(repoRoot, "backend");
const frontendDir = join(repoRoot, "frontend");
const isWindows = process.platform === "win32";
const flags = new Set(process.argv.slice(2));
const port = Number(process.env.PLANT_PORT || 5195);
const backendPort = Number(process.env.PLANT_BACKEND_PORT || 8028);
// Small helpers for logging, failing and running commands without a shell.
const log = (message) => console.log(`[PLANT] ${message}`);
let backendProcess;
let server;
let stopping = false;

function fail(message) { throw new Error(message); }

function run(command, args, { cwd = repoRoot, env = process.env, quiet = false } = {}) {
  const result = spawnSync(command, args, { cwd, env, shell: false, stdio: quiet ? "ignore" : "inherit" });
  return !result.error && result.status === 0;
}

/** Find Python 3.11+ on this computer, preferring 3.12 and 3.11. */
function systemPython() {
  const candidates = isWindows ? [["py", "-3.12"], ["py", "-3.11"], ["python"]] : [["python3.12"], ["python3.11"], ["python3"]];
  for (const [command, ...prefix] of candidates) {
    if (run(command, [...prefix, "-c", "import sys; raise SystemExit(sys.version_info < (3, 11))"], { quiet: true })) return [command, ...prefix];
  }
  fail("Serve Python 3.11 o successivo: installarlo da python.org (Windows) o con Homebrew (macOS), poi rilanciare.");
}

/** Return the project .venv interpreter, creating .venv on first launch. */
function python() {
  if (process.env.PLANT_PYTHON) return process.env.PLANT_PYTHON;
  const venv = join(repoRoot, ".venv", isWindows ? "Scripts/python.exe" : "bin/python");
  if (!existsSync(venv)) {
    if (flags.has("--check")) { systemPython(); return null; }
    const [command, ...prefix] = systemPython();
    log("Creo l'ambiente Python .venv (solo la prima volta).");
    if (!run(command, [...prefix, "-m", "venv", join(repoRoot, ".venv")])) fail("Creazione di .venv non riuscita.");
  }
  return venv;
}

/** Run npm with the same executable that launched this script. */
function npm(args, cwd) {
  // Launched through npm: reuse the same npm, which avoids shell differences between Windows and macOS.
  if (process.env.npm_execpath) return run(process.execPath, [process.env.npm_execpath, ...args], { cwd });
  return spawnSync(`npm ${args.join(" ")}`, { cwd, shell: true, stdio: "inherit" }).status === 0;
}

/** Resolve true when a loopback port is free. */
function freePort(value) {
  return new Promise((done) => {
    const probe = net.createServer();
    probe.once("error", () => done(false));
    probe.listen(value, "127.0.0.1", () => probe.close(() => done(true)));
  });
}

/** Open the interface in the default browser unless --no-open is set. */
function openBrowser(url) {
  if (flags.has("--no-open")) return;
  const [command, args] = isWindows ? ["cmd", ["/c", "start", "", url]] : process.platform === "darwin" ? ["open", [url]] : ["xdg-open", [url]];
  spawn(command, args, { stdio: "ignore", detached: true }).on("error", () => {}).unref();
}

/** Stop gateway and backend once, also on Ctrl+C. */
function shutdown(code = 0) {
  if (stopping) return;
  stopping = true;
  server?.close();
  server?.closeAllConnections?.();
  if (backendProcess && backendProcess.exitCode === null) {
    if (isWindows) spawnSync("taskkill", ["/pid", String(backendProcess.pid), "/T", "/F"], { stdio: "ignore" });
    else backendProcess.kill("SIGTERM");
  }
  process.exitCode = code;
}

/** Check prerequisites, install dependencies, build, then start backend and gateway. */
async function main() {
  if (Number(process.versions.node.split(".")[0]) < 20) fail("Serve Node.js 20 o successivo (nodejs.org).");
  for (const flag of flags) {
    if (!["--operator", "--check", "--no-open", "--skip-build"].includes(flag)) fail(`Opzione non supportata: ${flag}. Il frontend usa solo il modello finale.`);
  }
  const py = python();
  if (flags.has("--check")) {
    log("Modello finale: Node.js e Python 3.11+ disponibili.");
    return;
  }

  const imports = "import duckdb, fastapi, pandas, polars, psutil, pyarrow, torch, uvicorn";
  if (!run(py, ["-c", imports], { quiet: true })) {
    log("Installo le dipendenze del backend (solo la prima volta).");
    // Only the declared runtime dependencies: nothing is built or written inside backend/.
    const project = readFileSync(join(backendDir, "pyproject.toml"), "utf8");
    const runtime = project.match(/^dependencies = \[([\s\S]*?)^\]/m)[1];
    const declared = runtime + project.match(/^ml = \[([\s\S]*?)^\]/m)[1];
    const packages = [...declared.matchAll(/"([^"]+)"/g)].map((match) => match[1]);
    if (!run(py, ["-m", "pip", "install", "--disable-pip-version-check", ...packages])) fail("Installazione delle dipendenze Python non riuscita.");
  }
  if (!flags.has("--skip-build") && !existsSync(join(frontendDir, "node_modules", "vite"))) {
    log("Installo le dipendenze del frontend (solo la prima volta).");
    if (!npm(["ci"], frontendDir)) fail("npm ci nel frontend non riuscito.");
  }
  const env = {
    ...process.env,
    PYTHONPATH: backendDir,
    PYTHONUNBUFFERED: "1",
    PYTHONDONTWRITEBYTECODE: "1",
    V7_RESULT_STORE_ROOT: "",
    PLANT_PORT: String(port),
    PLANT_BACKEND_PORT: String(backendPort),
    PLANT_LOCAL_WORKSPACE_ENABLED: "1",
    PLANT_PORTAL_ACCESS_MODE: "local_operator",
    PLANT_ENVIRONMENT: "local-workspace",
  };
  if (!flags.has("--skip-build")) {
    log("Preparo il frontend.");
    if (!run(process.execPath, [join(frontendDir, "scripts", "build.mjs")], { cwd: frontendDir, env: { ...env, VITE_API_BASE: "/api" } })) fail("Build del frontend non riuscita.");
  }
  if (!(await freePort(port)) || !(await freePort(backendPort))) fail(`Porta ${port} o ${backendPort} occupata: chiudere l'altro avvio o impostare PLANT_PORT e PLANT_BACKEND_PORT.`);

  const backendUrl = `http://127.0.0.1:${backendPort}`;
  backendProcess = spawn(py, ["-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", String(backendPort), "--workers", "1", "--no-proxy-headers"], { cwd: backendDir, env, stdio: "inherit", shell: false });
  backendProcess.once("error", (error) => { console.error(`[PLANT] Backend non avviato: ${error.message}`); shutdown(1); });
  backendProcess.once("exit", (code) => { if (!stopping) shutdown(code || 1); });
  process.on("SIGINT", () => shutdown());
  process.on("SIGTERM", () => shutdown());
  const deadline = Date.now() + 180_000;
  let ready = false;
  while (!stopping && Date.now() < deadline) {
    try { if ((await fetch(`${backendUrl}/health`, { signal: AbortSignal.timeout(1000) })).ok) { ready = true; break; } } catch { /* still starting */ }
    await new Promise((done) => setTimeout(done, 250));
  }
  if (!ready) fail("Il backend non risponde.");
  server = createPortalServer({ distRoot: join(frontendDir, "dist"), backendUrl, port, accessMode: "local_operator" });
  await new Promise((done, reject) => { server.once("error", reject); server.listen(port, "127.0.0.1", done); });
  const url = `http://127.0.0.1:${port}/#execution`;
  log(`Pronto: ${url}  (Ctrl+C per fermare)`);
  openBrowser(url);
}

try { await main(); } catch (error) {
  console.error(`[PLANT] ${error instanceof Error ? error.message : String(error)}`);
  shutdown(1);
}
