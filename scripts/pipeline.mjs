// Keep commands independent from the frontend launcher and from experiment runners.
import { spawn } from 'node:child_process';
import { existsSync } from 'node:fs';
import { fileURLToPath } from 'node:url';

const isWindows = process.platform === 'win32';
const venv = fileURLToPath(new URL(
  isWindows ? '../.venv/Scripts/python.exe' : '../.venv/bin/python',
  import.meta.url,
));
const python = process.env.PLANT_PYTHON || (existsSync(venv) ? venv : isWindows ? 'python' : 'python3');
const child = spawn(python, ['-m', 'app.workspace.cli', ...process.argv.slice(2)], {
  cwd: fileURLToPath(new URL('../backend/', import.meta.url)),
  env: { ...process.env, PYTHONDONTWRITEBYTECODE: '1' },
  stdio: 'inherit',
});
child.on('error', error => {
  console.error(error.message);
  process.exitCode = 1;
});
child.on('exit', code => {
  process.exitCode = code ?? 1;
});
