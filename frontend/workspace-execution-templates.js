// HTML templates of the "Esecuzioni e modello" page: sources, plan, confirmation and jobs.
import {esc} from './results-charts.js';
import {day, grid, number} from './workspace-ui.js';
import {folderDialog} from './workspace-templates.js';
import {configurationPanel} from './workspace-settings.js';

const labels = {
  QUEUED: 'In coda', RUNNING: 'In esecuzione', COMPLETE: 'Completata',
  FAILED: 'Errore', STOPPED: 'Fermata', INTERRUPTED: 'Interrotta',
};
const terminal = new Set(['COMPLETE', 'FAILED', 'STOPPED', 'INTERRUPTED']);
/** Indica se almeno un job non ha ancora raggiunto uno stato conclusivo. */
export const hasActiveJobs = items => items.some(job => !terminal.has(job.status));

/** Mostra stato e azioni dei job, senza avviare elaborazioni. */
export function jobTable(items) {
  return grid(['Elaborazione', 'Stato', 'Avanzamento', 'Output / errore', ''], items.map(job => {
    const action = ['FAILED', 'STOPPED', 'INTERRUPTED'].includes(job.status)
      ? `<button class="btn" data-job-resume="${esc(job.id)}">Riprendi</button>`
      : !terminal.has(job.status)
        ? `<button class="btn" data-job-stop="${esc(job.id)}">Ferma a fine data</button>`
        : job.status === 'COMPLETE' ? '<a class="btn" href="#analyses">Apri analisi salvate</a>' : '';
    return [
      `<b>${({archive_replay: 'Analisi da archivio', production: 'Analisi di nuovi dati'})[job.mode] || 'Analisi incrementale'}</b>
      <small>${day(job.created_at?.slice(0, 10).replaceAll('-', ''))} · ${esc(job.created_at?.slice(11, 16) || '—')} UTC</small>`,
      esc(labels[job.status] || job.status),
      `${number(job.completed_days)} / ${number(job.total_days)}<small>${esc(job.current)}</small>`,
      `${job.error ? `<p role="alert">${esc(job.error)}</p>` : ''}
      <details><summary>Dettagli tecnici</summary>
        <p class="ws-path-text">${esc(job.id)}<br>${esc(job.output)}</p></details>`,
      action,
    ];
  }));
}

/** Presenta date ammissibili e limiti del piano prima della conferma. */
export function planPanel(plan) {
  const archive = plan.mode === 'archive_replay';
  const production = plan.mode === 'production';
  const columns = archive
    ? ['Macchina', 'Prima data pronta', 'Ultima data pronta', 'Date pronte', 'Date scartate']
    : ['Macchina', 'Già elaborata fino al', 'Ripartenza prevista',
      'Dati presenti fino al', 'Limite autorizzato', 'Date pronte', 'Date oltre limite'];
  const rows = plan.machines.map(machine => archive
    ? [esc(machine.machine), day(machine.first_ready), day(machine.last_ready),
      number(machine.ready_days), number(machine.blocked_days)]
    : [esc(machine.machine), day(machine.last_day), day(machine.next_day),
      day(machine.available_until), day(machine.authorized_end),
      number(machine.ready_days), number(machine.blocked_days)]);
  const issues = plan.machines.flatMap(machine => machine.issues || (machine.issue ? [machine.issue] : []))
    .slice(0, 10).map(issue => `<li>${esc(issue)}</li>`).join('');
  const limit = plan.settings?.inference?.max_days_per_job;
  const batch = archive && plan.ready_days === limit
    ? `<p>Questa analisi include fino a ${number(limit)} giornate. Scegli un altro intervallo per le date successive.</p>` : '';
  const empty = plan.ready_days ? '' : archive
    ? '<p class="notice nd">Nessuna data dell’archivio originale è pronta. Controlla il periodo e la presenza di letture e status.</p>'
    : production ? '<p class="notice nd">Nessuna nuova giornata pronta nel periodo operativo. Controlla cartella, macchine abilitate e date.</p>'
    : `<p class="notice nd">Nessuna nuova data autorizzata.
      Il comando resta disabilitato: non riapre il blind e non attraversa cambi di unità.</p>`;
  return `<div class="ws-run-scope">
    <p><b>${number(plan.ready_days)} date elaborabili</b> · ${number(plan.blocked_days)} ${archive ? 'date scartate' : 'date fuori limite'}.
      Finestre da ${plan.profile.window_seconds} s, passo ${plan.profile.stride_seconds} s.</p>
    ${grid(columns, rows)}${issues ? `<details><summary>Perché alcune date sono escluse</summary><ul>${issues}</ul></details>` : ''}
    ${archive ? '<p>La nuova analisi ricalcola giorni del periodo verificato con i file originali e si salva separatamente.</p>' : ''}
    ${production ? `<p>Dati nuovi dal ${day(plan.operating_period.start)} al ${day(plan.operating_period.end)}. L’analisi usa il modello e le soglie pubblicati.</p>` : ''}
    ${empty}${batch}
    <label class="ws-check"><input id="inference-ack" type="checkbox" ${plan.ready_days ? '' : 'disabled'}>
      Confermo la sola inferenza: le segnalazioni restano diagnostiche, senza nuovo training o calibrazione.</label>
    <div class="ws-actions"><button class="btn primary" id="inference-start" disabled>
      ${archive || production ? 'Avvia analisi' : 'Continua dall’ultima data elaborata'}</button></div>
    <details><summary>Identificativo del modello</summary>
      <p>${esc(plan.profile.profile_name || plan.profile.name || 'Modello finale')}</p>
      ${plan.profile.architecture_name ? `<p>${esc(plan.profile.architecture_name)}</p>` : ''}
      <p class="ws-path-text">${esc(plan.profile.id)}</p></details>
  </div>`;
}

/** Form that chooses the raw data folder and the machines to analyse. */
function rawFolderForm(config) {
  const paths = config.paths || {};
  const shared = paths.data && paths.data === paths.status;
  const machines = config.pipeline?.inference?.machines || [];
  const mode = config.pipeline?.production?.enabled ? 'production' : 'archive';
  return `<form id="workspace-raw-source">
    <div class="ws-folders">
      <section class="ws-folder-card">
        <div class="ws-folder-heading"><img class="icon" src="/icons/waveform.svg" alt=""><h3>Dati grezzi</h3></div>
        <p id="active-raw-path" class="ws-folder-path">${esc(paths.data || 'Cartella da scegliere')}</p>
        <div id="active-status-folder" ${shared || !paths.status ? 'hidden' : ''}>
          <small>Status delle testine</small><p id="active-status-path" class="ws-folder-path">${esc(paths.status || '')}</p>
        </div>
        <input id="path-raw" type="hidden" name="folder" value="${esc(shared ? paths.data : '')}">
        <button class="btn" type="button" data-browse="raw">Cambia sorgente</button>
      </section>
      <section class="ws-folder-card ws-output-folder">
        <div class="ws-folder-heading"><img class="icon" src="/icons/file-text.svg" alt=""><h3>Destinazione dei risultati</h3></div>
        <p id="active-results-path" class="ws-folder-path">${esc(paths.results || 'Cartella da scegliere')}</p>
        <input id="path-results" type="hidden" value="${esc(paths.results || '')}">
        <button class="btn" type="button" data-browse="results">Cambia destinazione</button>
      </section>
    </div>
    <fieldset class="ws-mode"><legend>Tipo di analisi</legend>
      <div class="ws-mode-options">
        <label class="ws-mode-option"><input type="radio" name="mode" value="production" ${mode === 'production' ? 'checked' : ''}>
          <span><b>Dati nuovi</b><small>Elabora le giornate nel periodo operativo.</small></span></label>
        <label class="ws-mode-option"><input type="radio" name="mode" value="archive" ${mode === 'archive' ? 'checked' : ''}>
          <span><b>Archivio verificato</b><small>Ricalcola i risultati del periodo della tesi.</small></span></label>
      </div>
    </fieldset>
    <div class="ws-run-filters">
      <fieldset class="ws-machine-options"><legend>Macchina</legend><div class="ws-machine-pills">
        <label><input type="radio" name="machine" value="" checked> Tutte</label>
        ${machines.map(name => `<label><input type="radio" name="machine" value="${esc(name)}"> ${esc(name)}</label>`).join('')}
      </div></fieldset>
      <fieldset class="ws-date-range"><legend>Periodo facoltativo</legend><div>
        <label>Dal<input type="date" name="start"></label>
        <label>Al<input type="date" name="end"></label>
      </div></fieldset>
    </div>
    <div class="ws-actions ws-verify-actions"><button class="btn primary" type="submit">Verifica dati</button>
      <button class="btn" id="production-settings" type="button">Impostazioni dati nuovi</button>
      <a class="btn" href="#sources">Cartelle avanzate</a>
      </div>
  </form>`;
}

/** Compone configurazione e stato dei job nella pagina di inferenza. */
export function executionPage(config, jobs) {
  return `<div class="workspace execution-workspace">
    <div class="ws-model-banner"><img class="icon" src="/icons/graph.svg" alt="">
      <div><b>${esc(config.model_name || 'Modello finale')}</b>
        <p>Inferenza diagnostica con riferimenti e soglie salvati.</p></div>
    </div>
    <p id="execution-message" class="ws-message" role="status"></p>
    <section class="card ws-run-workbench"><h2>Prepara un’analisi</h2>
      ${rawFolderForm(config)}
      <div id="inference-plan"></div></section>
    <section class="card">
      <div class="section-head"><h2>Elaborazioni locali</h2>
        <button id="inference-refresh" class="btn">Aggiorna stato</button></div>
      <div id="inference-jobs">${jobTable(jobs)}</div></section>
    <section id="central-settings" class="card">${configurationPanel(config)}</section>
    ${folderDialog(config.roots || [])}
  </div>`;
}
