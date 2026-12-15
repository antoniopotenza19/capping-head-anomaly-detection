// HTML templates of the "Analisi salvate", "Nuovi file" and "Cartelle" pages.
import {esc} from './results-charts.js';
import {number, bytes, day, option, grid} from './workspace-ui.js';

const roles = {data: 'Letture', status: 'Status delle testine', models: 'Modelli e riferimenti', results: 'Destinazione dei risultati'};
const changes = {new: 'Nuovo', changed: 'Modificato', unchanged: 'Invariato', missing: 'Non ritrovato'};
const readiness = {metadata_only: 'Solo metadati', recent: 'Recente / possibile scrittura', empty: 'File vuoto'};
const availability = {available: 'Disponibile', unavailable: 'Non disponibile', not_allowed: 'Fuori dalle radici consentite'};
const analysisStatus = {
  COMPLETE_INFERENCE_DIAGNOSTIC: 'Completata',
};
const inferenceColumns = {
  machine: 'Macchina', day: 'Data', rows: 'Finestre totali',
  scoreable: 'Finestre valutabili', alerts: 'Finestre segnalate',
};

/** Render the same bounded folder picker in the guided and advanced views. */
export function folderDialog(roots) {
  return `<dialog id="workspace-browser" class="ws-dialog" aria-labelledby="ws-browser-title">
    <h2 id="ws-browser-title">Scegli una cartella</h2>
    <fieldset id="ws-root" class="ws-browser-roots"><legend>Dischi e cartelle disponibili</legend>
      ${roots.map((root, index) => `<label><input type="radio" name="workspace-root"
        value="${esc(root.id)}" ${index === 0 ? 'checked' : ''}><span>${esc(root.path)}</span></label>`).join('')}
    </fieldset>
    <p id="ws-browser-path" class="ws-path-text"></p><div id="ws-directories"></div>
    <p id="ws-browser-error" role="alert"></p>
    <div class="ws-actions"><button class="btn" id="ws-up" type="button">Cartella superiore</button>
      <button class="btn primary" id="ws-choose" type="button">Usa questa cartella</button>
      <button class="btn" id="ws-close" type="button">Annulla</button></div>
  </dialog>`;
}

/** Pure renderers: they receive API data and return HTML, without requests. */
export class WorkspaceTemplates {
  /** Render one saved run without coupling the template to API requests. */
  runDetail(detail) {
    const inference = detail.family === 'model_inference';
    const headers = [...new Set(detail.summary.flatMap(Object.keys))];
    const summary = headers.length
      ? grid([...headers.map(header => inference ? inferenceColumns[header] || header : header),
          ...(inference ? ['Grafici'] : [])],
        detail.summary.map(row => [...headers.map(header => {
          const value = row[header] ?? '';
          if (inference && header === 'day') return esc(day(value));
          if (inference && ['rows', 'scoreable', 'alerts'].includes(header)) return number(value);
          return esc(value);
        }), ...(inference ? [`<button class="btn" type="button" data-series-machine="${esc(row.machine)}"
          data-series-day="${esc(row.day)}" aria-pressed="false">Vedi grafici</button>`] : [])]))
      : '<p>Nessuna tabella summary.csv disponibile. Consulta la sintesi, se presente.</p>';
    const mode = 'Risultati del modello finale per macchina e giornata.';
    return `<h2 class="ws-path-text">${esc(detail.title || detail.name)}</h2>
      <details><summary>Provenienza dell’analisi</summary>
        <p class="ws-path-text">${esc(detail.name)}<br>${esc(detail.path)}<br>${esc(detail.status)}</p></details>
      <p>${mode}${detail.example ? ' Dati sintetici.' : ''}</p><div class="ws-actions">
        <button class="btn primary" id="workspace-select-run" ${detail.completed ? '' : 'disabled'}>
          Seleziona per consultazione</button>
        <span>${esc(analysisStatus[detail.status] || detail.status)}</span></div>${summary}
      ${inference ? '<section id="ws-series" aria-label="Grafici dell’analisi"></section>' : ''}
      ${detail.summary_truncated ? '<p>Mostrate le prime 200 righe salvate.</p>' : ''}
      ${detail.notes ? `<details open class="ws-notes"><summary>Sintesi salvata della run</summary><pre>${esc(detail.notes)}</pre></details>` : ''}`;
  }

  /** Render source folders and their bounded picker. */
  sources(config) {
    const fields = Object.entries(roles).map(([role, title]) => `<div class="ws-path">
      <label for="path-${role}">${title}<span class="ws-tag ${config.availability[role]}">
        ${esc(availability[config.availability[role]])}</span></label>
      <div><input id="path-${role}" name="${role}" value="${esc(config.paths[role])}" autocomplete="off"
        spellcheck="false" placeholder="Cartella assoluta, oppure lascia vuoto">
        <button class="btn" type="button" data-browse="${role}">Sfoglia</button></div></div>`).join('');
    const roots = config.roots.map(root => `<p class="ws-path-text">${esc(root.path)}
      <small>${root.available ? 'Disponibile' : 'Disco non disponibile'}</small></p>`).join('');
    return `<div class="ws-layout"><section class="card"><h2>Cartelle del progetto</h2>
      <p>Scegli letture, status, archivio del modello e cartella in cui il backend salverà i file delle nuove analisi.</p>
      <form id="workspace-sources">${fields}<div class="ws-actions">
        <button class="btn primary" type="submit">Salva cartelle</button>
        <span>Profilo locale · revisione ${number(config.revision)}</span></div></form></section>
      <aside class="card ws-help"><h2>Un flusso separato in tre passi</h2>
        <ol><li>Configura le cartelle.</li><li>Cerca i nuovi file e controlla l’inventario.</li>
          <li>Consulta un’analisi già salvata.</li></ol>
        <p>Letture e status possono condividere una cartella; i risultati devono essere separati dagli ingressi.</p>
        <h3>Radici consentite</h3>${roots}
        <small>Per aggiungere un altro disco, configura PLANT_WORKSPACE_ROOTS nell’avvio locale.
          Le cartelle mancanti restano memorizzate, senza cancellazioni.</small></aside></div>
      ${folderDialog(config.roots)}`;
  }

  /** Render inventory metadata, filters and pagination. */
  files(payload, filters) {
    const scan = payload.last_scan;
    const counters = Object.entries(changes).map(([key, title]) =>
      `<div><b>${number(payload.counts[key])}</b><span>${title}</span></div>`).join('');
    const scanned = scan
      ? `Ultima scansione: ${esc(scan.at.replace('T', ' ').replace('Z', ' UTC'))} · ${number(scan.visited_files)} file visitati · ${scan.complete ? 'completata' : 'parziale'}`
      : 'Nessuna scansione salvata per queste cartelle.';
    const rows = payload.items.map(row => [
      `<span class="ws-path-text">${esc(row.relative_path)}</span>`, esc(row.machine),
      esc(row.kind === 'unknown' ? 'Da classificare' : row.kind === 'data' ? 'Letture' : 'Status'),
      bytes(row.bytes), `<span class="ws-tag ${row.change}">${esc(changes[row.change])}</span>`, esc(readiness[row.readiness]),
    ]);
    const warning = scan && !scan.complete ? `<p class="notice nd">Inventario parziale: limite di tempo,
      profondità o accesso. Nessun file non ritrovato viene dedotto da una scansione parziale.
      Restringi le cartelle per completare l’inventario.</p>` : '';
    return `<section class="card ws-discovery"><div class="section-head"><div><h2>Inventario dei file</h2>
      <p>Nuovo significa “non presente nella scansione precedente”, non “non ancora valutato dal modello”.</p></div>
      <button class="btn primary" id="workspace-scan">Cerca nuovi file</button></div>
      <div class="ws-counters">${counters}</div><p>${scanned}</p>${warning}
      <small>Solo nome, dimensione e data di modifica. Nessuna verifica del contenuto o della compatibilità
        con il modello; i file recenti possono essere ancora in scrittura.</small></section>
      <section class="card"><form id="workspace-search" class="ws-filters">
        <label>Cerca nel percorso<input name="q" value="${esc(filters.q)}" placeholder="Nome file, data o cartella"></label>
        <label>Variazione<select name="change">${option('', 'Tutte', filters.change)}
          ${Object.entries(changes).map(([key, title]) => option(key, title, filters.change)).join('')}</select></label>
        <label>Tipo<select name="kind">${[['', 'Tutti'], ['data', 'Letture'], ['status', 'Status'], ['unknown', 'Da classificare']]
          .map(([key, title]) => option(key, title, filters.kind)).join('')}</select></label>
        <label>Macchina<input name="machine" value="${esc(filters.machine)}" placeholder="Es. M0"></label>
        <button class="btn" type="submit">Filtra</button></form>
        ${grid(['File', 'Macchina', 'Tipo', 'Dimensione', 'Variazione', 'Disponibilità'], rows)}
        <div class="ws-actions"><span>${number(payload.total)} risultati · ${number(payload.offset + 1)}–${number(Math.min(payload.offset + payload.items.length, payload.total))}</span>
          <button class="btn" data-file-page="${Math.max(0, payload.offset - 100)}" ${payload.offset ? '' : 'disabled'}>Precedenti</button>
          <button class="btn" data-file-page="${payload.offset + 100}" ${payload.offset + 100 < payload.total ? '' : 'disabled'}>Successivi</button></div></section>`;
  }

  /** Render the saved-run catalog without choosing model weights. */
  analyses(payload, runFilter) {
    const selected = payload.items.filter(row => `${row.title || ''} ${row.name} ${row.family} ${row.status}`.toLowerCase().includes(runFilter.toLowerCase()));
    const rows = selected.map(row => [
      `<b class="ws-path-text">${esc(row.title || row.name)}</b>${row.selected ? '<small>Selezionata per consultazione</small>' : ''}`,
      row.example ? 'Dati sintetici' : 'Modello finale',
      esc(analysisStatus[row.status] || row.status),
      `<button class="btn" data-run-open="${esc(row.id)}">Apri risultati</button>`,
    ]);
    return `<section class="card"><div class="section-head"><div><h2>Analisi già salvate</h2>
      <p>Metadati e risultati esistenti: la selezione non avvia elaborazioni.
        L’elenco è limitato a 200 run entro tre livelli della cartella risultati.</p></div>
      <button class="btn" id="workspace-refresh">Aggiorna elenco</button></div>
      <form id="workspace-run-search" class="ws-filters"><label>Cerca un’analisi
        <input name="q" value="${esc(runFilter)}" placeholder="Nome, data o stato della run"></label>
        <button class="btn" type="submit">Cerca</button></form>
      ${grid(['Analisi', 'Famiglia', 'Stato registrato', ''], rows)}
      <small>Lo stato è letto dal manifest: questa vista non riesegue la validazione scientifica
        o gli hash di tutti gli artefatti.</small></section>
      <section class="card" id="workspace-run-detail"><h2>Riepilogo dell’analisi</h2>
        <p>Scegli una run per vedere risultati, provenienza e modalità di consultazione.</p></section>`;
  }
}
