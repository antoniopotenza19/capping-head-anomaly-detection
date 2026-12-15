// Main workspace controller: routes the four pages and binds their events.
import {esc} from './results-charts.js';
import {WorkspaceRepository} from './workspace-repository.js';
import {WorkspaceExecutionView} from './workspace-execution-view.js';
import {number, workspaceMessage} from './workspace-ui.js';
import {WorkspaceTemplates} from './workspace-templates.js';
import {WorkspaceFolderBrowser} from './workspace-folder-browser.js';
import {ViewSession} from './workspace-view-session.js';
import {bindSavedSeries} from './workspace-saved-series.js';

const note = '<p class="ws-guard">Nessun training, ricalibrazione o scoring. I dati e le analisi originali non vengono modificati.</p>';

/** Renders the active page and coordinates repository, session and sub-views. */
export class WorkspaceView {
  /** Collega servizi, sessione asincrona e filtri senza caricare dati. */
  constructor({repo = new WorkspaceRepository()} = {}) {
    this.repo = repo;
    this.execution = new WorkspaceExecutionView(repo);
    this.session = new ViewSession();
    this.templates = new WorkspaceTemplates();
    this.filters = {q: '', change: '', kind: '', machine: '', offset: 0};
    this.runFilter = '';
    this.detailRequest = 0;
  }

  /** Load the selected management page without invoking model calculations. */
  async render(view, container) {
    const version = this.session.begin(container);
    this.execution.deactivate();
    this.folderBrowser?.deactivate();
    if (view === 'execution') return this.execution.render(container);
    this.container = container;
    this.view = view;
    container.innerHTML = '<section class="card loading" role="status">Caricamento della gestione locale…</section>';
    try {
      const config = await this.repo.request('/sources');
      const payload = await this.pageData(view);
      if (!this.session.active(version)) return;
      this.config = config;
      this.filePayload = view === 'files' ? payload : null;
      container.innerHTML = `<div class="workspace">${note}<p id="workspace-message" class="ws-message" role="status"></p>${this.pageMarkup(view, payload)}</div>`;
      this.bind(version);
      if (view === 'analyses' && !this.runFilter) {
        const selected = payload.items.find(run => run.selected);
        if (selected) await this.openRun(selected.id);
      }
      return version;
    } catch (error) {
      if (!this.session.active(version)) return;
      container.innerHTML = `<section class="card empty" role="alert"><h2>Gestione locale non disponibile</h2><p>${esc(error.message)}</p><small>Avvia il progetto con npm start e verifica che il backend sia disponibile.</small></section>`;
    }
  }

  /** Retrieve only the resource required by the chosen page. */
  pageData(view) {
    if (view === 'files') return this.repo.request('/files?' + new URLSearchParams(this.filters));
    if (view === 'analyses') {
      return this.repo.request('/runs').then(payload => ({
        ...payload, items: payload.items.filter(run => run.family === 'model_inference'),
      }));
    }
    return null;
  }

  /** Delegate HTML generation to transport-independent templates. */
  pageMarkup(view, payload) {
    if (view === 'sources') return this.templates.sources(this.config);
    if (view === 'files') return this.templates.files(payload, this.filters);
    return this.templates.analyses(payload, this.runFilter);
  }

  /** Write a plain-text notice in the management page. */
  message(text, error = false) {
    workspaceMessage(this.container, '#workspace-message', text, error);
  }

  /** Reuse button/error handling without allowing stale requests to repaint a page. */
  action(version, button, operation) {
    return this.session.run(version, button, operation, error => this.message(error.message, true));
  }

  /** Reload after a completed mutation only while its original page is current. */
  async refreshWithMessage(view, version, text) {
    if (!this.session.active(version)) return;
    const rendered = await this.render(view, this.container);
    if (this.session.active(rendered)) this.message(text);
  }

  /** Display an existing run summary; never replace a newer detail request. */
  async openRun(id) {
    const version = this.session.version;
    const request = ++this.detailRequest;
    const target = this.container.querySelector('#workspace-run-detail');
    const current = () => this.session.active(version) && request === this.detailRequest && target.isConnected;
    target.innerHTML = '<p role="status">Apertura dei risultati salvati…</p>';
    try {
      const detail = await this.repo.request('/runs/' + encodeURIComponent(id));
      if (!current()) return;
      this.selected = detail;
      target.innerHTML = this.templates.runDetail(detail);
      target.querySelector('#workspace-select-run')?.addEventListener('click', () => this.selectRun(detail));
      bindSavedSeries(this.repo, target, detail, current);
    } catch (error) {
      if (current()) target.innerHTML = `<p role="alert">${esc(error.message)}</p>`;
    }
  }

  /** Persist a final-model consultation choice in the same workspace. */
  selectRun(detail) {
    const version = this.session.version;
    const button = this.container.querySelector('#workspace-select-run');
    return this.action(version, button, async () => {
      await this.repo.request(`/runs/${encodeURIComponent(detail.id)}/select`, {method: 'POST'});
      if (!this.session.active(version)) return;
      const rendered = await this.render('analyses', this.container);
      if (!this.session.active(rendered)) return;
      if (this.runFilter) await this.openRun(detail.id);
      if (this.session.active(rendered)) this.message('Analisi selezionata per consultazione. Nessun modello eseguito.');
    });
  }

  /** Save the four paths; no files are moved by this operation. */
  async saveSources(paths, version) {
    await this.repo.request('/sources', {method: 'PUT', body: {paths, revision: this.config.revision}});
    await this.refreshWithMessage('sources', version, 'Cartelle salvate. Nessun file spostato o modificato.');
  }

  /** Scan one metadata batch and show its resumable status. */
  async scan(version) {
    this.message('Scansione dei metadati in corso. Nessuna analisi del modello.');
    const scan = await this.repo.request('/scan', {method: 'POST'});
    const state = scan.complete ? 'completata' : scan.resumable ? 'da continuare' : 'parziale';
    await this.refreshWithMessage('files', version, `Scansione ${state}: ${number(scan.visited_files)} file visitati. Nessuna analisi avviata.`);
  }

  /** Bind only the controls belonging to the current management page. */
  bind(version) {
    if (this.view === 'sources') this.bindSources(version);
    if (this.view === 'files') this.bindFiles(version);
    if (this.view === 'analyses') this.bindAnalyses();
  }

  /** Connect source saving and the separate folder-picker controller. */
  bindSources(version) {
    const root = this.container;
    root.querySelector('#workspace-sources').addEventListener('submit', event => {
      event.preventDefault();
      const paths = Object.fromEntries(new FormData(event.target));
      this.action(version, event.target.querySelector('[type="submit"]'), () => this.saveSources(paths, version));
    });
    this.folderBrowser = new WorkspaceFolderBrowser(this.repo, root);
    this.folderBrowser.bind();
  }

  /** Connect scan, filters and pagination without mixing their operations. */
  bindFiles(version) {
    const root = this.container;
    this.showInventoryStatus();
    root.querySelector('#workspace-scan').addEventListener('click', event =>
      this.action(version, event.currentTarget, () => this.scan(version)));
    root.querySelector('#workspace-search').addEventListener('submit', event => {
      event.preventDefault();
      this.filters = {...Object.fromEntries(new FormData(event.target)), offset: 0};
      this.render('files', root);
    });
    root.querySelectorAll('[data-file-page]').forEach(button => button.addEventListener('click', () => {
      this.filters.offset = Number(button.dataset.filePage);
      this.render('files', root);
    }));
  }

  /** Explain empty and partial inventories using their persisted metadata. */
  showInventoryStatus() {
    const root = this.container;
    if (this.filePayload.total === 0) root.querySelector('.ws-actions>span').textContent = '0 risultati · 0–0';
    if (this.filePayload.last_scan?.resumable) {
      root.querySelector('#workspace-scan').textContent = 'Continua scansione';
      root.querySelector('.notice.nd').textContent = 'La scansione è suddivisa in blocchi e la posizione è salvata. Continua per raggiungere gli altri file: non si riparte da zero. Nessun file viene dichiarato mancante prima del completamento.';
    }
  }

  /** Connect saved-run search and detail opening, with no model selection. */
  bindAnalyses() {
    const root = this.container;
    root.querySelector('#workspace-refresh').addEventListener('click', () => this.render('analyses', root));
    root.querySelector('#workspace-run-search').addEventListener('submit', event => {
      event.preventDefault();
      this.runFilter = new FormData(event.target).get('q');
      this.render('analyses', root);
    });
    root.querySelectorAll('[data-run-open]').forEach(button =>
      button.addEventListener('click', () => this.openRun(button.dataset.runOpen)));
  }
}
