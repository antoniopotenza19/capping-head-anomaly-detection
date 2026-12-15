// Controller of the "Esecuzioni e modello" page: preview, confirmation, start, stop and resume.
import {esc} from './results-charts.js';
import {executionPage, hasActiveJobs, jobTable, planPanel} from './workspace-execution-templates.js';
import {WorkspaceFolderBrowser} from './workspace-folder-browser.js';
import {pipelineFromForm} from './workspace-settings.js';
import {ViewSession} from './workspace-view-session.js';
import {workspaceMessage} from './workspace-ui.js';

/** Drives plan creation and inference jobs; nothing starts without confirmation. */
export class WorkspaceExecutionView {
  /** Bind the execution transport without starting a run. */
  constructor(repo) {
    this.repo = repo;
    this.session = new ViewSession();
    this.previewRequest = 0;
  }

  /** Invalidate requests and stop the polling timer. */
  deactivate() {
    this.session.invalidate();
    this.folderBrowser?.deactivate();
    clearTimeout(this.timer);
  }

  /** Load execution metadata and bind the current page. */
  async render(container) {
    this.deactivate();
    const version = this.session.begin(container);
    this.container = container;
    container.innerHTML = '<section class="card" role="status">Caricamento configurazione ed elaborazioni…</section>';
    try {
      const [config, jobs] = await Promise.all([
        this.repo.request('/sources'), this.repo.request('/inference/jobs'),
      ]);
      if (!this.session.active(version)) return;
      this.config = config;
      this.plan = null;
      container.innerHTML = executionPage(config, jobs.items);
      this.bind(version);
      if (hasActiveJobs(jobs.items)) this.poll(version);
      return version;
    } catch (error) {
      if (!this.session.active(version)) return;
      container.innerHTML = `<section class="card" role="alert"><h2>Elaborazioni non disponibili</h2><p>${esc(error.message)}</p></section>`;
    }
  }

  /** Display a plain-text execution status. */
  message(text, error = false) {
    workspaceMessage(this.container, '#execution-message', text, error);
  }

  // Every asynchronous action checks the page lifetime before touching the DOM.
  /** Delegate busy buttons and stale errors to the shared session. */
  async action(version, button, operation) {
    return this.session.run(version, button, operation, error => this.message(error.message, true));
  }

  /** Refresh persisted jobs only while the page is current. */
  async refresh(version) {
    const jobs = await this.repo.request('/inference/jobs');
    if (!this.session.active(version)) return false;
    this.container.querySelector('#inference-jobs').innerHTML = jobTable(jobs.items);
    this.bindJobs(version);
    return hasActiveJobs(jobs.items);
  }

  /** Schedule one bounded status refresh. */
  poll(version) {
    clearTimeout(this.timer);
    this.timer = setTimeout(() => this.action(version, null, async () => {
      if (await this.refresh(version)) this.poll(version);
    }), 3000);
  }

  /** Connect cooperative stop and resume controls. */
  bindJobs(version) {
    for (const action of ['stop', 'resume']) {
      this.container.querySelectorAll(`[data-job-${action}]`).forEach(button => {
        button.addEventListener('click', () => this.action(version, button, async () => {
          const id = button.dataset[action === 'stop' ? 'jobStop' : 'jobResume'];
          await this.repo.request(`/inference/jobs/${id}/${action}`, {method: 'POST'});
          if (!this.session.active(version)) return;
          await this.refresh(version);
          if (!this.session.active(version)) return;
          this.poll(version);
          this.message(action === 'stop'
            ? 'Arresto richiesto: la data in corso viene completata prima di fermarsi.'
            : 'Ripresa richiesta: le date già confermate non vengono ricalcolate.');
        }));
      });
    }
  }

  /** Connect preview, refresh and settings forms. */
  bind(version) {
    const root = this.container;
    this.folderBrowser = new WorkspaceFolderBrowser(this.repo, root, (role, folder) => {
      if (role === 'raw' || role === 'results') {
        this.action(version, root.querySelector(`[data-browse="${role}"]`), async () => {
          const request = ++this.previewRequest;
          const saved = role === 'raw'
            ? await this.saveRawFolder(version, folder, request)
            : await this.saveResultsFolder(version, folder, request);
          if (saved) this.message(role === 'raw' ? 'Sorgente aggiornata.' : 'Destinazione aggiornata.');
        });
      }
    });
    this.folderBrowser.bind();
    const rawForm = root.querySelector('#workspace-raw-source');
    rawForm.addEventListener('input', () => {
      ++this.previewRequest;
      this.plan = null;
      root.querySelector('#inference-plan').innerHTML = '';
      this.message('');
    });
    rawForm.addEventListener('submit', event => {
      event.preventDefault();
      const form = event.currentTarget;
      const button = event.submitter;
      this.action(version, button, () => this.prepareArchive(version, new FormData(form)));
    });
    root.querySelector('#production-settings').addEventListener('click', () => {
      root.querySelector('input[name="production_enabled"]').focus();
    });
    root.querySelector('#inference-refresh').addEventListener('click', event =>
      this.action(version, event.currentTarget, () => this.refresh(version)));
    root.querySelector('#pipeline-settings').addEventListener('submit', event => {
      event.preventDefault();
      const form = new FormData(event.currentTarget);
      this.session.run(version, event.submitter, () => this.saveSettings(version, form), error =>
        workspaceMessage(root, '#settings-message', error.message, true));
    });
    this.bindJobs(version);
  }

  /** Register data/status together and request the selected dry run. */
  async prepareArchive(version, form) {
    const selection = {
      machine: form.get('machine') || null, start: form.get('start') || null,
      end: form.get('end') || null,
    };
    const mode = form.get('mode') || 'archive';
    const folder = form.get('folder');
    if (!folder && !this.config.paths.data) throw new Error('Scegli la cartella dei dati grezzi.');
    if (!folder) return this.preview(version, selection, undefined, mode);
    const request = ++this.previewRequest;
    this.plan = null;
    this.container.querySelector('#inference-plan').innerHTML = '';
    this.message('Controllo la cartella dei dati grezzi…');
    const activeFolder = this.config.paths.data === folder && this.config.paths.status === folder
      && this.config.availability.results === 'available';
    if (!activeFolder && !await this.saveRawFolder(version, folder, request)) return;
    await this.preview(version, selection, request, mode);
  }

  /** Persist a single selected folder and update the visible active source. */
  async saveRawFolder(version, folder, request) {
    const config = await this.repo.request('/raw-folder', {
      method: 'PUT', body: {folder, revision: this.config.revision},
    });
    return this.updateFolders(version, request, config);
  }

  /** Save the destination in the same backend registry used by run plans. */
  async saveResultsFolder(version, folder, request) {
    const config = await this.repo.request('/sources', {
      method: 'PUT', body: {paths: {...this.config.paths, results: folder}, revision: this.config.revision},
    });
    return this.updateFolders(version, request, config);
  }

  /** Reflect saved paths while leaving a newer picker selection intact. */
  updateFolders(version, request, config) {
    if (!this.session.active(version)) return false;
    this.config = config;
    const root = this.container;
    const {data, status, results} = config.paths;
    const shared = data && data === status;
    root.querySelector('#active-raw-path').textContent = data || 'Cartella da scegliere';
    root.querySelector('#active-status-folder').hidden = shared || !status;
    root.querySelector('#active-status-path').textContent = status;
    root.querySelector('#active-results-path').textContent = results || 'Cartella da scegliere';
    if (request !== this.previewRequest) return false;
    root.querySelector('#path-raw').value = shared ? data : '';
    root.querySelector('#path-results').value = results;
    return true;
  }

  /** Request a metadata-only plan and expose its confirmation control. */
  async preview(version, selection = null, request = ++this.previewRequest, mode = 'archive') {
    this.plan = null;
    const target = this.container.querySelector('#inference-plan');
    if (target) target.innerHTML = '';
    this.message('Verifica di modello, riferimenti, cartelle e date. Nessuna inferenza.');
    const plan = selection
      ? await this.repo.request(mode === 'production' ? '/inference/production-plan' : '/inference/replay-plan',
        {method: 'POST', body: selection})
      : await this.repo.request('/inference/plan', {method: 'POST'});
    if (!this.session.active(version) || request !== this.previewRequest) return;
    this.plan = plan;
    const root = this.container;
    root.querySelector('#inference-plan').innerHTML = planPanel(plan);
    root.querySelector('#inference-ack').addEventListener('change', event => {
      root.querySelector('#inference-start').disabled = !event.target.checked || !plan.ready_days;
    });
    root.querySelector('#inference-start').addEventListener('click', event =>
      this.action(version, event.currentTarget, () => this.start(version)));
    this.message('Anteprima pronta. Nessun dato elaborato dal modello.');
  }

  /** Save pipeline options, then invalidate the old preview. */
  async saveSettings(version, form) {
    const root = this.container;
    const pipeline = pipelineFromForm(this.config.pipeline, form);
    await this.repo.request('/configuration', {
      method: 'PUT', body: {pipeline, revision: this.config.revision},
    });
    if (!this.session.active(version)) return;
    const rendered = await this.render(root);
    if (this.session.active(rendered)) {
      workspaceMessage(root, '#settings-message', 'Configurazione salvata.');
    }
  }

  /** Start only the acknowledged prepared plan. */
  async start(version) {
    await this.repo.request('/inference/jobs', {
      method: 'POST', body: {plan_id: this.plan.id, acknowledge_diagnostic: true},
    });
    if (!this.session.active(version)) return;
    this.message('Analisi avviata. Segui l’avanzamento in Elaborazioni locali.');
    await this.refresh(version);
    if (this.session.active(version)) this.poll(version);
  }
}
