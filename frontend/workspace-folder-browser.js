// Folder picker limited to the allowed roots; it lists folders, never file contents.
import {esc} from './results-charts.js';
import {ViewSession} from './workspace-view-session.js';

/** Dialog that browses allowed roots and returns the chosen folder. */
export class WorkspaceFolderBrowser {
  /** Bind folder-picker state without reading sensor files. */
  constructor(repo, container, onSelect = null) {
    this.repo = repo;
    this.container = container;
    this.onSelect = onSelect;
    this.session = new ViewSession();
    this.version = this.session.begin(container);
    this.request = 0;
  }

  /** Invalidate pending listings and close the picker. */
  deactivate() {
    this.session.invalidate();
    this.container.querySelector('#workspace-browser')?.close();
  }

  /** Connect the folder dialog controls. */
  bind() {
    const root = this.container;
    root.querySelectorAll('[data-browse]').forEach(button => {
      button.addEventListener('click', () => this.open(button.dataset.browse));
    });
    root.querySelector('#ws-root').addEventListener('change', () => this.load(''));
    root.querySelector('#ws-up').addEventListener('click', () => this.load(this.folder.parent));
    root.querySelector('#ws-close').addEventListener('click', () => {
      ++this.request;
      root.querySelector('#workspace-browser').close();
    });
    root.querySelector('#workspace-browser').addEventListener('cancel', () => ++this.request);
    root.querySelector('#ws-choose').addEventListener('click', () => {
      const field = root.querySelector('#path-' + this.role);
      field.value = this.folder.path;
      field.dispatchEvent(new Event('input', {bubbles: true}));
      ++this.request;
      root.querySelector('#workspace-browser').close();
      this.onSelect?.(this.role, field.value);
    });
  }

  /** Open a picker for one configuration role. */
  open(role) {
    this.role = role;
    this.container.querySelector('#ws-browser-title').textContent = {
      raw: 'Scegli la cartella dei dati grezzi',
      results: 'Scegli la destinazione dei risultati',
    }[role] || 'Scegli una cartella';
    this.container.querySelector('#workspace-browser').showModal();
    return this.load('');
  }

  /** List permitted folders and ignore superseded responses. */
  async load(relative) {
    const request = ++this.request;
    const root = this.container;
    const active = () => this.session.active(this.version) && request === this.request;
    const rootId = root.querySelector('#ws-root input:checked')?.value;
    this.folder = null;
    root.querySelector('#ws-choose').disabled = true;
    root.querySelector('#ws-up').disabled = true;
    root.querySelector('#ws-browser-error').textContent = '';
    if (!rootId) {
      root.querySelector('#ws-browser-error').textContent = 'Nessuna cartella disponibile per questo profilo.';
      return;
    }
    try {
      const folder = await this.repo.request('/directories?' + new URLSearchParams({root_id: rootId, relative}));
      if (!active()) return;
      this.folder = folder;
      root.querySelector('#ws-browser-path').textContent = folder.path;
      root.querySelector('#ws-up').disabled = folder.parent === null;
      root.querySelector('#ws-choose').disabled = false;
      const list = root.querySelector('#ws-directories');
      list.innerHTML = folder.children.map(child =>
        `<button class="ws-directory" type="button" data-directory="${esc(child.relative)}">${esc(child.name)}</button>`
      ).join('') || '<p>Nessuna sottocartella visibile.</p>';
      if (folder.truncated) list.insertAdjacentHTML('beforeend', '<p>Prime 250 cartelle. Puoi anche inserire il percorso nel modulo.</p>');
      list.querySelectorAll('[data-directory]').forEach(button => {
        button.addEventListener('click', () => this.load(button.dataset.directory));
      });
    } catch (error) {
      if (active()) root.querySelector('#ws-browser-error').textContent = error.message;
    }
  }
}
