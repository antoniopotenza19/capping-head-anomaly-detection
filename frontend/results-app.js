// Entry point of the final-model frontend: loads styles, reads the URL hash and mounts the workspace.
import './results-mockup.css';
import './uiverse-interactions.css';
import './workspace.css';
import './workspace-execution.css';
import {pages, readState, stateUrl} from './results-state.js';
import {esc} from './results-charts.js';
import {WorkspaceView} from './workspace-view.js';

const app = document.querySelector('#app');
const workspace = new WorkspaceView();
const icons = {execution: 'graph', analyses: 'file-text', files: 'magnifying-glass', sources: 'gear'};
const subtitles = {
  execution: 'Autoencoder condiviso: verifica i dati e avvia l’inferenza su conferma',
  analyses: 'Consulta le analisi del modello finale e gli esempi sintetici',
  files: 'Cerca e controlla i file disponibili prima dell’analisi',
  sources: 'Configura letture, status, modello e destinazione dei risultati',
};
let state = readState(location.href);
const icon = (name, cls = '') => `<img class="icon ${cls}" src="/icons/${name}.svg" alt="" aria-hidden="true">`;

/** Render the four pages of the final-model workspace, without historical transports. */
async function render() {
  state = readState(location.href);
  if (state.redirected) history.replaceState(null, '', stateUrl(state));
  const navigation = Object.entries(pages).map(([view, title]) =>
    `<a href="#${view}"${state.view === view ? ' aria-current="page"' : ''}>${icon(icons[view])}<span>${esc(title)}</span></a>`).join('');
  app.innerHTML = `<aside class="sidebar"><a class="brand" href="#execution">${icon('waveform', 'brand-mark')}<span><b>Testine</b><small>Anomalie per testina</small></span></a>
    <button id="menu" class="btn mobile-menu" aria-expanded="false" aria-controls="navigation">Menu</button>
    <nav id="navigation" aria-label="Navigazione principale">${navigation}</nav>
    <div class="sidebar-foot"><span class="status-dot"></span> Gestione locale<small>Inferenza solo su conferma</small><p>Modello finale · Cartelle · Analisi</p></div></aside>
    <main id="main" class="page-${state.view}"><header class="page-head"><div><h1>${esc(pages[state.view])}</h1><p>${esc(subtitles[state.view])}</p></div>
      <span class="status"><span class="status-dot"></span><span>Modello finale<small>Solo operatore locale</small></span></span></header>
      <div id="content" aria-live="polite"></div></main>`;
  app.querySelector('#menu').addEventListener('click', event => {
    const open = event.currentTarget.getAttribute('aria-expanded') === 'true';
    event.currentTarget.setAttribute('aria-expanded', String(!open));
    app.querySelector('#navigation').classList.toggle('open', !open);
  });
  await workspace.render(state.view, app.querySelector('#content'));
}

document.querySelector('.skip')?.addEventListener('click', event => {
  event.preventDefault();
  const main = document.querySelector('#main');
  main.setAttribute('tabindex', '-1');
  main.focus();
});
window.addEventListener('popstate', render);
window.addEventListener('hashchange', render);
render();
