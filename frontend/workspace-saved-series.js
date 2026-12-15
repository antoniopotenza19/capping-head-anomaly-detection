// Charts of a saved analysis: score against threshold and the four signals per window.
import {renderTechnicianChart} from './evidence-chart.js';
import {attachCharts, esc} from './results-charts.js';
import {day, number} from './workspace-ui.js';

const metrics = {
  score: 'Score e soglia',
  Signal1: 'Segnale 1',
  Signal2: 'Segnale 2',
  Signal3: 'Segnale 3',
  Signal4: 'Segnale 4',
};

/** Share of flagged windows among scoreable ones, or N/D when none can be scored. */
const percentage = (alerts, scoreable) => scoreable
  ? new Intl.NumberFormat('it-IT', {style: 'percent', maximumFractionDigits: 1}).format(alerts / scoreable)
  : 'N/D';

/** Show the per-head coverage on the selected machine and date. */
export function seriesPanel(machine, date, data) {
  return `<div class="ws-series">
      <h3 tabindex="-1">Grafici della run · ${esc(machine)} · ${esc(day(date))}</h3>
      <p>Seleziona una testina. Le percentuali usano le sole finestre valutabili.</p>
      <div class="ws-series-heads" role="group" aria-label="Testine per numero di segnalazioni">
        ${data.heads.map(row => `<button type="button" class="btn" data-testina="${esc(row.head)}"
          aria-pressed="${row.head === data.head}"><b>${esc(row.head)}</b>
          <span>${row.scoreable ? `${number(row.alerts)} / ${number(row.scoreable)} · ${percentage(row.alerts, row.scoreable)}` : 'N/D'}</span></button>`).join('')}
      </div>
      <div id="ws-series-chart"></div>
    </div>`;
}

/** Reuse the historical chart renderer with local output values and window flags. */
export function seriesChart(data, metric) {
  const row = data.heads.find(head => head.head === data.head);
  if (!row) return '<p>Nessuna finestra salvata per questa giornata.</p>';
  const counts = `<p><b>${esc(row.head)}</b> · ${number(row.scoreable)} valutabili ·
    ${number(row.unscoreable)} senza score · ${number(row.alerts)} sopra soglia</p>`;
  if (!data.points.length) return counts + '<p>Grafico non disponibile per questa testina.</p>';
  const chart = renderTechnicianChart(data.points, {
    headId: data.head, field: metric, title: metrics[metric],
    subtitle: metric === 'score' ? 'Valori salvati a fine finestra' : 'Valore della finestra usato dal modello',
    referenceField: metric === 'score' ? 'threshold' : null,
    referenceLabel: 'Soglia salvata', candidates: data.points.filter(point => point.alert),
    timeField: 'window_end', plain: true, width: 900, height: 260,
  });
  const start = data.offset + 1;
  const end = data.offset + data.points.length;
  return `${counts}<div class="ws-series-metrics" role="group" aria-label="Grafico da visualizzare">
    ${Object.entries(metrics).map(([key, name]) => `<button type="button" class="btn"
      data-metric="${key}" aria-pressed="${key === metric}">${name}</button>`).join('')}
    </div>
    <p><span class="ws-series-dot" aria-hidden="true"></span> Rosa · finestra sopra soglia</p>
    ${chart}
    <div class="ws-actions ws-series-pages">
      <button type="button" class="btn" data-offset="${Math.max(0, data.offset - data.page_size)}" ${data.offset === 0 ? 'disabled' : ''}>Finestre precedenti</button>
      <span>${number(start)}–${number(end)} di ${number(data.total)}</span>
      <button type="button" class="btn" data-offset="${end}" ${end >= data.total ? 'disabled' : ''}>Finestre successive</button>
    </div>`;
}

/** Read one page at a time and ignore responses from an analysis already closed. */
export function bindSavedSeries(repo, target, detail, isCurrent) {
  if (detail.family !== 'model_inference') return;
  const section = target.querySelector('#ws-series');
  if (!section) return;
  const days = target.querySelectorAll('[data-series-machine]');
  let request = 0;
  let metric = 'score';
  async function load(machine, date, head, offset, focus) {
    const latest = ++request;
    const current = () => isCurrent() && request === latest;
    const query = new URLSearchParams({machine, day: date});
    if (head) query.set('head', head);
    if (offset != null) query.set('offset', offset);
    section.setAttribute('aria-busy', 'true');
    if (!section.hasChildNodes()) section.innerHTML = '<p role="status">Caricamento dei grafici salvati…</p>';
    try {
      const data = await repo.request(`/runs/${encodeURIComponent(detail.id)}/windows?${query}`);
      if (!current()) return;
      section.innerHTML = seriesPanel(machine, date, data);
      days.forEach(button => button.setAttribute('aria-pressed',
        String(button.dataset.seriesMachine === machine && button.dataset.seriesDay === date)));
      const graph = section.querySelector('#ws-series-chart');
      function draw() {
        graph.innerHTML = seriesChart(data, metric);
        attachCharts(graph, () => {});
        graph.querySelectorAll('[data-metric]').forEach(button => button.addEventListener('click', () => {
          metric = button.dataset.metric;
          draw();
          graph.querySelector(`[data-metric="${metric}"]`)?.focus();
        }));
        graph.querySelectorAll('[data-offset]').forEach(button => button.addEventListener('click', () =>
          load(machine, date, data.head, Number(button.dataset.offset), true)));
      }
      draw();
      section.querySelectorAll('[data-testina]').forEach(button => button.addEventListener('click', () =>
        load(machine, date, button.dataset.testina, null, true)));
      if (focus) section.querySelector('h3').focus();
    } catch (error) {
      if (current()) section.innerHTML = `<p role="alert">${esc(error.message)}</p>`;
    } finally {
      if (current()) section.removeAttribute('aria-busy');
    }
  }
  days.forEach(button => button.addEventListener('click', () =>
    load(button.dataset.seriesMachine, button.dataset.seriesDay, null, null, true)));
  if (days.length === 1) load(days[0].dataset.seriesMachine, days[0].dataset.seriesDay);
}
