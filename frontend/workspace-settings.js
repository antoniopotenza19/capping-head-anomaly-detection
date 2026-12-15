// Settings panel: inference limits and the opt-in scope for new production data.
import {esc} from './results-charts.js';

const modelMachines = ['M0', 'M1', 'M2', 'M4', 'M5'];
const inferenceFields = [
  ['minimum_file_age_seconds', 'Attesa minima per file appena copiati (secondi)', 120, 86400],
  ['max_days_per_job', 'Giornate massime per analisi', 1, 365],
];

/** Date input from a YYYYMMDD value. */
function dateField(name, label, value) {
  const iso = value ? `${value.slice(0, 4)}-${value.slice(4, 6)}-${value.slice(6, 8)}` : '';
  return `<label>${label}<input type="date" name="${name}" value="${esc(iso)}"></label>`;
}

/** Bounded numeric inputs for one settings section. */
function numberFields(fields, section, settings) {
  return fields.map(([key, label, min, max, step = 1]) => `<label>${label}
    <input type="number" name="${section}_${key}" min="${min}" ${max ? `max="${max}"` : ''}
      step="${step}" value="${esc(settings[key] ?? '')}" required></label>`).join('');
}

/** Checkbox group to choose machines. */
function machines(name, legend, choices, selected) {
  return `<fieldset class="ws-machine-options"><legend>${legend}</legend><div>
    ${choices.map(machine => `<label><input type="checkbox" name="${name}" value="${machine}"
      ${selected?.includes(machine) ? 'checked' : ''}> Macchina ${machine.slice(1)}</label>`).join('')}
  </div></fieldset>`;
}

/** Display settings as bounded inputs and preserve the frozen model identity. */
export function configurationPanel(config) {
  const {inference = {}, production = {}} = config.pipeline || {};
  return `<h2>Configurazione centrale</h2>
    <dl class="ws-model-facts"><dt>Profilo</dt><dd>${esc(config.profile_name || 'Compensazione comune limitata')}</dd>
      <dt>Architettura</dt><dd>${esc(config.architecture_name || 'Autoencoder denso mascherato')}</dd>
      <dt>Soglia</dt><dd>Quantile 99% salvato per ciascuna macchina</dd></dl>
    <form id="pipeline-settings"><div class="ws-settings-columns">
      <fieldset class="ws-setting-group"><legend>Dati nuovi</legend>
        <label class="ws-check"><input type="checkbox" name="production_enabled" ${production.enabled ? 'checked' : ''}>
          Abilita l’analisi su nuovi dati di produzione</label>
        <div class="ws-config-grid">${dateField('production_start_day', 'Inizio periodo operativo', production.start_day)}
          ${dateField('production_end_day', 'Fine periodo operativo', production.end_day)}</div>
        ${machines('production_machines', 'Macchine abilitate', modelMachines, production.machines)}
        <label class="ws-check"><input type="checkbox" name="production_confirmed" ${production.confirmed_compatible ? 'checked' : ''}>
          Ho verificato che unità, configurazione delle testine e corrispondenza dei segnali siano compatibili con i riferimenti del modello.</label>
      </fieldset>
      <fieldset class="ws-setting-group"><legend>Limiti di elaborazione</legend>
        ${machines('inference_machines', 'Macchine da includere nelle analisi', modelMachines, inference.machines)}
        <div class="ws-config-grid">${numberFields(inferenceFields, 'inference', inference)}
          ${dateField('inference_through_day', 'Data limite aggiuntiva (facoltativa)', inference.through_day)}</div>
      </fieldset>
      </div>
      <div class="ws-actions"><button class="btn primary" type="submit">Salva configurazione</button>
        <p id="settings-message" class="ws-message" role="status"></p></div>
    </form>
    <details><summary>File della configurazione</summary><p class="ws-path-text">${esc(config.config_file)}</p></details>`;
}

/** Translate controls to an update that preserves comments and frozen settings. */
export function pipelineFromForm(pipeline, form) {
  const dateValue = name => String(form.get(name) || '').replaceAll('-', '');
  const numbers = (fields, section) => Object.fromEntries(fields.map(([key]) =>
    [key, Number(form.get(`${section}_${key}`))]));
  return {
    ...pipeline,
    inference: {
      ...pipeline?.inference, ...numbers(inferenceFields, 'inference'),
      machines: form.getAll('inference_machines'), through_day: dateValue('inference_through_day'),
    },
    production: {
      ...pipeline?.production,
      enabled: form.has('production_enabled'), confirmed_compatible: form.has('production_confirmed'),
      machines: form.getAll('production_machines'),
      start_day: dateValue('production_start_day'), end_day: dateValue('production_end_day'),
    },
  };
}
