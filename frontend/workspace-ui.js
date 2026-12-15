// Shared formatting keeps the workspace views independent from their transport.
import {esc} from './results-charts.js';

/** Update either workspace status region without injecting HTML. */
export function workspaceMessage(container, selector, text, error = false) {
  const element = container?.querySelector(selector);
  if (!element) return;
  element.textContent = text;
  element.className = 'ws-message' + (error ? ' error' : '');
}

/** Formatta i conteggi con i separatori italiani. */
export const number = value=>new Intl.NumberFormat('it-IT').format(value || 0);
/** Mostra le dimensioni dei file in KB o MB. */
export const bytes = value=>value>1048576?`${(value/1048576).toFixed(1)} MB`:`${(value/1024).toFixed(1)} KB`;
/** Converte una data di archivio; conserva N/D quando manca. */
export const day = value=>value?`${value.slice(6,8)}/${value.slice(4,6)}/${value.slice(0,4)}`:'N/D';
/** Genera un'opzione selezionabile proteggendo valore e testo HTML. */
export const option = (value,title,selected)=>`<option value="${esc(value)}"${value===selected?' selected':''}>${esc(title)}</option>`;
/** Compone la tabella condivisa; le celle ricevono markup già preparato. */
export const grid = (headers,rows)=>`<div class="table-wrap" tabindex="0" role="region" aria-label="Risultati della ricerca"><table><thead><tr>${headers.map(h=>`<th>${esc(h)}</th>`).join('')}</tr></thead><tbody>${rows.length?rows.map(r=>`<tr>${r.map(c=>`<td>${c}</td>`).join('')}</tr>`).join(''):`<tr><td colspan="${headers.length}">Nessun elemento nella selezione.</td></tr>`}</tbody></table></div>`;
