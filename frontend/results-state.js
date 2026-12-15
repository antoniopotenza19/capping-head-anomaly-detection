/** Routes of the final-model operator workspace. Retired or unknown links open execution. */
export const pages = {
  execution: 'Esecuzioni e modello',
  analyses: 'Analisi salvate',
  files: 'Nuovi file',
  sources: 'Cartelle',
};

/** Read the page from the URL hash; unknown pages fall back to execution. */
export function readState(href) {
  const url = new URL(href);
  const requested = url.hash.slice(1);
  const view = Object.hasOwn(pages, requested) ? requested : 'execution';
  return {view, redirected: requested !== view || Boolean(url.search)};
}

/** Build the hash URL of a page. */
export function stateUrl(state, patch = {}) {
  const requested = patch.view ?? state.view;
  return `/#${Object.hasOwn(pages, requested) ? requested : 'execution'}`;
}

/** Numeric plotting coordinates preserve the naive source clock, without timezone conversion. */
export function sourceTime(value) {
  if (typeof value === 'number') return value * 1000;
  if (!value || /[Zz]$|[+-]\d\d:\d\d$/.test(value)) return NaN;
  return Date.parse(value + 'Z');
}

/** Format plotting milliseconds as an ISO time without a timezone suffix. */
export function sourceIso(value) {
  return new Date(value).toISOString().replace(/\.000Z$/, '').replace(/Z$/, '');
}
