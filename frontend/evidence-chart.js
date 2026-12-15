/* Persisted evidence only: geometry and formatting, never detector calculations. */
const escape = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;",
}[character]));
// Small value guards and formatters shared by the chart and its data table.
const numeric = (value) => typeof value === "number" && Number.isFinite(value);
const present = (value) => value !== null && value !== undefined && value !== "";
const exact = (value) => numeric(value) ? String(value) : "non disponibile";
const phaseLabel = (value) => ({ before: "Prima", during: "Durante", after: "Dopo" }[value] || value || "non disponibile");
const coordinate = (value) => Number(value.toFixed(2));

// Time-only labels are not dates. Naive times keep source clock coordinates;
// using Z for geometry must not certify UTC when the source timezone is unknown.
function timestamp(value) {
  if (typeof value !== "string" || !/^\d{4}-\d{2}-\d{2}(?:T|$)/.test(value)) return null;
  const qualified = /(?:Z|[+-]\d{2}:?\d{2})$/i.test(value) || value.length === 10 ? value : `${value}Z`;
  const milliseconds = Date.parse(qualified);
  return Number.isFinite(milliseconds) ? milliseconds : null;
}

/** Format a timestamp for labels, compact (dd/mm hh:mm) or full, marking the source clock. */
function displayTimestamp(milliseconds, compact = false, sourceClock = false) {
  if (milliseconds === null) return "non disponibile";
  const iso = new Date(milliseconds).toISOString();
  return compact ? `${iso.slice(8, 10)}/${iso.slice(5, 7)} ${iso.slice(11, 16)}` : `${iso.slice(0, 10)} ${iso.slice(11, 23)} ${sourceClock ? '(orario sorgente)' : 'UTC'}`;
}

/** Normalise a saved series (points or parallel arrays) into one row per window. */
function rowsFrom(series) {
  const points = Array.isArray(series.points) ? series.points : [];
  const values = Array.isArray(series.values) ? series.values : [];
  const count = points.length || values.length;
  return Array.from({ length: count }, (_, index) => {
    const point = points[index] || {};
    const suppliedValue = Object.hasOwn(point, "value") ? point.value : values[index];
    const suppliedBaseline = Object.hasOwn(point, "baseline") ? point.baseline
      : Array.isArray(series.baselineValues) ? series.baselineValues[index] : series.baseline;
    const start = point.window_start ?? point.timestamp ?? series.timestamps?.[index];
    return {
      index,
      value: numeric(suppliedValue) && point.missing !== true ? suppliedValue : null,
      baseline: numeric(suppliedBaseline) ? suppliedBaseline : null,
      start, end: point.window_end,
      time: timestamp(start), endTime: timestamp(point.window_end),
      label: series.xLabels?.[index],
      phase: point.event_phase, observations: point.observation_count,
      segment: point.segment_id, gapBefore: point.gap_before === true,
    };
  });
}

/** True when two consecutive rows must not be joined: gap, new segment or time jump. */
function separates(previous, current) {
  if (!previous || current.gapBefore) return true;
  if (present(previous.segment) && present(current.segment) && previous.segment !== current.segment) return true;
  if (previous.time !== null && current.time !== null) {
    if (current.time <= previous.time) return true;
    if (previous.endTime !== null && current.time > previous.endTime) return true;
  }
  return false;
}

/** Build one SVG polyline per continuous run of numeric values. */
function paths(rows, field, x, y) {
  const groups = [];
  let active = null;
  let previous = null;
  for (const row of rows) {
    if (!numeric(row[field])) { active = null; previous = row; continue; }
    if (!active || separates(previous, row)) { active = []; groups.push(active); }
    active.push(`${coordinate(x(row))},${coordinate(y(row[field]))}`);
    previous = row;
  }
  return groups.filter((group) => group.length > 1).map((group) => group.join(" "));
}

/** Accessible table with the same values shown in the chart. */
function tableMarkup(rows, series) {
  const title = series.metric || "Serie fornita";
  return `<details class="evidence-chart__details"><summary>Dati del grafico (${rows.length} finestre)</summary>
    <div class="evidence-chart__table-wrap" role="region" aria-label="Dati del grafico scorrevoli" tabindex="0">
    <table class="evidence-chart__table"><caption>${escape(title)}: valori esatti restituiti dall’API. Nessuna sostituzione dei mancanti.</caption>
    <thead><tr><th scope="col">Punto</th><th scope="col">Inizio finestra</th><th scope="col">Fine finestra</th><th scope="col">Valore</th><th scope="col">Riferimento</th><th scope="col">Fase evento</th><th scope="col">Osservazioni</th><th scope="col">Segmento</th><th scope="col">Misura assente</th></tr></thead>
    <tbody>${rows.map((row) => `<tr><th scope="row">${row.index + 1}</th><td>${escape(row.start ?? row.label ?? "non disponibile")}</td><td>${escape(row.end ?? "non disponibile")}</td><td>${escape(exact(row.value))}</td><td>${escape(exact(row.baseline))}</td><td>${escape(phaseLabel(row.phase))}</td><td>${escape(numeric(row.observations) ? row.observations : "non disponibile")}</td><td>${escape(row.segment ?? "non disponibile")}</td><td>${row.value === null ? "Sì" : "No"}</td></tr>`).join("")}</tbody>
    </table></div></details>`;
}

/** Return an accessible review chart; every visible measurement comes from the API. */
export function evidenceChart(series, height = 250) {
  const s = series && typeof series === "object" ? series : {};
  const sourceClock = s.timestampSemantics === "source_machine_clock_timezone_unverified";
  const clockName = sourceClock ? "orario sorgente, fuso non verificato" : "UTC";
  const utcLabel = (milliseconds, compact = false) => displayTimestamp(milliseconds, compact, sourceClock);
  const rows = rowsFrom(s);
  const measured = rows.filter((row) => row.value !== null);
  const warnings = Array.isArray(s.warnings) ? s.warnings.filter((warning) => typeof warning === "string") : [];
  const uncertainUnit = s.unitStatus === "to_verify" || s.unitStatus === "ambiguous";
  const unitLabel = uncertainUnit ? `Unità da verificare${s.unit ? ` (${s.unit})` : ""}` : s.unit ? `Unità: ${s.unit}` : "Unità non disponibile";
  const suffix = s.unit ? ` ${s.unit}${uncertainUnit ? " (unità da verificare)" : ""}` : "";
  const heading = `<figcaption class="evidence-chart__heading"><strong>${escape(s.metric || "Valori per finestra")}</strong><span>${escape(unitLabel)} · ${measured.length}/${rows.length} misure disponibili</span></figcaption>`;
  const table = rows.length ? tableMarkup(rows, s) : "";
  const scope = s.contextScope && typeof s.contextScope === "object" ? [["Testina", s.contextScope.head_id], ["Segmento", s.contextScope.segment_id], ["Variante", s.contextScope.variant_id], ["Fase", s.contextScope.evaluation_phase]].filter(([, value]) => present(value)).map(([label, value]) => `${label}: ${value}`).join(" · ") : "";
  const eventStart = timestamp(s.eventInterval?.start), eventEnd = timestamp(s.eventInterval?.end);
  if (!measured.length) {
    const knownTimes = rows.flatMap((row) => [row.time, row.endTime]).filter(numeric);
    const timeCaption = knownTimes.length
      ? `Timestamp disponibili nelle finestre: ${utcLabel(Math.min(...knownTimes))} – ${utcLabel(Math.max(...knownTimes))}.`
      : "Timestamp delle finestre non disponibili.";
    const eventCaption = s.eventInterval
      ? eventStart !== null && eventEnd !== null && eventEnd > eventStart
        ? `Intervallo evento fornito: ${utcLabel(eventStart)} – ${utcLabel(eventEnd)} (estremo finale escluso). Nessuna fascia disegnata in assenza di misure.`
        : "Intervallo evento privo di estremi temporali validi; nessuna fascia disegnata."
      : "";
    const notes = [...warnings];
    if (uncertainUnit) notes.push(`${unitLabel}. Non interpretare la scala come unità fisica confermata.`);
    const supporting = `<p class="evidence-chart__caption">Fonte: serie persistita restituita dall’API. Ogni riga rappresenta una finestra, non una misura del singolo ciclo. ${escape(timeCaption)} ${escape(eventCaption)}${scope ? `<br>${escape(scope)}` : ""}</p>
      ${[...new Set(notes)].map((note) => `<p class="evidence-chart__warning">${escape(note)}</p>`).join("")}${table}`;
    return `<figure class="evidence-chart evidence-chart--empty">${heading}<p class="empty-evidence">Serie non disponibile per questa selezione. I dati assenti non sono valori a zero.</p>
      ${s.compact ? `<details class="evidence-chart__meta"><summary>Dettagli e qualità del grafico</summary>${supporting}</details>` : supporting}</figure>`;
  }

  const W = 900, H = numeric(height) ? Math.max(220, Math.min(600, height)) : 250;
  const left = 88, right = W - 26, top = 34, bottom = H - 57;
  const timeAxis = rows.every((row) => row.time !== null);
  const times = timeAxis ? rows.flatMap((row) => row.endTime !== null && row.endTime >= row.time ? [row.time, row.endTime] : [row.time]) : [];
  const firstTime = timeAxis ? Math.min(...times) : null;
  const lastTime = timeAxis ? Math.max(...times) : null;
  const xTime = (time) => lastTime > firstTime ? left + (time - firstTime) / (lastTime - firstTime) * (right - left) : (left + right) / 2;
  const x = (row) => timeAxis ? xTime(row.time) : rows.length === 1 ? (left + right) / 2 : left + row.index / (rows.length - 1) * (right - left);

  // Bounds may provide display padding, but may never hide supplied evidence.
  const bounds = rows.flatMap((row) => [row.value, row.baseline]).filter(numeric);
  if (numeric(s.min)) bounds.push(s.min);
  if (numeric(s.max)) bounds.push(s.max);
  const scale = Math.max(...bounds.map(Math.abs)) || 1;
  let lower = Math.min(...bounds) / scale;
  let upper = Math.max(...bounds) / scale;
  if (lower === upper) {
    const padding = Math.max(Math.abs(lower) * 0.05, 0.05);
    lower -= padding;
    upper += padding;
  } else if (!numeric(s.min) && !numeric(s.max)) {
    const padding = (upper - lower) * 0.08;
    lower -= padding;
    upper += padding;
  }
  lower = Math.max(lower, -Number.MAX_VALUE / scale);
  upper = Math.min(upper, Number.MAX_VALUE / scale);
  const y = (value) => bottom - (value / scale - lower) / (upper - lower) * (bottom - top);
  const tickLabel = (scaledValue) => {
    const value = scaledValue * scale;
    const step = (upper - lower) / 4 * scale;
    if (value !== 0 && (Math.abs(value) < 1e-6 || Math.abs(value) >= 1e9)) {
      const precision = Math.max(2, Math.min(15, Math.ceil(Math.log10(Math.abs(value / step))) + 2));
      return value.toExponential(precision);
    }
    return new Intl.NumberFormat("it-IT", { maximumFractionDigits: Math.max(0, Math.min(12, Math.ceil(-Math.log10(step)) + 1)), useGrouping: false }).format(value);
  };
  const yAxis = Array.from({ length: 5 }, (_, index) => {
    const value = lower + (upper - lower) * index / 4;
    const position = coordinate(bottom - index / 4 * (bottom - top));
    return `<line class="evidence-chart__grid" x1="${left}" y1="${position}" x2="${right}" y2="${position}" stroke="#e2e8f0"/><text class="evidence-chart__tick" x="${left - 12}" y="${position + 4}" text-anchor="end" fill="#475569" font-size="12">${escape(tickLabel(value))}</text>`;
  }).join("");
  const tickCount = lastTime > firstTime ? 4 : 1;
  const xAxis = timeAxis ? Array.from({ length: tickCount }, (_, index) => {
    const value = firstTime + (lastTime - firstTime) * index / Math.max(1, tickCount - 1);
    const position = coordinate(xTime(value));
    const label = lastTime - firstTime < 300000
      ? `${utcLabel(value, true)}:${new Date(value).toISOString().slice(17, lastTime - firstTime < 5000 ? 23 : 19)}`
      : utcLabel(value, true);
    return `<text class="evidence-chart__tick" x="${position}" y="${bottom + 24}" text-anchor="${index === 0 && tickCount > 1 ? "start" : index === tickCount - 1 && tickCount > 1 ? "end" : "middle"}" fill="#475569" font-size="12">${escape(label)}</text>`;
  }).join("") : [...new Set([0, Math.floor((rows.length - 1) / 2), rows.length - 1])].map((index) => `<text class="evidence-chart__tick" x="${coordinate(x(rows[index]))}" y="${bottom + 24}" text-anchor="${index === 0 && rows.length > 1 ? "start" : index === rows.length - 1 && rows.length > 1 ? "end" : "middle"}" fill="#475569" font-size="12">Punto ${index + 1}</text>`).join("");

  const eventVisible = timeAxis && eventStart !== null && eventEnd !== null && eventEnd > eventStart && eventEnd > firstTime && eventStart <= lastTime;
  const bandStart = eventVisible ? Math.max(left, Math.min(right, xTime(eventStart))) : null;
  const bandEnd = eventVisible ? Math.max(left, Math.min(right, xTime(eventEnd))) : null;
  const band = eventVisible ? `<rect class="evidence-chart__event-band" x="${coordinate(bandStart)}" y="${top}" width="${coordinate(Math.max(1, bandEnd - bandStart))}" height="${bottom - top}" fill="#f59e0b" fill-opacity="0.15"/><line x1="${coordinate(bandStart)}" y1="${top}" x2="${coordinate(bandStart)}" y2="${bottom}" stroke="#a16207" stroke-dasharray="3 4"/><line x1="${coordinate(bandEnd)}" y1="${top}" x2="${coordinate(bandEnd)}" y2="${bottom}" stroke="#a16207" stroke-dasharray="3 4"/>` : "";
  const phases = eventVisible ? [[left, bandStart, "Prima"], [bandStart, bandEnd, "Durante"], [bandEnd, right, "Dopo"]].filter(([start, end]) => end - start >= 65).map(([start, end, label]) => `<text class="evidence-chart__phase-label" x="${coordinate((start + end) / 2)}" y="20" text-anchor="middle" fill="#785213" font-size="12">${label}</text>`).join("") : "";
  const baselinePresent = rows.some((row) => row.baseline !== null);
  const referenceLines = paths(rows, "baseline", x, y).map((points) => `<polyline class="evidence-chart__reference" points="${points}" fill="none" stroke="#64748b" stroke-width="1.7" stroke-dasharray="6 5" vector-effect="non-scaling-stroke"/>`).join("");
  const referencePoints = rows.filter((row) => row.baseline !== null).map((row) => `<circle class="evidence-chart__reference-point" cx="${coordinate(x(row))}" cy="${coordinate(y(row.baseline))}" r="2.5" fill="#fff" stroke="#64748b" stroke-width="1.4"><title>${escape(`Riferimento: ${exact(row.baseline)}${suffix}`)}</title></circle>`).join("");
  const valueLines = paths(rows, "value", x, y).map((points) => `<polyline class="evidence-chart__trace" points="${points}" fill="none" stroke="#2563eb" stroke-width="2.2" stroke-linejoin="round" vector-effect="non-scaling-stroke"/>`).join("");
  const marks = measured.map((row) => {
    const when = row.time === null ? row.label || `Punto ${row.index + 1}` : utcLabel(row.time);
    const description = `${when}: valore ${exact(row.value)}${suffix}; baseline ${exact(row.baseline)}${row.baseline !== null ? suffix : ""}${row.phase ? `; ${phaseLabel(row.phase)}` : ""}${numeric(row.observations) ? `; ${row.observations} osservazioni` : ""}`;
    return `<circle class="evidence-chart__point" tabindex="0" role="img" aria-label="${escape(description)}" data-evidence-readout="${escape(description)}" data-point-index="${row.index}" cx="${coordinate(x(row))}" cy="${coordinate(y(row.value))}" r="4" fill="#2563eb" stroke="#fff" stroke-width="1.3"><title>${escape(description)}</title></circle>`;
  }).join("");
  const missing = rows.length - measured.length;
  const notes = [...warnings];
  if (!timeAxis) notes.push("Timestamp completi non disponibili: asse per ordine dei punti, non durata temporale.");
  if (measured.length === 1) notes.push("Una sola misura disponibile: il punto non dimostra un andamento.");
  if (missing) notes.push(`${missing} misure assenti: nessuna interpolazione e nessuna sostituzione con zero.`);
  if (uncertainUnit) notes.push(`${unitLabel}. Non interpretare la scala come unità fisica confermata.`);
  if (s.eventInterval && !eventVisible) notes.push("Intervallo evento non rappresentabile su questa serie; nessuna fascia temporale inventata.");
  const eventCaption = eventVisible ? `Intervallo evento registrato: ${utcLabel(eventStart)} – ${utcLabel(eventEnd)}.` : "";
  const supporting = `<p class="evidence-chart__readout" data-evidence-readout-target aria-live="polite">Passa su un punto o raggiungilo con Tab per leggere il valore esatto.</p>
    <p class="evidence-chart__caption">Fonte: serie persistita restituita dall’API. Ogni punto è una finestra, non una misura del singolo ciclo. ${timeAxis ? `Distanze orizzontali proporzionali al tempo; riferimento temporale: ${escape(clockName)}. Periodo: ${escape(utcLabel(firstTime))} – ${escape(utcLabel(lastTime))}.` : "Ordine dei punti conservato."} Scala verticale adattata ai valori. Le curve si interrompono ai dati mancanti, ai gap espliciti e ai cambi di segmento.${baselinePresent ? " Il riferimento non è una soglia di allarme." : ""} ${escape(eventCaption)}${scope ? `<br>${escape(scope)}` : ""}</p>
    ${[...new Set(notes)].map((note) => `<p class="evidence-chart__warning">${escape(note)}</p>`).join("")}${table}`;
  return `<figure class="evidence-chart">${heading}
    <div class="evidence-chart__legend"><span><i class="evidence-chart__swatch evidence-chart__swatch--data" aria-hidden="true"></i>Misura per finestra</span>${baselinePresent ? '<span><i class="evidence-chart__swatch evidence-chart__swatch--reference" aria-hidden="true"></i>Riferimento disponibile</span>' : ""}${eventVisible ? '<span><i class="evidence-chart__swatch evidence-chart__swatch--event" aria-hidden="true"></i>Intervallo evento</span>' : ""}</div>
    <div class="evidence-chart__viewport"><svg class="evidence-chart__svg" viewBox="0 0 ${W} ${H}" width="100%" style="height:${H}px" role="group" aria-label="${escape(`Grafico di ${s.metric || "valori per finestra"}, ${measured.length} misure. ${timeAxis ? `Asse temporale ${clockName}` : "Asse per ordine dei punti"}.`)}"><title>${escape(s.metric || "Valori per finestra")}</title>${band}${yAxis}${phases}<path class="evidence-chart__axis" d="M${left},${top}V${bottom}H${right}" fill="none" stroke="#94a3b8"/>${referenceLines}${referencePoints}${valueLines}${marks}${xAxis}<text class="evidence-chart__tick" x="${right}" y="${H - 9}" text-anchor="end" fill="#475569" font-size="11">${timeAxis ? `Inizio finestra · ${clockName}` : "Ordine dei punti (non scala temporale)"}</text></svg></div>
    ${s.compact ? `<details class="evidence-chart__meta"><summary>Dettagli e qualità del grafico</summary>${supporting}</details>` : supporting}</figure>`;
}

// These helpers only lay out persisted observations; they never fit a reference,
// recompute a detector or combine the outputs of different methods.
function technicianBounds(values, supplied) {
  const bounds = values.filter(numeric);
  const fixed = Array.isArray(supplied) && supplied.length === 2 && supplied.every(numeric) && supplied[0] < supplied[1];
  if (fixed) bounds.push(...supplied);
  if (!bounds.length) return [0, 1];
  const scale = Math.max(...bounds.map(Math.abs)) || 1;
  let low = Math.min(...bounds) / scale, high = Math.max(...bounds) / scale;
  const padding = low === high ? Math.max(Math.abs(low) * .08, .08) : fixed ? 0 : (high - low) * .08;
  low = Math.max(-Number.MAX_VALUE / scale, low - padding);
  high = Math.min(Number.MAX_VALUE / scale, high + padding);
  return [low * scale, high * scale];
}

/** A common display scale for one indicator only, including each head's reference. */
export function technicianValueDomain(panels, field) {
  const values = (Array.isArray(panels) ? panels : []).flatMap((panel) => [
    ...(Array.isArray(panel.points) ? panel.points : []).map((point) => point[field]),
    ...(Array.isArray(panel.extent?.[field]) ? panel.extent[field] : []),
    typeof panel.reference === "object" && panel.reference !== null ? panel.reference[field] : panel.reference,
  ]);
  return technicianBounds(values);
}

/** One head / one indicator, with explicit time and optional shared value domains. */
export function renderTechnicianChart(points, {
  field = "value", title = "Andamento del valore", subtitle = "", reference = null,
  intervals = [], candidates = [], headId = "", timeDomain = null, valueDomain = null, highlights = true,
  includeTable = true, plain = false, width: requestedWidth = 1200, height: requestedHeight = 338,
  referenceField = null, referenceLabel = "Riferimento della testina",
  timeField = "window_start", valueLabel = "Osservato", referenceNote = null,
  step = false,
} = {}) {
  const supplied = Array.isArray(points) ? points : [];
  const rows = supplied.map((point, index) => ({
    ...point, index, time: timestamp(point[timeField]), endTime: timestamp(point.window_end),
    value: numeric(point[field]) && point.missing !== true ? point[field] : null,
    referenceValue: referenceField && numeric(point[referenceField]) ? point[referenceField] : reference,
    segment: point.segment_id, regime: point.regime_id, gapBefore: point.gap_before === true,
  }));
  // A band always belongs to the named head. Missing identity cannot authorize
  // putting a machine-wide event onto this individual head's chart.
  const ownIntervals = (Array.isArray(intervals) ? intervals : []).filter((item) =>
    present(headId) && String(item.head_id) === String(headId)
  ).map((item) => ({ ...item, start: timestamp(item.start_time), end: timestamp(item.end_time_exclusive) }))
    .filter((item) => item.start !== null && item.end !== null && item.end > item.start);
  const suppliedTimes = Array.isArray(timeDomain) ? timeDomain.map((value) => numeric(value) ? value : timestamp(value)) : [];
  const validDomain = suppliedTimes.length === 2 && suppliedTimes.every(numeric) && suppliedTimes[1] > suppliedTimes[0];
  const availableTimes = rows.flatMap((row) => [row.time, row.endTime]).filter(numeric);
  if (!availableTimes.length) availableTimes.push(...ownIntervals.flatMap((item) => [item.start, item.end]));
  const firstTime = validDomain ? suppliedTimes[0] : availableTimes.length ? Math.min(...availableTimes) : null;
  const lastTime = validDomain ? suppliedTimes[1] : availableTimes.length ? Math.max(...availableTimes) : null;
  const hasTime = firstTime !== null && lastTime !== null;
  const visible = hasTime ? rows.filter((row) => row.time !== null && row.time >= firstTime && (row.time < lastTime || (timeField === "window_end" && row.time === lastTime) || firstTime === lastTime)) : [];
  const measured = visible.filter((row) => row.value !== null);
  const hasReference = numeric(reference) || visible.some((row) => numeric(row.referenceValue));
  const [minimum, maximum] = technicianBounds([...measured.map((row) => row.value), ...visible.map((row) => row.referenceValue)], valueDomain);
  const scale = Math.max(Math.abs(minimum), Math.abs(maximum)) || 1;
  const low = minimum / scale, high = maximum / scale;
  const width = numeric(requestedWidth) ? Math.max(300, requestedWidth) : 1200;
  const height = numeric(requestedHeight) ? Math.max(220, Math.min(600, requestedHeight)) : 338;
  const left = 78, right = width - 24, top = 34, bottom = height - 62;
  const x = (time) => lastTime > firstTime ? left + (time - firstTime) / (lastTime - firstTime) * (right - left) : (left + right) / 2;
  const y = (value) => bottom - (value / scale - low) / (high - low) * (bottom - top);
  const when = (time) => displayTimestamp(time, false, true);
  const format = (value) => new Intl.NumberFormat("it-IT", { maximumSignificantDigits: 5 }).format(value);
  let path = "", previous = null;
  for (const row of visible) {
    if (row.value === null) { previous = null; continue; }
    // gap_before is computed by the read model before graphical reduction.
    // An explicit false permits a continuous reduced trace; absent metadata
    // keeps the conservative window-end check used by the evidence renderer.
    const broken = !previous || row.gapBefore
      || (present(previous.segment) && present(row.segment) && previous.segment !== row.segment)
      || (present(previous.regime) && present(row.regime) && previous.regime !== row.regime)
      || row.time <= previous.time
      || (!Object.hasOwn(row, "gap_before") && previous.endTime !== null && row.time > previous.endTime);
    path += broken ? `M${coordinate(x(row.time))} ${coordinate(y(row.value))} `
      : step ? `H${coordinate(x(row.time))} V${coordinate(y(row.value))} `
      : `L${coordinate(x(row.time))} ${coordinate(y(row.value))} `;
    previous = row;
  }
  const shownIntervals = highlights && hasTime ? ownIntervals.filter((item) => item.end > firstTime && item.start < lastTime) : [];
  let referencePath = '', previousReference = null;
  if(referenceField)for(const row of visible){
    if(!numeric(row.referenceValue)){previousReference=null;continue;}
    const broken=!previousReference || row.gapBefore || row.time<=previousReference.time || row.segment!==previousReference.segment || row.regime!==previousReference.regime;
    referencePath+=broken?`M${coordinate(x(row.time))} ${coordinate(y(row.referenceValue))} `
      :step?`H${coordinate(x(row.time))} V${coordinate(y(row.referenceValue))} `
      :`L${coordinate(x(row.time))} ${coordinate(y(row.referenceValue))} `;
    previousReference=row;
  }
  const referenceMarks=referenceField?visible.filter(row=>numeric(row.referenceValue)).map(row=>`<circle class="stat-reference-point" cx="${coordinate(x(row.time))}" cy="${coordinate(y(row.referenceValue))}" r="2.5" fill="#fff" stroke="#64748b" stroke-width="1.4"><title>Riferimento persistito: ${exact(row.referenceValue)}</title></circle>`).join(''):'';
  const bands = shownIntervals.map((item) => {
    const start = Math.max(left, x(item.start)), end = Math.min(right, x(item.end));
    const label = `${item.head_id} · ${item.event_id} · ${item.start_time} → ${item.end_time_exclusive} (fine esclusa) · episodio persistito`;
    return `<g class="technician-interval" data-event-head="${escape(item.head_id)}" data-event-id="${escape(item.event_id)}"><rect x="${coordinate(start)}" y="${top}" width="${coordinate(Math.max(0, end - start))}" height="${bottom - top}" rx="2"><title>${escape(label)}</title></rect><g class="technician-event-marker" role="button" tabindex="0" data-open-persisted-event="${escape(item.event_id)}" aria-label="Apri prima, durante e dopo: ${escape(item.method)} · ${escape(label)}"><circle cx="${coordinate((start+end)/2)}" cy="${top+9}" r="12" fill="transparent" stroke="none"/><path d="M ${coordinate((start+end)/2)} ${top+4} l 5 5 l -5 5 l -5 -5 Z" fill="#9a570c"/><title>Marcatore interattivo; la banda mantiene la durata reale. ${escape(label)}</title></g></g>`;
  }).join("");
  const candidateMarks = highlights && hasTime ? candidates.filter(c=>timestamp(c.window_end)>=firstTime && timestamp(c.window_end)<=lastTime).map(c=>'<circle class="useful-candidate" tabindex="0" role="img" aria-label="Finestra oltre soglia: '+escape(c.window_start)+' → '+escape(c.window_end)+'" cx="'+coordinate(x(timestamp(c.window_end)))+'" cy="'+(top+25)+'" r="4" fill="white" stroke="#9a570c" stroke-width="2"><title>Finestra oltre soglia; non implica una segnalazione persistente</title></circle>').join('') : '';
  const triggerMarks = shownIntervals.filter(e=>e.trigger && timestamp(e.trigger)>=firstTime && timestamp(e.trigger)<=lastTime).map(e=>'<line class="useful-trigger" x1="'+coordinate(x(timestamp(e.trigger)))+'" x2="'+coordinate(x(timestamp(e.trigger)))+'" y1="'+top+'" y2="'+bottom+'" stroke="#9a570c" stroke-dasharray="4 4"><title>Trigger '+escape(e.trigger)+'</title></line>').join('');
  const marks = measured.map((row) => {
    const description = `${headId} · ${when(timestamp(row.window_start))} → ${when(row.endTime)}${timeField === "window_end" ? " · disponibile a fine finestra" : ""} · valore ${exact(row.value)} · riferimento ${exact(row.referenceValue)} · ${numeric(row.observation_count) ? row.observation_count : "n/d"} osservazioni · segmento ${row.segment_id ?? "n/d"} · regime ${row.regime_id ?? "n/d"}`;
    return `<circle cx="${coordinate(x(row.time))}" cy="${coordinate(y(row.value))}" r="3" tabindex="0" role="img" aria-label="${escape(description)}" data-cursor-time="${escape(row[timeField])}" data-sync-time="${escape(row[timeField])}" data-point-readout="${escape(description)}" data-evidence-readout="${escape(description)}"><title>${escape(description)}</title></circle>`;
  }).join("");
  const yTickCount = width >= 500 ? 5 : 4;
  const yGrid = Array.from({ length: yTickCount }, (_, index) => {
    const value = (high - (high - low) * index / (yTickCount - 1)) * scale;
    const position = coordinate(top + (bottom - top) * index / (yTickCount - 1));
    return `<g><line x1="${left}" x2="${right}" y1="${position}" y2="${position}"/><text text-anchor="end" x="${left - 10}" y="${position + 4}">${escape(format(value))}</text></g>`;
  }).join("");
  const tickCount = lastTime > firstTime ? (width >= 900 ? 5 : width >= 500 ? 3 : 2) : 1;
  const xGrid = hasTime ? Array.from({ length: tickCount }, (_, index) => {
    const time = firstTime + (lastTime - firstTime) * index / Math.max(1, tickCount - 1);
    const position = coordinate(x(time));
    return `<g><line x1="${position}" x2="${position}" y1="${top}" y2="${bottom}"/><text text-anchor="${index === 0 ? "start" : index === tickCount - 1 ? "end" : "middle"}" x="${position}" y="${height - 30}">${escape(displayTimestamp(time, true, true))}</text></g>`;
  }).join("") : "";
  const legend = `<div class="consultation-legend"><span><i></i>${escape(valueLabel)} · ${escape(headId)}</span>${hasReference ? `<span><i class="reference"></i>${escape(referenceLabel)}</span>` : '<span class="note">Riferimento grafico non disponibile</span>'}${shownIntervals.length ? '<span class="interval-key"><i class="interval"></i>Evento persistente della testina</span>' : ""}</div>`;
  const svg = hasTime ? `<div class="consultation-svg-wrap"><svg data-sync-chart data-chart-start="${escape(new Date(firstTime).toISOString())}" data-chart-end="${escape(new Date(lastTime).toISOString())}" data-domain-start="${escape(new Date(firstTime).toISOString())}" data-domain-end="${escape(new Date(lastTime).toISOString())}" data-plot-left="${left}" data-plot-right="${right}" data-plot-top="${top}" data-plot-bottom="${bottom}" data-value-min="${minimum}" data-value-max="${maximum}" viewBox="0 0 ${width} ${height}" role="group" aria-label="${escape(title)}"><g class="technician-axis-grid">${yGrid}${xGrid}</g>${bands}${candidateMarks}${triggerMarks}${referenceField ? `<path class="consultation-reference" fill="none" d="${referencePath}"/>` : hasReference ? `<line class="consultation-reference" x1="${left}" x2="${right}" y1="${coordinate(y(reference))}" y2="${coordinate(y(reference))}"/>` : ""}${referenceMarks}<path class="consultation-line" d="${path.trim()}"/><g class="consultation-points">${marks}</g><line class="technician-cursor" x1="${left}" x2="${left}" y1="${top}" y2="${bottom}" visibility="hidden" pointer-events="none" stroke="#475569" stroke-dasharray="4 3"/><g class="consultation-axis"><text text-anchor="middle" x="${(left + right) / 2}" y="${height - 7}">${plain ? "Data e ora" : "Data e ora sorgente · fuso non verificato"}</text></g></svg></div>` : "";
  const details = includeTable && visible.length ? `<details class="evidence-chart__details"><summary>Dati del grafico (${visible.length} finestre)</summary><div class="evidence-chart__table-wrap" role="region" aria-label="Dati di ${escape(headId)}" tabindex="0"><table class="evidence-chart__table"><caption>${escape(headId)} · ${escape(title)} · valori persistiti esatti</caption><thead><tr><th scope="col">Inizio</th><th scope="col">Fine</th><th scope="col">Valore</th><th scope="col">Riferimento</th><th scope="col">Osservazioni</th><th scope="col">Segmento</th><th scope="col">Regime</th><th scope="col">Interruzione esplicita</th></tr></thead><tbody>${visible.map((row) => `<tr><td>${escape(row.window_start)}</td><td>${escape(row.window_end ?? "n/d")}</td><td>${exact(row.value)}</td><td>${exact(row.referenceValue)}</td><td>${escape(numeric(row.observation_count) ? row.observation_count : "n/d")}</td><td>${escape(row.segment_id ?? "n/d")}</td><td>${escape(row.regime_id ?? "n/d")}</td><td>${row.gapBefore ? "Sì" : "No"}</td></tr>`).join("")}</tbody></table></div></details>` : "";
  const missing = visible.length - measured.length;
  return `<figure class="technician-chart" data-chart-head="${escape(headId)}" data-chart-field="${escape(field)}"><figcaption class="consultation-chart__head"><div><h3>${escape(title)}</h3><p>${escape(subtitle)}</p></div>${plain ? "" : `<span>${measured.length}/${visible.length} misure</span>`}</figcaption>${legend}${plain ? "" : `<p class="sub">Limiti dell’asse: ${escape(format(minimum))} → ${escape(format(maximum))} · estensione completa del periodo e riferimento, se disponibile.</p>`}${!plain && field==="variability"?'<p class="sub">Variabilità persistita: mediana delle differenze assolute fra osservazioni successive nella finestra. È distinta dalla MAD rispetto alla mediana. Formula riscontrata nel codice storico R2 disponibile; snapshot esatto della generazione non attestato.</p>':""}${svg}${!measured.length ? '<p class="empty-evidence">Nessuna misura disponibile nel periodo. I dati assenti non sono valori a zero.</p>' : ""}${plain ? "" : `<p class="technician-chart-readout" data-point-readout-target aria-live="polite">Passa su un punto o raggiungilo con Tab per leggere valore, finestra e osservazioni.</p><details class="evidence-chart__meta"><summary>Grana, qualità e dati esatti</summary><p class="evidence-chart__caption">Ogni punto rappresenta l’indicatore di una finestra persistita, con estremi e numero di osservazioni nella tabella. Nessuna interpolazione: null, gap, segmenti e regimi interrompono le curve. ${missing ? `${missing} misure assenti. ` : ""}${rows.some((row) => row.time === null) ? "Finestre senza timestamp valido non posizionate sull’asse temporale. " : ""}${referenceNote ? escape(referenceNote) : `${escape(referenceLabel)}: riferimento persistito, non una soglia di allarme.`} Allineamento temporale non significa omogeneità fisica; unità e fuso restano da verificare.</p>${details}</details>`}</figure>`;
}
