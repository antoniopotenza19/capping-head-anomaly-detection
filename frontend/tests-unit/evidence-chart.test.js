import test from "node:test";
import assert from "node:assert/strict";
import { evidenceChart, renderTechnicianChart, technicianValueDomain } from "../evidence-chart.js";

const at = (minute) => `2026-06-08T10:${String(minute).padStart(2, "0")}:00Z`;
const point = (minute, value, extra = {}) => ({ window_start: at(minute), window_end: at(minute + 1), value, segment_id: "segment-a", ...extra });
const marks = (html) => [...html.matchAll(/<circle class="evidence-chart__point"[^>]+>/g)].map(([mark]) => mark);
const xPositions = (html) => marks(html).map((mark) => Number(mark.match(/cx="([^"]+)"/)[1]));
const valuePaths = (html) => [...html.matchAll(/<polyline class="evidence-chart__trace"[^>]+>/g)];

test("single finite measurement stays visible, accessible, exact and is not a fabricated line", () => {
  const html = evidenceChart({ values: [301], xLabels: ["10:00"], unit: "A" });
  assert.equal(marks(html).length, 1);
  assert.match(marks(html)[0], /role="img" aria-label="[^"]*301 A/);
  assert.match(marks(html)[0], /tabindex="0"/);
  assert.match(marks(html)[0], /fill="#2563eb"/);
  assert.equal(valuePaths(html).length, 0);
  assert.match(html, /Una sola misura/);
  assert.match(html, /asse per ordine dei punti/);
  assert.doesNotMatch(html, /fill-opacity=".001"|NaN|Infinity/);
});

test("empty evidence explicitly remains missing, including non-finite and nonnumeric values", () => {
  for (const s of [null, {}, { values: [null, undefined, NaN, Infinity, "0", false] }]) {
    const html = evidenceChart(s);
    assert.match(html, /I dati assenti non sono valori a zero/);
    assert.equal(marks(html).length, 0);
    assert.doesNotMatch(html, /<svg/);
  }
  assert.equal(marks(evidenceChart({ values: [0] })).length, 1);
});

test("null measurements preserve their x position and break the trace, never becoming zero", () => {
  const html = evidenceChart({ values: [1, 2, null, 4, 5] });
  assert.equal(valuePaths(html).length, 2);
  assert.equal(marks(html).length, 4);
  assert.match(html, /1 misure assenti/);
  assert.match(html, /<td>non disponibile<\/td>/);
  assert.deepEqual(marks(html).map((mark) => Number(mark.match(/data-point-index="(\d+)"/)[1])), [0, 1, 3, 4]);
});

test("irregular timestamps use proportional time rather than equally spaced indices", () => {
  const html = evidenceChart({ points: [point(0, 1), point(1, 2), point(10, 3)] });
  const [a, b, c] = xPositions(html);
  assert.ok(Math.abs((c - a) / (b - a) - 10) < 0.01);
  assert.equal(valuePaths(html).length, 1, "only adjacent windows connect; the later gap is open");
  assert.match(html, /Distanze orizzontali proporzionali al tempo/);
  assert.match(html, /2026-06-08 10:00:00.000 UTC/);
});

test("segment changes, explicit gaps and reversed time never join separate evidence", () => {
  const html = evidenceChart({ points: [point(0, 1), point(1, 2), point(2, 3, { segment_id: "segment-b" }), point(3, 4, { segment_id: "segment-b" }), point(5, 5, { segment_id: "segment-b" }), point(6, 6, { segment_id: "segment-b" })] });
  assert.equal(valuePaths(html).length, 3);
  assert.equal(valuePaths(evidenceChart({ points: [point(1, 1), point(0, 2)] })).length, 0);
  assert.equal(valuePaths(evidenceChart({ points: [point(0, 1), point(1, 2, { gap_before: true })] })).length, 0);
});

test("variable reference is dashed and point-specific; null references do not reuse scalar fallback", () => {
  const html = evidenceChart({ values: [10, 20, 30, 40], baselineValues: [9, 18, null, 37], baseline: 999, limit: 123456 });
  assert.match(html, /class="evidence-chart__reference"[^>]+stroke-dasharray="6 5"/);
  assert.match(marks(html)[1], /baseline 18/);
  assert.match(marks(html)[2], /baseline non disponibile/);
  assert.doesNotMatch(html, /999|123456/);
  assert.match(html, /Il riferimento non è una soglia di allarme/);
});

test("scalar reference is supported when no point or array reference is supplied", () => {
  const html = evidenceChart({ values: [1, 2], baseline: 1.5 });
  assert.match(html, /class="evidence-chart__reference"/);
  assert.match(marks(html)[0], /baseline 1.5/);
  const pointNull = evidenceChart({ baseline: 9, points: [point(0, 1, { baseline: null })] });
  assert.match(marks(pointNull)[0], /baseline non disponibile/);
  assert.doesNotMatch(pointNull, /class="evidence-chart__reference-point"/);
});

test("event interval is a distinct band with labelled context, not a threshold", () => {
  const html = evidenceChart({ points: Array.from({ length: 9 }, (_, i) => point(i, i + 2)), eventInterval: { start: at(3), end: at(6) } });
  assert.match(html, /class="evidence-chart__event-band"/);
  for (const label of ["Prima", "Durante", "Dopo"]) assert.match(html, new RegExp(`>${label}<`));
  assert.match(html, /Intervallo evento registrato/);
  assert.doesNotMatch(html, /estremo finale escluso/);
  assert.match(html, /Intervallo evento/);
  const missingTime = evidenceChart({ values: [1, 2], eventInterval: { start: at(3), end: at(6) } });
  assert.doesNotMatch(missingTime, /class="evidence-chart__event-band"/);
  assert.match(missingTime, /nessuna fascia temporale inventata/);
  const beforeSeries = evidenceChart({ points: [point(3, 1), point(4, 2)], eventInterval: { start: at(1), end: at(3) } });
  assert.doesNotMatch(beforeSeries, /class="evidence-chart__event-band"/);
});

test("all external strings are escaped in text, attributes, titles and detail cells", () => {
  const attack = '"><img src=x onerror="alert(1)"><script>x</script>\'&';
  const html = evidenceChart({ metric: attack, unit: attack, warnings: [attack], contextScope: { head_id: attack }, points: [point(0, 3, { segment_id: attack, event_phase: attack })], xLabels: [attack] });
  assert.doesNotMatch(html, /<img|<script|onerror="/);
  assert.match(html, /&lt;img/);
  assert.match(html, /&quot;/);
  assert.match(html, /&#39;/);
});

test("table preserves precise supplied evidence, missingness, observations and unit uncertainty", () => {
  const html = evidenceChart({ metric: "signal_1", unit: "A", unitStatus: "to_verify", points: [point(0, 1.234567891, { baseline: 1.234, observations: 99, observation_count: 40, event_phase: "during" }), point(1, null)] });
  assert.match(html, /Unità da verificare \(A\)/);
  assert.match(html, /<summary>Dati del grafico \(2 finestre\)/);
  assert.match(html, /<td>1.234567891<\/td>/);
  assert.match(html, /<td>40<\/td>/);
  assert.match(html, /segment-a/);
  assert.match(html, /Misura assente/);
  assert.match(html, /ogni punto/i);
});

test("UTC parsing is stable, time-only labels and partially missing timestamps use honest index axis", () => {
  const iso = evidenceChart({ values: [1, 2], timestamps: ["2026-06-08T10:00:00", "2026-06-08T12:01:00+02:00"] });
  assert.match(iso, /2026-06-08 10:01:00.000 UTC/);
  for (const timestamps of [["10:00", "10:01"], [at(0), null]]) {
    const html = evidenceChart({ values: [1, 2], timestamps });
    assert.match(html, /Timestamp completi non disponibili/);
    assert.match(html, /Punto 1/);
  }
});

test("vertical bounds include supplied observations, scalar references and valid zero", () => {
  for (const series of [{ values: [0, -10, 20], min: 0, max: 1 }, { values: [1e-10, 2e-10] }, { values: [-1e308, 1e308] }]) {
    const html = evidenceChart(series);
    assert.doesNotMatch(html, /NaN|Infinity/);
    for (const mark of marks(html)) {
      const y = Number(mark.match(/cy="([^"]+)"/)[1]);
      assert.ok(y >= 34 && y <= 193);
    }
  }
});

test("short intervals have distinct second-resolution tick labels", () => {
  const html = evidenceChart({ points: [point(0, 1), point(1, 2)] });
  assert.match(html, />08\/06 10:00:40<\/text>/);
  assert.match(html, />08\/06 10:01:20<\/text>/);
});

test("compact review charts keep provenance and exact data inside one disclosure", () => {
  const html = evidenceChart({ compact: true, points: [point(0, 1), point(1, 2)] });
  assert.match(html, /<details class="evidence-chart__meta">/);
  assert.match(html, /Dettagli e qualità del grafico/);
  assert.match(html, /Fonte: serie persistita restituita dall’API/);
  assert.match(html, /Dati del grafico \(2 finestre\)/);
});

test("empty evidence retains concrete warnings, unit disclaimer, scope, event and source dates", () => {
  const html = evidenceChart({
    metric: "signal_1", unit: "A", unitStatus: "to_verify",
    points: [point(0, null), point(1, null)],
    contextScope: { head_id: "H02", segment_id: "segment-a", variant_id: "EXP-001C", evaluation_phase: "calibration_review" },
    eventInterval: { start: at(0), end: at(2) },
    warnings: ["Segnale assente nel contesto disponibile", "Segnale assente nel contesto disponibile"],
  });
  assert.doesNotMatch(html, /<svg|evidence-chart__event-band/);
  assert.match(html, /Segnale assente nel contesto disponibile/);
  assert.equal((html.match(/Segnale assente nel contesto disponibile/g) || []).length, 1);
  assert.match(html, /Non interpretare la scala come unità fisica confermata/);
  assert.match(html, /Fonte: serie persistita restituita dall’API/);
  assert.match(html, /Timestamp disponibili nelle finestre: 2026-06-08 10:00:00.000 UTC/);
  assert.match(html, /Intervallo evento fornito:/);
  assert.match(html, /Nessuna fascia disegnata in assenza di misure/);
  assert.match(html, /Testina: H02 · Segmento: segment-a · Variante: EXP-001C · Fase: calibration_review/);
  assert.match(html, /Dati del grafico \(2 finestre\)/);
});

test("R3 naive machine-clock coordinates are not certified as UTC", () => {
  const html = evidenceChart({
    timestampSemantics: "source_machine_clock_timezone_unverified",
    points: [{ window_start: "2026-06-08T10:00:00", window_end: "2026-06-08T10:05:00", value: 2 }],
  });
  assert.match(html, /orario sorgente, fuso non verificato/);
  assert.match(html, /2026-06-08 10:00:00.000 \(orario sorgente\)/);
  assert.doesNotMatch(html, /UTC/);
});

test("zero-row evidence escapes explanations and preserves metadata without fabricating date context", () => {
  const attack = '<script>alert("x")</script>';
  const html = evidenceChart({
    values: [], warnings: [attack], unit: attack, unitStatus: "ambiguous",
    contextScope: { head_id: attack }, eventInterval: { start: "invalid", end: null },
  });
  assert.doesNotMatch(html, /<script|<svg|<table/);
  assert.match(html, /&lt;script&gt;/);
  assert.match(html, /Timestamp delle finestre non disponibili/);
  assert.match(html, /Intervallo evento privo di estremi temporali validi/);
  assert.match(html, /Testina: &lt;script&gt;/);
  assert.match(html, /Fonte: serie persistita restituita dall’API/);
  assert.match(html, /Non interpretare la scala come unità fisica confermata/);
});

const technicianOptions = { headId: "H01", timeDomain: [at(0), at(20)], title: "H01 · valore" };
const technicianMarks = (html) => [...html.matchAll(/<circle[^>]+data-cursor-time="([^"]+)"[^>]*>/g)].map(([mark, time]) => ({
  time, x: Number(mark.match(/cx="([^"]+)"/)[1]), y: Number(mark.match(/cy="([^"]+)"/)[1]), mark,
}));
const technicianPath = (html) => html.match(/<path class="consultation-line" d="([^"]*)"/)[1];
const domainFromChart = (html) => ["min", "max"].map((bound) => Number(html.match(new RegExp(`data-value-${bound}="([^"]+)"`))[1]));

test("four and eight heads share timestamp geometry and separate value/variability scales", () => {
  for (const count of [4, 8]) {
    const panels = Array.from({ length: count }, (_, index) => ({
      head_id: `H${index + 1}`,
      points: [point(index, index + 1, { variability: .02, segment_id: `head-${index}-local` }), point(10, 20, { variability: .04, segment_id: `head-${index}-local` })],
      reference: { value: index === count - 1 ? 80 : 12, variability: .03 },
    }));
    const valueDomain = technicianValueDomain(panels, "value");
    const variabilityDomain = technicianValueDomain(panels, "variability");
    assert.ok(valueDomain[1] >= 80, "own references take part in the common value scale");
    assert.ok(variabilityDomain[1] < 1, "variability never shares the level scale");
    const charts = panels.map((panel) => renderTechnicianChart(panel.points, {
      ...technicianOptions, headId: panel.head_id, reference: panel.reference.value, valueDomain,
    }));
    for (const [index, html] of charts.entries()) {
      assert.deepEqual(domainFromChart(html), valueDomain);
      assert.equal(technicianMarks(html).find((mark) => mark.time === at(10)).x, 627);
      assert.equal((technicianPath(html).match(/M/g) || []).length, 2, "source gaps stay open for each head independently");
      assert.match(html, new RegExp(`data-chart-head="H${index + 1}"`));
    }
  }
});

test("display bounds cannot clip measurements or the head's persisted reference", () => {
  const html = renderTechnicianChart([point(0, -120), point(1, 250)], {
    ...technicianOptions, valueDomain: [0, 10], reference: 300,
  });
  const [minimum, maximum] = domainFromChart(html);
  assert.ok(minimum <= -120 && maximum >= 300);
  for (const mark of technicianMarks(html)) assert.ok(mark.y >= 34 && mark.y <= 276);
  const referenceY = Number(html.match(/class="consultation-reference"[^>]+y1="([^"]+)"/)[1]);
  assert.ok(referenceY >= 34 && referenceY <= 276);
});

test("common domains use full persisted extents when graphical samples omit extrema", () => {
  const panels = [{ points: [point(0, 1)], reference: { value: 2, variability: .1 }, extent: { value: [-90, 120], variability: [0, .8] } }];
  const domain = technicianValueDomain(panels, "value");
  assert.ok(domain[0] < -90 && domain[1] > 120);
  const variability = technicianValueDomain(panels, "variability");
  assert.ok(variability[0] <= 0 && variability[1] > .8 && variability[1] < 1);
  assert.deepEqual(technicianValueDomain([{ ...panels[0], points: [point(0, 100)] }], "value"), domain);
});

test("nulls, local segment/regime changes and real gaps break curves; zero and isolated points remain visible", () => {
  const points = [
    point(0, 0, { regime_id: "A" }), point(1, null, { regime_id: "A" }),
    point(2, 3, { regime_id: "A" }), point(3, 4, { regime_id: "A" }),
    point(4, 5, { segment_id: "other", regime_id: "A" }),
    point(5, 6, { segment_id: "other", regime_id: "B" }),
    point(6, 7, { segment_id: "other", regime_id: "B", gap_before: true }),
  ];
  const html = renderTechnicianChart(points, technicianOptions);
  assert.equal(technicianMarks(html).length, 6);
  assert.equal((technicianPath(html).match(/L/g) || []).length, 1);
  assert.equal((technicianPath(html).match(/M/g) || []).length, 5);
  assert.equal(technicianMarks(html)[0].time, at(0));
  assert.match(html, /1 misure assenti/);
  assert.match(html, /<td>non disponibile<\/td>/);
  const singleton = renderTechnicianChart([point(4, 10)], technicianOptions);
  assert.equal(technicianMarks(singleton).length, 1);
  assert.doesNotMatch(technicianPath(singleton), /L/);
});

test("authoritative continuity survives graphical reduction without hiding an actual gap", () => {
  const reduced = [point(0, 1), point(10, 2, { gap_before: false })];
  assert.match(technicianPath(renderTechnicianChart(reduced, technicianOptions)), /L/);
  reduced[1].gap_before = true;
  assert.doesNotMatch(technicianPath(renderTechnicianChart(reduced, technicianOptions)), /L/);
  delete reduced[1].gap_before;
  assert.doesNotMatch(technicianPath(renderTechnicianChart(reduced, technicianOptions)), /L/);
  reduced[1].gap_before = false;
  reduced[1].segment_id = "other-head-local-segment";
  assert.doesNotMatch(technicianPath(renderTechnicianChart(reduced, technicianOptions)), /L/);
});

test("events retain exact time extents with no measurements and cannot leak across heads", () => {
  const intervals = [
    { head_id: "H01", event_id: "own-event", start_time: at(4), end_time_exclusive: at(6) },
    { head_id: "H02", event_id: "other-event", start_time: at(0), end_time_exclusive: at(20) },
    { event_id: "missing-head-event", start_time: at(1), end_time_exclusive: at(3) },
  ];
  const html = renderTechnicianChart([], { ...technicianOptions, intervals });
  assert.equal(technicianMarks(html).length, 0);
  assert.match(html, /Nessuna misura disponibile/);
  assert.match(html, /data-event-id="own-event"/);
  assert.doesNotMatch(html, /other-event|missing-head-event/);
  const band = html.match(/<rect x="([^"]+)"[^>]+width="([^"]+)"/);
  assert.equal(Number(band[1]), 297.6);
  assert.equal(Number(band[2]), 109.8);
  const reduced = renderTechnicianChart([point(0, 1), point(19, 2)], { ...technicianOptions, intervals });
  assert.deepEqual(reduced.match(/<rect x="([^"]+)"[^>]+width="([^"]+)"/).slice(1), band.slice(1));
  assert.doesNotMatch(renderTechnicianChart([], { ...technicianOptions, intervals, highlights: false }), /data-event-id/);
});

test("timestamp zoom selects real windows and exposes one common cursor geometry", () => {
  const html = renderTechnicianChart([point(0, 1), point(1, 2), point(9, 4), point(10, 5), point(19, 6)], {
    ...technicianOptions, timeDomain: [at(1), at(19)],
  });
  const marks = technicianMarks(html);
  assert.deepEqual(marks.map((mark) => mark.time), [at(1), at(9), at(10)]);
  assert.equal(marks[0].x, 78);
  assert.equal(marks[2].x, 627);
  assert.match(html, /data-chart-start="2026-06-08T10:01:00.000Z"/);
  assert.match(html, /data-plot-left="78" data-plot-right="1176"/);
  assert.match(html, /class="technician-cursor"[^>]+visibility="hidden"/);
  assert.match(marks[0].mark, /tabindex="0" role="img"/);
  assert.match(marks[0].mark, /data-point-readout=/);
  assert.doesNotMatch(html, /UTC|NaN|Infinity/);
});

test("narrow charts retain readable logical pixels, bounded geometry and sparse ticks", () => {
  const points = [point(0, -12), point(10, 0), point(19, 20)];
  const html = renderTechnicianChart(points, { ...technicianOptions, width: 360, height: 300 });
  assert.match(html, /viewBox="0 0 360 300"/);
  assert.match(html, /data-plot-left="78" data-plot-right="336" data-plot-top="34" data-plot-bottom="238"/);
  assert.deepEqual(technicianMarks(html).map((mark) => mark.x), [78, 207, 323.1]);
  for (const mark of technicianMarks(html)) {
    assert.ok(mark.x >= 78 && mark.x <= 336);
    assert.ok(mark.y >= 34 && mark.y <= 238);
  }
  const grid = html.match(/<g class="technician-axis-grid">(.*?)<\/g><path/);
  assert.ok(grid);
  assert.equal((grid[1].match(/<text/g) || []).length, 6, "four value ticks and two time ticks on mobile");
  const medium = renderTechnicianChart(points, { ...technicianOptions, width: 600, height: 300 });
  const mediumGrid = medium.match(/<g class="technician-axis-grid">(.*?)<\/g><path/)[1];
  assert.equal((mediumGrid.match(/<text/g) || []).length, 8, "five value ticks and three time ticks at medium width");
  const minimum = renderTechnicianChart(points, { ...technicianOptions, width: 20, height: 20 });
  assert.match(minimum, /viewBox="0 0 300 220"/);
  const defaults = renderTechnicianChart(points, { ...technicianOptions, width: NaN, height: Infinity });
  assert.match(defaults, /viewBox="0 0 1200 338"/);
  assert.doesNotMatch(html + minimum + defaults, /NaN|Infinity/);
});

test("method overlays do not alter observations, reference or time/value geometry", () => {
  const points = [point(0, 3), point(1, 4)];
  const before = structuredClone(points);
  const base = { ...technicianOptions, reference: 9 };
  const a = renderTechnicianChart(points, { ...base, intervals: [] });
  const b = renderTechnicianChart(points, { ...base, intervals: [{ head_id: "H01", event_id: "M1-E", start_time: at(0), end_time_exclusive: at(1) }] });
  assert.deepEqual(points, before);
  assert.equal(technicianPath(a), technicianPath(b));
  assert.deepEqual(technicianMarks(a), technicianMarks(b));
  assert.deepEqual(domainFromChart(a), domainFromChart(b));
});

test("a shared external table can opt out of repeated chart tables without losing quality or point evidence", () => {
  const points = [point(0, 1.23456789, { observation_count: 19 }), point(1, null)];
  const complete = renderTechnicianChart(points, technicianOptions);
  const compact = renderTechnicianChart(points, { ...technicianOptions, includeTable: false });
  assert.match(complete, /<table/);
  assert.doesNotMatch(compact, /<table/);
  assert.deepEqual(technicianMarks(compact), technicianMarks(complete));
  assert.equal(technicianPath(compact), technicianPath(complete));
  assert.match(compact, /finestra persistita/);
  assert.match(compact, /1 misure assenti/);
  assert.match(compact, /19 osservazioni/);
  assert.match(compact, /Grana, qualità/);
});

test("technician chart keeps exact source evidence, escapes labels and never coerces missing values", () => {
  const attack = '<script>alert("x")</script>';
  const html = renderTechnicianChart([
    point(0, 1.234567891, { observation_count: 19, segment_id: attack }),
    point(1, "0"), point(2, false), point(3, NaN),
  ], { ...technicianOptions, title: attack, subtitle: attack, headId: attack });
  assert.equal(technicianMarks(html).length, 1);
  assert.match(html, /<td>1.234567891<\/td>/);
  assert.match(html, /<td>19<\/td>/);
  assert.doesNotMatch(html, /<script|NaN|Infinity/);
  assert.match(html, /&lt;script&gt;/);
  const extreme = renderTechnicianChart([point(0, -1e308), point(1, 1e308)], technicianOptions);
  assert.doesNotMatch(extreme, /NaN|Infinity/);
});
