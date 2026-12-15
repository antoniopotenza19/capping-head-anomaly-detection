"""Generate one bounded native technical report from validated, persisted results."""

from __future__ import annotations

import json

import pandas as pd
import trial


def build():
    assert not (trial.HERE / "COMPLETE.json").exists()
    assert (
        trial.read(trial.HERE / "VALIDATION.json")["status"] == "PASS_TECHNICAL_WITH_SCOPE_LIMITS"
    )
    dec = pd.read_csv(trial.HERE / "decomposition.csv")
    thresholds = pd.read_csv(trial.HERE / "thresholds.csv")
    test = pd.read_csv(trial.HERE / "test_summary.csv")
    effects = pd.read_csv(trial.HERE / "status_effect.csv")
    seeds = pd.read_csv(trial.HERE / "seed_agreement.csv")
    scale = pd.read_csv(trial.HERE / "test_scale.csv")
    hours = pd.read_csv(trial.HERE / "m2_tail_hours.csv", dtype={"day": str})
    leave = pd.read_csv(trial.HERE / "leave_one_day_out.csv", dtype={"omitted_day": str})
    tops = pd.read_csv(trial.HERE / "top_heads.csv")
    cohorts = pd.read_csv(trial.HERE / "cohort_summary.csv")
    freeze = trial.read(trial.HERE / "FREEZE.json")
    precheck = trial.read(trial.HERE / "PRECHECK.json")
    title = "Calibrazione coerente con il test: confronto dei peer"
    blocks, sources, charts, tables, datasets, chart_map = [], [], [], [], {}, []

    def md(identifier, body, source=None):
        block = {"id": identifier, "type": "markdown", "body": body}
        if source:
            block["sourceId"] = source
        blocks.append(block)

    def data(identifier, frame, file):
        datasets[identifier] = json.loads(frame.to_json(orient="records"))
        assert len(datasets[identifier]) <= 2000
        path = str(trial.HERE / file)
        sources.append(
            {
                "id": identifier,
                "label": file,
                "path": path,
                "query": {
                    "engine": "DuckDB",
                    "language": "sql",
                    "sql": f"SELECT * FROM read_csv_auto('{path.replace(chr(92), '/')}')",
                    "tables_used": [path],
                    "description": "Risultati persistiti della prova; nessun nuovo fit.",
                    "filters": ["M0–M5; M6 esclusa; stessi periodi sorgente; test retrospettivo"],
                    "metric_definitions": {
                        "alert_share": (
                            "alert / finestre decidibili nella popolazione comune FLAG0 pulita; non"
                            " accuracy"
                        ),
                        "seed_cv": "std popolazione delle tre soglie per seed / media",
                        "score_changed_share": (
                            "score non isclose(1e-10,1e-12) / finestre comuni di calibrazione"
                        ),
                    },
                },
            }
        )

    def chart(identifier, caption, dataset, y, description, grouping=None, percent=False):
        encoding = {
            "x": {"field": "machine", "type": "nominal"},
            "y": {"field": y, "type": "quantitative"},
        }
        options = {"orientation": "vertical", "showLegend": bool(grouping)}
        if grouping:
            encoding["color"] = {"field": grouping, "type": "nominal"}
            options["grouping"] = "grouped"
        item = {
            "id": identifier,
            "title": caption,
            "description": description,
            "showDescription": True,
            "type": "bar",
            "datasetId": dataset,
            "sourceId": dataset,
            "encodings": encoding,
            "options": options,
            "palette": {"kind": "categorical" if grouping else "sequential", "name": "blue"},
        }
        if percent:
            item["valueFormat"] = "percent"
        charts.append(item)
        blocks.append({"id": identifier + "-block", "type": "chart", "chartId": identifier})
        chart_map.append(
            {
                "id": identifier,
                "question": caption,
                "family": "comparison/bar",
                "fields": encoding,
                "palette_policy": "blue plus neutral references",
                "rationale": (
                    "Confronto discreto tra sei macchine/varianti, non andamento temporale."
                ),
            }
        )

    def table(identifier, caption, dataset, fields, sort):
        rows = datasets[dataset]
        columns = [
            {
                "field": f,
                "label": label,
                "type": "number" if rows and isinstance(rows[0].get(f), (float, int)) else "text",
            }
            for f, label in fields
        ]
        tables.append(
            {
                "id": identifier,
                "title": caption,
                "datasetId": dataset,
                "sourceId": dataset,
                "columns": columns,
                "defaultSort": {"field": sort, "direction": "asc"},
            }
        )
        blocks.append({"id": identifier + "-block", "type": "table", "tableId": identifier})

    for ident, frame, filename in [
        ("dec", dec, "decomposition.csv"),
        ("thresholds", thresholds, "thresholds.csv"),
        ("test", test, "test_summary.csv"),
        ("effects", effects, "status_effect.csv"),
        ("seeds", seeds, "seed_agreement.csv"),
        ("scale", scale, "test_scale.csv"),
        ("hours", hours, "m2_tail_hours.csv"),
        ("leave", leave, "leave_one_day_out.csv"),
        ("tops", tops, "top_heads.csv"),
        ("cohorts", cohorts, "cohort_summary.csv"),
    ]:
        data(ident, frame, filename)
    md("title", f"# {title}")
    md(
        "summary",
        "## Sintesi tecnica\n\nIl controllo preliminare ha riprodotto il test precedente entro le"
        " tolleranze congelate. P1 rende coerente il calcolo dei peer tra calibrazione e test; non"
        " cambia rete, centri, scale o date. Le differenze di soglia non sono una prova di migliore"
        " rilevazione dei guasti. P1 e P2 sono uguali in calibrazione: l'effetto della regola sugli"
        " status si misura separatamente nel test. La prova resta KEEP_PILOT e non modifica i"
        " documenti della tesi.",
    )
    md(
        "coverage",
        "## I peer spiegano le finestre aggiunte in calibrazione\n\nGli istanti sono endpoint"
        " temporali distinti, non righe testina. P0 accetta solo peer con tutta la finestra FLAG0"
        " pulita; P1 ammette anche peer localmente OK durante FLAG1. I target della soglia restano"
        " FLAG0 puliti in entrambi i rami. Il grafico degli score cambiati usa soltanto le finestre"
        " presenti in entrambi: separa quindi un diverso riferimento contemporaneo dall'aumento"
        " della copertura.",
        "dec",
    )
    chart(
        "score-change",
        "Score cambiati sulle finestre comuni",
        "dec",
        "score_changed_share",
        "Quota di finestre testina di calibrazione comuni P0–P1; tolleranza 1e-10/1e-12.",
        percent=True,
    )
    table(
        "decomposition",
        "Copertura e scomposizione P0–P1",
        "dec",
        [
            ("machine", "Macchina"),
            ("p0_instants", "Istanti P0"),
            ("p1_instants", "Istanti P1"),
            ("common_rows", "Righe comuni"),
            ("extra_rows", "Righe aggiunte"),
            ("score_changed_share", "Quota score diversi"),
            ("ratio_median", "Rapporto mediano"),
            ("ratio_q99", "Rapporto p99"),
            ("q99_p0_all", "q99 P0 diagnostico"),
            ("q99_p1_common", "q99 P1 comuni"),
            ("q99_p1_all", "q99 P1 totale"),
            ("common_quantile_status", "Supporto comuni"),
        ],
        "machine",
    )
    md(
        "threshold-story",
        "## La soglia cambia senza riaddestrare il modello\n\nLa tabella riporta le soglie"
        " operative della prova e il loro supporto. Servono almeno 200 istanti e 3 giorni"
        " produttivi: quando mancano, la soglia è N/D, non zero. Il q99 diagnostico nella"
        " scomposizione non autorizza decisioni. P3 aggiunge soltanto eventuali finestre FLAG1"
        " recuperate: non le trasforma in FLAG0.",
        "thresholds",
    )
    table(
        "threshold-table",
        "Soglie e supporto per variante",
        "thresholds",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("status", "Stato"),
            ("instants", "Istanti"),
            ("days", "Giorni"),
            ("threshold", "Soglia"),
            ("seed_cv", "CV soglie fra seed"),
            ("recovered_calibration_rows", "FLAG1 recuperate"),
        ],
        "machine",
    )
    md(
        "test-story",
        "## Nel test P0 e P1 cambiano soltanto la soglia\n\nP0 e P1 leggono esattamente gli stessi"
        " score sorgente. La quota mostrata è segnalazioni / finestre testina FLAG0 pulite"
        " decidibili, sulla popolazione comune valutabile. Non è una quota di guasti accertati o di"
        " falsi positivi. P2 modifica anche i peer quando scatta la regola sugli status; le testine"
        " escluse dai peer restano valutate.",
        "test",
    )
    chart(
        "test-alerts",
        "Segnalazioni FLAG0 per variante",
        "test",
        "alert_share",
        "Popolazione comune valutabile; celle N/D senza soglia non sono quote zero.",
        "variant",
        True,
    )
    table(
        "test-counts",
        "Numeratori e denominatori del test FLAG0",
        "test",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("windows", "Finestre comuni FLAG0"),
            ("decidable", "Decidibili"),
            ("alerts", "Segnalazioni"),
            ("alert_share", "Quota"),
            ("added_scoreable", "Valutabili aggiunte"),
            ("lost_scoreable", "Valutabili perse"),
        ],
        "machine",
    )
    md(
        "status-story",
        "## L'effetto della regola sugli status è isolato a soglia fissa\n\nIl confronto seguente"
        " usa la stessa soglia P1 per P1 e P2, così un cambiamento delle decisioni non può"
        " dipendere dalla taratura. Le finestre della testina esclusa dai peer restano nel test; le"
        " finestre recuperate sono una popolazione separata, non nuovo FLAG0.",
        "effects",
    )
    table(
        "status-effect",
        "Effetto status con soglia P1 fissa",
        "effects",
        [
            ("machine", "Macchina"),
            ("common_flag0", "FLAG0 comuni"),
            ("p1_alerts", "Alert P1"),
            ("p2_alerts", "Alert P2"),
            ("changed_decisions", "Decisioni cambiate"),
            ("changed_scores", "Score cambiati"),
            ("excluded_target_windows", "Target esclusi dai peer"),
        ],
        "machine",
    )
    table(
        "cohort-table",
        "Popolazioni separate della regola",
        "cohorts",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("cohort", "Popolazione"),
            ("windows", "Finestre"),
            ("decidable", "Decidibili"),
            ("alerts", "Segnalazioni"),
        ],
        "machine",
    )
    md(
        "heads-story",
        "## Le testine più segnalate vanno studiate, non eliminate\n\n"
        "Le prime cinque testine sono ordinate per numero di segnalazioni, non per accuracy. "
        "La quota a fianco tiene conto dell'esposizione. Nessuna testina è esclusa automaticamente "
        "dal test perché lo score è elevato.",
        "tops",
    )
    table(
        "top-heads",
        "Prime cinque testine per macchina e variante",
        "tops",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("head", "Testina"),
            ("windows", "Finestre"),
            ("alerts", "Segnalazioni"),
            ("alert_share", "Quota"),
        ],
        "machine",
    )
    md(
        "seed-story",
        "## CV delle soglie e accordo fra seed misurano cose diverse\n\n"
        "Il CV è la dispersione relativa delle tre soglie, non instabilità delle predizioni. "
        "Il Jaccard minimo è l'intersezione / unione peggiore fra coppie di seed delle finestre "
        "FLAG0 segnalate nel test, ciascun seed con la propria soglia. Unione vuota significa N/D. "
        "Questa prova non modifica il gate storico del 10%.",
        "seeds",
    )
    chart(
        "seed-cv",
        "CV delle soglie fra seed",
        "seeds",
        "cv_thresholds_between_seeds",
        "Tre seed e soglie proprie; non è una misura della variabilità delle predizioni.",
        "variant",
        True,
    )
    table(
        "seed-table",
        "Accordo sulle decisioni tra seed",
        "seeds",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("cv_thresholds_between_seeds", "CV soglie"),
            ("minimum_jaccard", "Jaccard minimo"),
        ],
        "machine",
    )
    md(
        "m2-story",
        "## M2/H01 rimane un caso da chiarire con PLANT\n\nLa coda di calibrazione viene riportata"
        " per testina, giorno e ora, senza cambiare i giorni scelti. La misura di S1"
        " confronta il target con i peer contemporanei. Gli orari sono quelli sorgente: il fuso non"
        " è confermato. Togliere un giorno è una sensibilità descrittiva, non una nuova"
        " calibrazione adottata.",
        "hours",
    )
    table(
        "m2-hours",
        "Coda M2 per ora sorgente",
        "hours",
        [
            ("variant", "Variante"),
            ("day", "Giorno"),
            ("head", "Testina"),
            ("source_hour", "Ora sorgente"),
            ("windows", "Finestre sopra soglia"),
            ("median_z_sig1", "z S1 mediano"),
            ("median_raw_residual", "Residuo grezzo mediano"),
        ],
        "day",
    )
    table(
        "leave-table",
        "M2: soglia togliendo un giorno",
        "leave",
        [
            ("variant", "Variante"),
            ("omitted_day", "Giorno omesso"),
            ("instants", "Istanti rimasti"),
            ("days", "Giorni rimasti"),
            ("threshold", "Soglia"),
        ],
        "omitted_day",
    )
    md(
        "scale-story",
        "## I primi tre giorni di test non sono un riferimento certificato\n\nIl q99 dei primi tre"
        " giorni produttivi di test descrive la scala dello score fuori calibrazione. Può includere"
        " anomalie vere e non è usato per ritarare o per stabilire un vincitore.",
        "scale",
    )
    table(
        "scale-table",
        "Scala di calibrazione e primi tre giorni di test",
        "scale",
        [
            ("machine", "Macchina"),
            ("dates", "Date sorgente"),
            ("instants", "Istanti"),
            ("diagnostic_q99_first3", "q99 test diagnostico"),
            ("p0_threshold", "Soglia P0"),
            ("p1_threshold", "Soglia P1"),
        ],
        "machine",
    )
    md(
        "method",
        "## Disegno e verifica: stessa rete, stesso preprocessing\n\nRete masked B600 con tre seed,"
        " checkpoint caricati senza nuovo fit. M0, M1, M2, M3 e M5 erano nel training; M4 era"
        " tenuta fuori dalla rete e ha solo normalizzazione e calibrazione proprie. M6 è fuori dal"
        " confronto. Centri, scale, provider, finestre e date restano quelli sorgente. La soglia"
        " usa q99 interpolato a massa totale uguale per testina sullo score medio dei seed. Un"
        " validator separato ricalcola quantili, scomposizione, stati causali e conteggi. Il replay"
        " preliminare usa tre date per macchina scelte per posizione nel calendario, non per score."
        " Feature: rtol 1e-10 / atol 1e-12. Score neurali: rtol 1e-6 / atol 1e-8 per aritmetica"
        " CPU/batch.",
    )
    md(
        "limits",
        "## Coerenza del contratto non significa validazione dei guasti\n\nIl test è retrospettivo"
        " e già esplorato. FLAG0 e status OK non certificano assenza di guasti; Standby non"
        " identifica da solo la causa fisica. Finestre non valutabili restano N/D, senza"
        " imputazione. Su M2 alcuni file finali mancanti nella sorgente restano mancanti. Nessun"
        " bootstrap aggiuntivo o nuova label industriale è introdotto da questa prova. Le"
        " differenze P0–P1 si adottano metodologicamente per coerenza, non per ridurre gli alert."
        " Non è attivata alcuna nuova politica operativa o automatica di esclusione.",
    )
    md(
        "next",
        "## Prossimo passo: chiarire H01 prima di ritarare M2\n\n- Valutare insieme l'adozione del"
        " contratto P1 come correzione separata e tracciata.\n- Chiedere ad PLANT se H01 il 26–27"
        " gennaio 2026 aveva interventi o comportamento atteso, confermando prima il fuso degli"
        " orari.\n- Mantenere la regola sui segnali come indicatore; questa prova non la usa per"
        " escludere dati.\n- Non aggiornare ancora la tesi o rimuovere run precedenti.",
    )
    md(
        "questions",
        "## Questioni ancora aperte\n\nLo spostamento H01 è un problema fisico, una configurazione"
        " o una caratteristica normale? Le differenze di coda di M5 dipendono da peer validi nel"
        " test, ma la nuova soglia ha un costo accettabile di segnalazioni fuori calibrazione?"
        " Servono revisione aziendale dei casi e una nuova prova autorizzata, non accuracy sugli"
        " status.",
    )
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "blocks": blocks,
            "charts": charts,
            "tables": tables,
            "sources": sources,
        },
        "snapshot": {
            "version": 1,
            "status": "ready",
            "generatedAt": trial.now(),
            "datasets": datasets,
        },
        "sources": sources,
    }
    trial.save("artifact.json", artifact)
    trial.save(
        "REPORT_NOTES.json",
        {
            "audience": "technical",
            "delivery": "mcp-app",
            "chart_map": chart_map,
            "precheck": precheck,
            "machines": freeze["machines"],
            "section_roles": [
                "technical summary",
                "findings",
                "scope",
                "model/design validation",
                "limits",
                "next steps",
                "further questions",
            ],
            "omissions": {
                "accuracy": "not the task; status is not verified fault ground truth",
                "full head-day chart dataset": "bounded report; full CSV retained locally",
            },
        },
    )
    print("ARTIFACT", len(blocks), "blocks", len(json.dumps(artifact)), "bytes", flush=True)


if __name__ == "__main__":
    build()
