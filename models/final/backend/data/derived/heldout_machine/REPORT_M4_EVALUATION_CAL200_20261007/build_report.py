"""Native technical report from closed evaluation, using actual DuckDB queries."""

import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p / "README.md").exists())
RUN = "backend/data/derived/heldout_machine/AD_M4_EVALUATION_CAL200_20261007_V1"
TITLE = "M4: valutazione con calibrazione da 200 finestre"


def build():
    result = json.loads((ROOT / RUN / "RESULTS.json").read_text())
    conn = duckdb.connect()
    queries = {
        "cohorts": f"SELECT * FROM read_csv('{RUN}/cohorts.csv',auto_detect=true) ORDER BY cohort",
        "heads": f"SELECT * FROM read_csv('{RUN}/heads.csv',auto_detect=true) ORDER BY alert_share DESC,head",
        "daily": f"SELECT day::VARCHAR AS day, cohort, rows, alerts, alert_share FROM read_csv('{RUN}/daily_cohorts.csv',auto_detect=true) WHERE cohort IN ('FLAG0_CLEAN','FLAG1_MIXED_HEAD_OK') ORDER BY day,cohort",
        "curves": f"""WITH d AS (SELECT * FROM read_csv('{RUN}/daily_heads.csv',auto_detect=true))
            SELECT day::VARCHAR AS day,head AS series,rows,alerts,alert_share,sig1_z,
                raw_sig1,peer_residual,common_sig1,median_ratio FROM d
            WHERE head IN ('H11','H03','H29') UNION ALL
            SELECT day::VARCHAR,'Mediana altre testine',sum(rows),sum(alerts),
                sum(alerts)::DOUBLE/sum(rows),median(sig1_z),median(raw_sig1),
                median(peer_residual),median(common_sig1),median(median_ratio)
            FROM d WHERE head NOT IN ('H11','H03','H29') GROUP BY day ORDER BY day,series""",
        "contributions": f"SELECT * FROM read_csv('{RUN}/feature_contributions.csv',auto_detect=true) WHERE population='ALERT_CLEAN' ORDER BY error_share DESC",
        "coverage": f"SELECT *, rows::DOUBLE/{result['prepared_window_rows']} AS share FROM read_csv('{RUN}/coverage.csv',auto_detect=true) ORDER BY rows DESC",
        "seeds": f"SELECT * FROM read_csv('{RUN}/seed_agreement.csv',auto_detect=true) ORDER BY seed_a,seed_b",
        "contrasts": f"SELECT * FROM read_csv('{RUN}/cal_future_contrasts.csv',auto_detect=true) WHERE feature='Signal1' ORDER BY head",
        "core": f"""SELECT v.alert,v.outside_core,coalesce(s.rows,0) AS rows
            FROM (VALUES (false,false),(false,true),(true,false),(true,true))
            AS v(alert,outside_core)
            LEFT JOIN read_csv('{RUN}/input_vs_ae.csv',auto_detect=true) s
            USING(alert,outside_core) ORDER BY v.alert,v.outside_core""",
        "patterns": f"SELECT *,instants::DOUBLE/{result['supported_instants']} AS share FROM read_csv('{RUN}/consensus_patterns.csv',auto_detect=true) ORDER BY instants DESC",
    }
    datasets, sources = {}, []
    for name, sql in queries.items():
        df = conn.execute(sql).df()
        datasets[name] = json.loads(df.to_json(orient="records", double_precision=12))
        sources.append(
            {
                "id": name,
                "label": "Valutazione M4 CAL200 — " + name,
                "path": RUN + "/VALIDATION.json",
                "query": {
                    "engine": "DuckDB " + duckdb.__version__,
                    "language": "SQL",
                    "sql": sql,
                    "executed_at": datetime.now(UTC).isoformat(),
                    "tables_used": [
                        RUN
                        + "/"
                        + (
                            "daily_heads"
                            if name == "curves"
                            else {
                                "daily": "daily_cohorts",
                                "contributions": "feature_contributions",
                                "seeds": "seed_agreement",
                                "contrasts": "cal_future_contrasts",
                                "core": "input_vs_ae",
                                "patterns": "consensus_patterns",
                            }.get(name, name)
                        )
                        + ".csv"
                    ],
                    "description": "Query eseguita sulla run diagnostica chiusa; score e decisioni riconciliati col futuro proprio CAL200. Codice evaluate.py congelato e continuazione tecnica resume_coverage.py preservati.",
                    "filters": [
                        "M4 esclusa dal training neurale; rete B600/riferimento R600 invariati",
                        "Tutto il futuro dopo ultima calibrazione200; nessun filtro del core futuro",
                        "FLAG0 pulito principale; FLAG1 con testina OK distinto; altri score preesistenti solo audit",
                    ],
                    "metric_definitions": [
                        "Quota alert=finestre-testina sopra soglia/finestre-testina della coorte; non accuracy",
                        "Finestre60s a passo10s sovrapposte; conteggi non episodi indipendenti",
                        "Curve=mediane per giorno/testina; mediana altre=mediana delle mediane delle altre33, non controlli sani",
                        "Contributo feature=somma squared_feature/somma squared di tutte quattro negli alert FLAG0",
                        "Coverage=finestra-testina endpoint scoreable ammessa/endpoint preparati esposti, dopo gate strutturali; non letture raw",
                        "Jaccard=alert comuni/unione alert; soglia propria per seed; non verita di guasto",
                    ],
                },
            }
        )
    for row in datasets["heads"]:
        row["alert_display"] = f"{row['alert_share']:.2%}"
        row["core_display"] = f"{row['outside_core_share']:.2%}"
        row["sig1_display"] = f"{row['median_sig1_z']:+.2f}"
        row["votes_display"] = f"{row['unanimous_seed_alert_share']:.2%}"
    for row in datasets["cohorts"]:
        row["alert_display"] = f"{row['alert_share']:.2%}"
    for row in datasets["coverage"]:
        row["share_display"] = f"{row['share']:.2%}"
    for row in datasets["seeds"]:
        row["jaccard_display"] = f"{row['jaccard']:.2%}"
        row["agreement_display"] = f"{row['agreement']:.2%}"
    datasets["head_chart"] = datasets["heads"][:8]
    labels = {"FLAG0_CLEAN": "FLAG0 pulito", "FLAG1_MIXED_HEAD_OK": "Miste FLAG0/FLAG1, testina OK"}
    for row in datasets["daily"]:
        row["cohort_label"] = labels[row["cohort"]]
    for name in ("daily", "curves"):
        for row in datasets[name]:
            row["day"] = datetime.strptime(row["day"], "%Y%m%d").strftime("%Y-%m-%d")
    for row in datasets["contrasts"]:
        row["delta_peer"] = row["future_peer_residual_median"] - row["cal_peer_residual_median"]
    for row in datasets["patterns"]:
        row["share_display"] = f"{row['share']:.2%}"
        row["core_display"] = f"{row['median_core_share']:.2%}"
    # Independent reconciliation of the largest claims before the visible handoff.
    assert sum(x["rows"] for x in datasets["cohorts"]) == result["rows"]
    assert sum(x["alerts"] for x in datasets["heads"]) == result["clean_alerts"]
    assert sum(x["rows"] for x in datasets["heads"]) == result["clean_rows"]
    assert sum(x["rows"] for x in datasets["coverage"]) == result["prepared_window_rows"]
    head_count = sum(x["alert_share"] > 0.1 for x in datasets["heads"])
    sig1_share = next(
        x["error_share"] for x in datasets["contributions"] if x["feature"] == "Signal1"
    )
    lo, hi = (
        min(x["jaccard"] for x in datasets["seeds"]),
        max(x["jaccard"] for x in datasets["seeds"]),
    )
    blocks = []

    def md(identifier, heading, body, source=None):
        block = {"id": identifier, "type": "markdown", "body": heading + "\n\n" + body}
        if source:
            block["sourceId"] = source
        blocks.append(block)

    md("title", "# " + TITLE, "")
    md(
        "summary",
        "## Sintesi tecnica",
        f"La valutazione del futuro proprio comprende {result['clean_rows']:,} finestre FLAG0 pulite, 36 testine e 19 date produttive. La soglia da 200 segnala il {result['clean_alert_share']:.2%}: non è accuracy né un tasso di guasto. H11, H29 e H03 restano i casi principali, ma {head_count}/36 testine superano il 10% di alert. La rete non viene promossa.",
    )
    md(
        "definitions",
        "## Valutiamo tutto il futuro qualificato, non soltanto il fascio centrale",
        "Rete masked B600 addestrata senza M4, riferimento locale R600 e soglia CAL200 restano fissi. L'osservazione va dal primo endpoint successivo alla calibrazione al 25 febbraio 2025; i dati sono retrospettivi già esplorati. Finestre di 60 secondi ogni 10 secondi: il numero di finestre non è il numero di episodi indipendenti. La copertura riguarda endpoint esposti dopo i gate strutturali, non tutte le letture grezze.",
    )
    md(
        "cohorts_note",
        "## FLAG0 e finestre con FLAG1 non sono la stessa popolazione",
        "La tabella distingue FLAG0 pulito, finestre miste con testina OK, finestre soltanto FLAG1 con testina OK e altri score preesistenti non puliti. Questi ultimi sono conservati per audit, non usati come controlli sani o nuova challenge sugli status di errore. L'FLAG1 puro ha soltanto 127 finestre: una percentuale su questo supporto è debole.",
        "cohorts",
    )
    blocks.append({"id": "cohorts_table", "type": "table", "tableId": "cohorts_table"})
    md(
        "daily_note",
        "## La quota di alert cambia tra giorni e contesti",
        "Le linee mostrano gli alert divisi per tutte le finestre della rispettiva coorte in ciascuna data. Le finestre miste non sono errori certificati della testina e non vanno sommate a FLAG0 per giudicare la taratura. Il primo e l'ultimo giorno possono essere parziali; la tabella sorgente conserva i denominatori.",
        "daily",
    )
    blocks.append({"id": "daily_plot", "type": "chart", "chartId": "daily_plot"})
    md(
        "heads_note",
        "## H11, H29 e H03 spiccano, ma non esauriscono le segnalazioni",
        f"Il grafico mostra le otto testine più segnalate e la tabella tutte le36. {head_count} superano il 10% sul proprio FLAG0. Un'alta quota può essere scostamento reale, riferimento poco rappresentativo o scala troppo stretta: va verificata sui dati e con PLANT, non convertita in diagnosi.",
        "heads",
    )
    blocks.extend(
        [
            {"id": "heads_plot", "type": "chart", "chartId": "heads_plot"},
            {"id": "heads_table", "type": "table", "tableId": "heads_table"},
        ]
    )
    md(
        "raw_note",
        "## Il grezzo mostra differenze che lo score da solo non spiega",
        "Le curve sono mediane giornaliere delle mediane nelle finestre, non singole letture o picchi. H11, H03 e H29 sono fissate dalle prove precedenti; la mediana delle altre33 è soltanto contesto. Le unità fisiche di S1 non sono qui certificate. Nei dati di supporto sono conservati anche residuo peer e componente comune.",
        "curves",
    )
    blocks.append({"id": "raw_plot", "type": "chart", "chartId": "raw_plot"})
    md(
        "z_note",
        "## Dopo il confronto peer alcune testine rimangono lontane dal riferimento",
        "La normalizzazione sottrae il peer della stessa macchina, poi centro e scala locali congelati. Segni e grandezze z vanno letti rispetto a quel riferimento, non come direzione assoluta di S1. La tabella confronta mediana nel prefisso centrale di calibrazione e nel futuro: il prefisso è selezionato e non certifica salute.",
        "curves",
    )
    blocks.extend(
        [
            {"id": "z_plot", "type": "chart", "chartId": "z_plot"},
            {"id": "contrast_table", "type": "table", "tableId": "contrast_table"},
        ]
    )
    md(
        "feature_note",
        "## S1 concentra l'errore di ricostruzione",
        f"Negli alert FLAG0 S1 pesa il {sig1_share:.1%} della somma degli errori quadratici delle quattro feature. È una decomposizione dello score, non la percentuale di alert causati dalla S1 e non una causa meccanica. I pochi score grandi possono pesare molto nella somma.",
        "contributions",
    )
    blocks.append({"id": "feature_plot", "type": "chart", "chartId": "feature_plot"})
    md(
        "input_note",
        "## Gli alert non coincidono soltanto con l'uscita dal core",
        "La tabella2x2 separa il superamento della soglia neurale dall'uscita dal core di input ±3,5. Un alert all'interno del core può riflettere combinazioni di feature insolite; non prova né un errore del modello né un guasto. Nessuna di queste righe viene rimossa dal futuro.",
        "core",
    )
    blocks.append({"id": "core_table", "type": "table", "tableId": "core_table"})
    md(
        "seed_note",
        "## Le decisioni dei seed non coincidono completamente",
        f"Il Jaccard degli alert a soglia propria varia dal {lo:.1%} al {hi:.1%}. L'accordo totale comprende molti non-alert e non basta a dimostrare robustezza. Non scegliamo un seed vincente né cambiamo la soglia dopo questi risultati.",
        "seeds",
    )
    blocks.append({"id": "seed_table", "type": "table", "tableId": "seed_table"})
    md(
        "coverage_note",
        "## Warmup e confini restano non valutabili, non normali",
        f"Sono scoreable e ammessi {result['window_score_coverage']:.2%} degli endpoint preparati. Le esclusioni sono mostrate per motivo. Le 276 righe di segmenti ambigui corrispondono a138 endpoint non valutabili: il doppio grano è auditato separatamente. La continuazione tecnica corregge soltanto quel conteggio; score e soglia sono intatti.",
        "coverage",
    )
    blocks.append({"id": "coverage_table", "type": "table", "tableId": "coverage_table"})
    md(
        "group_note",
        "## Il movimento del gruppo va distinto dalle singole testine",
        "La distribuzione conta istanti FLAG0 con almeno18 testine osservate e classifica la quota sopra soglia. Le classi sono descrittive, non un consenso di guasto; gli istanti sovrapposti non danno durate indipendenti. La soglia non si adatta automaticamente quando aumentano gli alert.",
        "patterns",
    )
    blocks.append({"id": "patterns_table", "type": "table", "tableId": "patterns_table"})
    md(
        "model",
        "## Metodo e limiti della prova",
        "Dense masked CORE4 4–8–2–8–4 con LayerNorm nascosta, tre seed42/2026/7 e feature token mascherato in training. Rete comune, parametri locali M4; peer corregge il movimento comune, non è un fit esplicito per recipe_id. Soglia robusta sul log-score del core CAL200. Nessun nuovo training o ricalibrazione. M4 non ha addestrato la rete, ma questa è una valutazione retrospettiva, non un blind temporale o una simulazione causale di deployment nel febbraio2025. Mancano etichette di guasto indipendenti.",
    )
    md(
        "next",
        "## Prossimo passo: verificare riferimento e casi con PLANT",
        "Confrontare H11/H03/H29 e le testine del gruppo con manutenzioni, ricette e settaggi effettivi. Chiarire se gli offset erano presenti nel riferimento e quanto pesano scale locali strette. Solo dopo questa diagnosi valutare un adattamento selettivo per movimento comune. Rimangono aperti la robustezza su altre macchine escluse e la possibilità di recuperare warmup con un canale distinto. Nessun documento della tesi viene aggiornato.",
    )
    chart_defs = [
        (
            "daily_plot",
            "Quota giornaliera di alert per coorte",
            "daily",
            "daily",
            "line",
            "day",
            "alert_share",
            "cohort_label",
            "percent",
        ),
        (
            "heads_plot",
            "M4: otto testine più segnalate su FLAG0",
            "head_chart",
            "heads",
            "bar",
            "head",
            "alert_share",
            None,
            "percent",
        ),
        (
            "raw_plot",
            "S1 grezza aggregata: mediane giornaliere",
            "curves",
            "curves",
            "line",
            "day",
            "raw_sig1",
            "series",
            None,
        ),
        (
            "z_plot",
            "S1 normalizzata: mediane giornaliere",
            "curves",
            "curves",
            "line",
            "day",
            "sig1_z",
            "series",
            None,
        ),
        (
            "feature_plot",
            "Contributi allo score negli alert FLAG0",
            "contributions",
            "contributions",
            "bar",
            "feature",
            "error_share",
            None,
            "percent",
        ),
    ]
    charts = []
    for identifier, title, ds, src, kind, x, y, color, fmt in chart_defs:
        chart = {
            "id": identifier,
            "title": title,
            "dataset": ds,
            "sourceId": src,
            "type": kind,
            "layout": "full",
            "palette": {"kind": "identity", "name": "blue"},
            "encodings": {"x": {"field": x}, "y": {"field": y}},
            "description": "Futuro proprio post-CAL200 fino al 25 febbraio2025; finestre60s sovrapposte. Non detection accuracy.",
            "showDescription": True,
        }
        if color:
            chart["encodings"]["color"] = {"field": color}
        if fmt:
            chart["valueFormat"] = fmt
        charts.append(chart)
    definitions = [
        (
            "cohorts_table",
            "Coorti della valutazione",
            "cohorts",
            "rows",
            "desc",
            [
                ("cohort", "Coorte"),
                ("rows", "Finestre"),
                ("alerts", "Alert"),
                ("alert_display", "Quota"),
            ],
        ),
        (
            "heads_table",
            "Tutte le36 testine FLAG0",
            "heads",
            "alerts",
            "desc",
            [
                ("head", "Testina"),
                ("rows", "Finestre"),
                ("alerts", "Alert"),
                ("alert_display", "Quota"),
                ("sig1_display", "S1 z"),
                ("votes_display", "Alert unanimi seed"),
            ],
        ),
        (
            "contrast_table",
            "S1: calibrazione centrale e futuro",
            "contrasts",
            "head",
            "asc",
            [
                ("head", "Testina"),
                ("cal_rows", "Cal righe"),
                ("cal_z_median", "Cal z"),
                ("future_z_median", "Futuro z"),
                ("delta_peer", "Delta residuo peer"),
                ("reference_scale", "Scala congelata"),
            ],
        ),
        (
            "core_table",
            "Incrocio fra alert AE e core input",
            "core",
            "rows",
            "desc",
            [("alert", "Alert AE"), ("outside_core", "Fuori core"), ("rows", "Finestre FLAG0")],
        ),
        (
            "seed_table",
            "Accordo delle decisioni fra seed",
            "seeds",
            "both",
            "desc",
            [
                ("seed_a", "Seed A"),
                ("seed_b", "Seed B"),
                ("both", "Alert comuni"),
                ("union", "Unione alert"),
                ("jaccard_display", "Jaccard"),
                ("agreement_display", "Accordo totale"),
            ],
        ),
        (
            "coverage_table",
            "Copertura degli endpoint esposti",
            "coverage",
            "rows",
            "desc",
            [
                ("reason", "Motivo"),
                ("scoring_eligible", "Scoring ammesso"),
                ("rows", "Endpoint"),
                ("share_display", "Quota"),
            ],
        ),
        (
            "patterns_table",
            "Quota di testine segnalate nello stesso istante",
            "patterns",
            "instants",
            "desc",
            [
                ("pattern", "Classe descrittiva"),
                ("instants", "Istanti"),
                ("share_display", "Quota"),
                ("core_display", "Mediana nel core"),
            ],
        ),
    ]
    tables = [
        {
            "id": i,
            "title": title,
            "dataset": ds,
            "sourceId": ds,
            "defaultSort": {"field": sort, "direction": direction},
            "columns": [{"field": field, "label": label} for field, label in cols],
        }
        for i, title, ds, sort, direction, cols in definitions
    ]
    payload = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": TITLE,
            "blocks": blocks,
            "charts": charts,
            "tables": tables,
            "sources": sources,
        },
        "snapshot": {"version": 1, "status": "ready", "datasets": datasets},
        "sources": sources,
    }
    (OUT / "artifact.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT / "source_notes.json").write_text(
        json.dumps(
            {
                "audience": "technical",
                "delivery": "mcp-app",
                "structure": "Title; summary; definitions before findings; cohort/head/feature findings; model; uncertainty; next/open questions.",
                "chart_map": chart_defs,
                "raw_curve_limit": "Daily medians of aggregated windows; not raw per-reading peaks.",
                "no_notebook": "Repository code-first invariant; frozen Python and actual SQL are reproducible source of truth.",
                "no_new_eventization": True,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "artifact": str(OUT / "artifact.json"),
                "charts": len(charts),
                "tables": len(tables),
                "datasets": {k: len(v) for k, v in datasets.items()},
            }
        )
    )


if __name__ == "__main__":
    build()
