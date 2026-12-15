"""Canonical technical MCP report from closed, frozen evaluation. No HTML twin."""

# ruff: noqa: E501 -- full narrative paragraphs and preserved runnable SQL.

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import duckdb

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p / "README.md").exists())
RUN = "backend/data/derived/heldout_machine/AD_PLANT_SHARED_EVALUATION_FLAG0_FLAG1_20261007_V1/continued"
TITLE = "Rete comune: test FLAG0 e FLAG1 con e senza Standby"


def build():
    validation = json.loads((ROOT / RUN / "VALIDATION.json").read_text())
    assert validation["status"] == "PASS_TECHNICAL_SHARE_WITH_CAVEATS"
    policies = json.loads((ROOT / RUN / "POLICIES.json").read_text())
    con = duckdb.connect()
    queries = json.loads((ROOT / RUN / "QUERIES.json").read_text())
    counts = f"read_parquet('{RUN}/status_counts.parquet')"
    daily = f"read_csv_auto('{RUN}/daily_flag0_heads.csv')"
    con.execute(f"CREATE VIEW counts AS SELECT * FROM {counts}")
    con.execute(f"CREATE VIEW daily AS SELECT * FROM {daily}")
    con.execute(
        "CREATE VIEW modecounts AS SELECT *, 'WITH_STANDBY' AS \"mode\" FROM counts "
        "UNION ALL SELECT *, 'WITHOUT_STANDBY' AS \"mode\" FROM counts WHERE status_norm<>2"
    )
    queries.update(
        {
            "splits": f"SELECT * FROM read_csv_auto('{RUN}/splits.csv') ORDER BY machine",
            "coverage": "SELECT machine, flag, sum(readings) eligible, sum(scored) scored, sum(decidable) decidable, sum(scored)::DOUBLE/nullif(sum(readings),0) score_coverage, sum(decidable)::DOUBLE/nullif(sum(readings),0) decision_coverage FROM counts GROUP BY machine,flag ORDER BY machine,flag",
            "standby": "SELECT machine, sum(readings) flag1_eligible, sum(CASE WHEN status_norm=2 THEN readings ELSE 0 END) standby, standby::DOUBLE/nullif(flag1_eligible,0) standby_share, sum(CASE WHEN status_norm>0 AND status_norm<>2 THEN readings ELSE 0 END) other_error FROM counts WHERE flag='FLAG1' GROUP BY machine ORDER BY machine",
            "daily_flag0": 'SELECT machine, day::VARCHAR AS "day", sum(rows) windows, sum(decidable) decidable, sum(alerts) alerts, sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share, row_number() OVER (PARTITION BY machine ORDER BY day) observed_day FROM daily GROUP BY machine,day ORDER BY machine,day',
            "buckets": f"SELECT machine, mode, count(*) buckets, count(score) scored, count(alert) decidable, sum(alert::INT) alerts, sum(positive::INT) positive_buckets, sum(CASE WHEN positive AND alert IS NOT NULL THEN 1 ELSE 0 END) positive_decidable, sum(CASE WHEN positive AND alert THEN 1 ELSE 0 END) positive_alerts, positive_alerts::DOUBLE/nullif(positive_decidable,0) positive_alert_share FROM read_parquet('{RUN}/flag1_buckets.parquet') GROUP BY machine,mode ORDER BY machine,mode",
            "raw_audit": f"SELECT machine, count(*) head_days, sum(raw_flag0) raw_flag0, sum(raw_flag1) raw_flag1, sum(ELIGIBLE) eligible, sum(ALL_HEADS_STANDBY) all_head_standby, sum(INCOMPLETE_HEAD_STATUS) incomplete_status, count(*) FILTER (WHERE schema='MISSING_FILE') missing_head_days FROM read_csv_auto('{RUN}/raw_audit.csv') GROUP BY machine ORDER BY machine",
            "window_coverage": f"SELECT machine, reason, sum(endpoints) endpoints FROM read_csv_auto('{RUN}/window_coverage.csv') GROUP BY machine,reason ORDER BY machine,endpoints DESC",
        }
    )
    audit_source = f"read_csv_auto('{RUN}/raw_audit.csv')"
    audit_columns = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {audit_source}").fetchall()}
    for field in ("ELIGIBLE", "ALL_HEADS_STANDBY", "INCOMPLETE_HEAD_STATUS"):
        if field not in audit_columns:
            queries["raw_audit"] = queries["raw_audit"].replace(f"sum({field})", "0::BIGINT")
    datasets, sources = {}, []
    definitions = [
        "FLAG0 window rate = alerts / decidable complete clean FLAG0 head-windows, never trimmed by future core",
        "FLAG1 reading = each structurally eligible original head reading assigned once to its following 10s endpoint, score based on preceding 60s",
        "Standby = local status AND -2 equals2; without mode removes only those readings from counts, not inputs or other heads",
        "FLAG1 positive rate = alerts on included status>0 readings / decidable included status>0 readings; not fault recall",
        "Score coverage = scored eligible readings / eligible readings; decision coverage additionally requires a valid machine threshold",
        "M3 CAL200 threshold N/D with only90 qualified instants; scores retained and alerts not set to zero",
        "Overlapping windows and controller statuses do not constitute independent events or mechanical ground truth",
    ]
    for name, sql in queries.items():
        sql = re.sub(r'(?<!["\w])mode(?!["\w])', '"mode"', sql)
        frame = con.execute(sql).df()
        datasets[name] = json.loads(frame.to_json(orient="records", double_precision=12))
        tables = [RUN + "/status_counts.parquet"]
        if name in ("flag0_summary", "flag0_heads", "daily_flag0"):
            tables = [RUN + "/daily_flag0_heads.csv"]
        elif name in ("splits", "raw_audit", "window_coverage"):
            tables = [RUN + "/" + name + ".csv"]
            if name == "splits":
                tables.append(RUN + "/POLICIES.json")
        elif name == "buckets":
            tables = [RUN + "/flag1_buckets.parquet"]
        sources.append(
            {
                "id": name,
                "label": "Valutazione congelata — " + name,
                "path": RUN + "/VALIDATION.json",
                "query": {
                    "engine": "DuckDB " + duckdb.__version__,
                    "language": "SQL",
                    "sql": sql,
                    "executed_at": datetime.now(UTC).isoformat(),
                    "tables_used": tables,
                    "description": "Actual DuckDB aggregation of audited frozen counts. Views counts/daily/modecounts are defined in build_report.py from the listed derived files; evaluate.py preserves raw alignment, scores, local thresholds and exclusions.",
                    "filters": [
                        "Fixed reserved per-machine test periods; no neural fit, early-stopping or calibration data in test",
                        "M0/M1/M2/M3/M5 trained together; M4 held out; M6 out of scope",
                        "All-head Standby and incomplete statuses excluded in both modes and separately audited",
                    ],
                    "metric_definitions": definitions,
                },
            }
        )

    def pct(value):
        return "N/D" if value is None else f"{value:.2%}"

    for _name, rows in datasets.items():
        for r in rows:
            for field in (
                "alert_share",
                "score_coverage",
                "decision_coverage",
                "positive_alert_share",
                "ok_alert_share",
                "standby_share",
            ):
                if field in r:
                    r[field + "_display"] = pct(r[field])
            if "mode" in r:
                r["mode_label"] = "Con Standby" if r["mode"] == "WITH_STANDBY" else "Senza Standby"
    for r in datasets["splits"]:
        r["fit_period"] = (
            f"{datetime.strptime(str(r['fit_start']), '%Y%m%d'):%d/%m/%Y} – {datetime.strptime(str(r['fit_end']), '%Y%m%d'):%d/%m/%Y}"
        )
        r["test_period"] = (
            f"{datetime.strptime(str(r['evaluation_start']), '%Y%m%d'):%d/%m/%Y} – {datetime.strptime(str(r['evaluation_end']), '%Y%m%d'):%d/%m/%Y}"
        )
        r["cal_instants"] = policies[r["machine"]]["instants"]
        r["cal_status"] = policies[r["machine"]]["status"]
    datasets["flag0_chart"] = [r for r in datasets["flag0_summary"] if r["alert_share"] is not None]
    datasets["flag1_positive_chart"] = [
        r for r in datasets["flag1_modes"] if r["positive_alert_share"] is not None
    ]
    datasets["flag1_ok_chart"] = [
        r
        for r in datasets["flag1_modes"]
        if r["mode"] == "WITH_STANDBY" and r["ok_alert_share"] is not None
    ]
    datasets["flag1_coverage_chart"] = datasets["flag1_modes"]
    datasets["daily_chart"] = [r for r in datasets["daily_flag0"] if r["alert_share"] is not None]
    nd = [m for m, p in policies.items() if p["status"] != "AVAILABLE"]
    overall = int(sum(r["windows"] for r in datasets["flag0_summary"]))

    def machine_rates(name, value):
        return "; ".join(f"{r['machine']} {pct(r[value])}" for r in datasets[name] if value in r)

    blocks = []

    def md(i, h, body, source=None):
        b = {"id": i, "type": "markdown", "body": h + "\n\n" + body}
        if source:
            b["sourceId"] = source
        blocks.append(b)

    def chart(i):
        blocks.append({"id": i, "type": "chart", "chartId": i})

    def table(i):
        blocks.append({"id": i, "type": "table", "tableId": i})

    md("title", "# " + TITLE, "")
    md(
        "summary",
        "## Sintesi tecnica",
        f"Ci sono dati riservati al test per tutte le sei macchine. La stessa rete comune, addestrata su cinque macchine ed esclusa M4, è stata applicata senza refit. Sono conservate {overall:,} finestre FLAG0 pulite. Le soglie CAL200 sono disponibili su cinque macchine; {', '.join(nd)} resta con score ma senza decisione. Il confronto FLAG1 mantiene identici gli score e rimuove solo i conteggi locali Standby nella seconda lettura. Non promuoviamo il modello e non interpretiamo gli status come guasti certificati.",
    )
    md(
        "scope",
        "## Test su dati successivi, non sulle finestre usate per apprendere",
        "Il test usa soltanto i periodi separati indicati nella tabella. Training dei pesi, normalizzazione locale, early stopping e calibrazione sono precedenti. Le finestre di 60 secondi avanzano ogni 10 secondi e non sono episodi indipendenti. I periodi erano già esplorati: questo è un test retrospettivo, non un blind temporale. M6 resta esclusa. La coda di M2 contiene file mancanti, rendicontati senza imputazione.",
    )
    table("splits_table")
    md(
        "model",
        "## Un solo ensemble, con riferimenti e soglie locali",
        "Dense masked autoencoder CORE4 4–8–2–8–4, LayerNorm nascosta, tre seed 42/2026/7, target pulito con una feature mascherata in training. Le quattro feature sono segnale 1, Signal2, Signal3 e Signal4. La normalizzazione peer usa solo altre testine ammesse della stessa macchina, poi centri e scale congelati. Non è un fit esplicito per recipe_id. Nessun nuovo training: M4 continua a essere esclusa dai pesi. Il budget B600 è un massimo per donor, non un numero di giorni e non include il costo di stima del riferimento.",
    )
    md(
        "cal_limit",
        "## M3 non raggiunge 200 istanti di calibrazione",
        "M3 ha 90 istanti qualificati nel periodo separato: gli score sono stati calcolati, ma non gli alert. N/D non significa zero problemi. M2 aveva solo 374 istanti neurali e M3 68, rispetto al massimo 600: il training comune resta finito, con supporti donor diversi. Non aggiungiamo dati di test né sintetici per completare la soglia. La questione di una calibrazione più breve su M3 rimane una prova distinta da autorizzare.",
    )
    md(
        "flag0",
        "## Gli alert FLAG0 sono molto diversi tra macchine",
        machine_rates("flag0_summary", "alert_share")
        + ". Il grafico conta superamenti della soglia locale sul futuro FLAG0 pulito, inclusi gli input fuori dal core. Una quota alta può dipendere da cambiamenti effettivi, riferimento o scala, non dimostra da sola un guasto o il fallimento della rete. M3 è omessa dal grafico e resta N/D nella tabella.",
        "flag0_summary",
    )
    chart("flag0_plot")
    table("flag0_table")
    md(
        "daily",
        "## La quota giornaliera serve a distinguere ricorrenza e periodi isolati",
        "L’asse orizzontale è il numero del giorno osservato di test per macchina, non una data condivisa fra macchine. Ogni punto conserva data, finestre e alert nella sorgente. Giorni senza finestre non diventano zero e la curva non dimostra continuità attraverso stop. Serve a vedere se il carico di alert è localizzato o persistente, senza selezionare una nuova soglia sul test.",
        "daily_flag0",
    )
    chart("daily_plot")
    md(
        "heads",
        "## La singola testina resta l’unità primaria",
        "La tabella contiene tutte le testine con FLAG0 scoreable, non soltanto le più segnalate. Le quote sono calcolate sui rispettivi denominatori e non sui valori medi della macchina. Nessuna testina fuori dal fascio viene tolta dal test; M3 conserva il conteggio delle finestre e N/D per gli alert.",
        "flag0_heads",
    )
    table("heads_table")
    md(
        "flag1_definition",
        "## Su FLAG1 confrontiamo gli stessi score, non due modelli",
        "Ogni lettura FLAG1 strutturalmente ammessa è collegata una sola volta allo score della sua testina nel bucket successivo di 10 secondi. “Con Standby” include status normalizzato 2; “senza Standby” elimina soltanto quella lettura dai conteggi. Se H17 è Standby e H18 è OK, H18 rimane. Se nello stesso bucket H17 ha anche un altro status, le letture di quell’altro status restano. Il Standby su tutte le testine resta escluso in entrambe le versioni. I segnali e gli score non vengono ricalcolati togliendo il Standby.",
    )
    md(
        "flag1_positive",
        "## Rimuovere Standby cambia la composizione degli status nonzero",
        "Le barre mostrano la quota di alert sulle letture con status nonzero effettivamente decidibili, con e senza Standby. I denominatori cambiano: la differenza non è un miglioramento di accuracy. Un N/D o l’assenza di status nonzero residui non è una barra zero. Sono status controller descrittivi e lo score guarda la finestra che contiene la lettura, non prevede il guasto in anticipo.",
        "flag1_modes",
    )
    chart("flag1_positive_plot")
    table("flag1_table")
    nonload_support = "; ".join(
        f"{r['machine']}: {int(r['positive_decidable']):,} letture decidibili"
        for r in datasets["flag1_modes"]
        if r["mode"] == "WITHOUT_STANDBY"
    )
    md(
        "flag1_support",
        "## Senza Standby il supporto degli altri errori è spesso minimo",
        nonload_support
        + ". Su M1 non rimangono status nonzero; su M2 c’è una sola lettura decidibile. Queste percentuali non consentono di stimare affidabilmente la capacità di rilevare problemi. Su M3 il denominatore decidibile è zero perché manca la soglia, non perché manchino letture o status nonzero. Le letture ripetute sono inoltre dipendenti: la tabella a bucket più sotto controlla questa granularità.",
        "flag1_modes",
    )
    md(
        "flag1_ok",
        "## Le testine OK negli FLAG1 restano un controllo distinto",
        "Il grafico mostra gli alert sulle letture della testina con status normalizzato zero quando la macchina è FLAG1. Questi conteggi sono identici nelle due versioni: la rimozione del Standby locale non elimina le altre testine o riclassifica gli OK. Un valore alto rende necessaria una verifica del contesto e della selettività, non certifica che gli OK siano sani.",
        "flag1_modes",
    )
    chart("flag1_ok_plot")
    md(
        "standby",
        "## Il peso di Standby aiuta a leggere il confronto",
        "La quota è calcolata sulle letture FLAG1 locali già passate attraverso i gate strutturali. Non comprende gli intervalli all-head Standby e non è la quota sul raw totale. Se Standby domina una macchina, la versione senza può avere un supporto molto più piccolo o nessun errore residuo: va letto insieme alla tabella degli status.",
        "standby",
    )
    chart("standby_plot")
    table("status_table")
    md(
        "coverage",
        "## Copertura e decisione non sono la stessa cosa",
        "La copertura FLAG1 misura quante letture ammesse hanno uno score, comprese quelle con status nonzero. Le due modalità cambiano il denominatore, non gli score. Il denominatore non comprende gli esclusi strutturali, riportati separatamente. Su M3 uno score finito non produce una decisione finché manca la soglia. Warmup, pochi peer, confini e riferimenti degeneri restano N/D: non sono normali e non spariscono dai conteggi.",
        "flag1_modes",
    )
    chart("coverage_plot")
    table("coverage_table")
    md(
        "raw",
        "## Gli esclusi strutturali e i file mancanti sono auditati",
        "La tabella separa esposizione raw, letture ammesse, all-head Standby, status incompleti e file mancanti. I missing sono assenze nell’archivio congelato, non finestre eliminate dal modello. Nessun raw viene cancellato. Gli status presenti nei dati e il contesto globale provengono da fonti distinte con join esplicito; non è usato forward fill fra bucket.",
        "raw_audit",
    )
    table("audit_table")
    md(
        "buckets",
        "## Il conteggio a bucket controlla il peso delle letture ripetute",
        "Questa tabella attribuisce uno score a una sola unità testina–bucket con letture FLAG1. Il bucket è positivo se almeno una lettura inclusa ha status nonzero. Le modalità possono avere supporti diversi quando tutte le letture locali sono Standby. È una sensitivity di granularità, non una trasformazione in eventi persistenti o una label indipendente di guasto.",
        "buckets",
    )
    table("bucket_table")
    md(
        "validation",
        "## Integrità tecnica verificata, validazione industriale ancora aperta",
        "Hash di input, checkpoint, codice e documenti protetti verificati. I conteggi raw FLAG0/FLAG1 sono riconciliati con le finestre cache; soglie riprodotte indipendentemente; chiavi, score e decisioni controllati. Su M4 gli score della popolazione precedente sono riconciliati e la soglia resta quella originale. La nuova challenge aggiunge soltanto target FLAG1 non-OK prima fuori dal mask, senza farli diventare provider o dati di fit. Due continuazioni tecniche separate ripristinano lo schema delle giornate prive di score e correggono il quoting dell’identificatore SQL mode: codice originale, errori e score parziali sono conservati, nessuna formula o policy ritoccata. Nove test sintetici passano. Non abbiamo label indipendenti di guasto e le finestre sono dipendenti; quindi non scegliamo un vincitore e non facciamo una classifica di accuracy.",
    )
    md(
        "next",
        "## Prima approfondire i casi, poi decidere eventuali adattamenti",
        "Usare le testine e i giorni con alert per confrontare grezzo, residuo peer, scale congelate e storico di settaggi/manutenzioni PLANT. Separare scostamento locale e movimento del gruppo prima di ipotizzare una ricalibrazione. Restano aperte la soglia breve per M3, la rappresentatività dei riferimenti e la distinzione degli status Standby. Il confronto non prova che le sei macchine possano condividere una soglia unica. I documenti della tesi non sono stati aggiornati.",
    )
    chart_defs = [
        (
            "flag0_plot",
            "Alert sulle finestre FLAG0 pulite",
            "flag0_chart",
            "flag0_summary",
            "bar",
            "machine",
            "alert_share",
            None,
        ),
        (
            "daily_plot",
            "Quota FLAG0 per giorno osservato di test",
            "daily_chart",
            "daily_flag0",
            "line",
            "observed_day",
            "alert_share",
            "machine",
        ),
        (
            "flag1_positive_plot",
            "Alert sugli status nonzero FLAG1",
            "flag1_positive_chart",
            "flag1_modes",
            "bar",
            "machine",
            "positive_alert_share",
            "mode_label",
        ),
        (
            "flag1_ok_plot",
            "Alert sugli status OK della testina in FLAG1",
            "flag1_ok_chart",
            "flag1_modes",
            "bar",
            "machine",
            "ok_alert_share",
            None,
        ),
        (
            "standby_plot",
            "Standby sulle letture FLAG1 ammesse",
            "standby",
            "standby",
            "bar",
            "machine",
            "standby_share",
            None,
        ),
        (
            "coverage_plot",
            "Copertura degli score sulle letture FLAG1 ammesse",
            "flag1_coverage_chart",
            "flag1_modes",
            "bar",
            "machine",
            "score_coverage",
            "mode_label",
        ),
    ]
    charts = []
    for i, title, ds, source, kind, x, y, color in chart_defs:
        c = {
            "id": i,
            "title": title,
            "dataset": ds,
            "sourceId": source,
            "type": kind,
            "layout": "full",
            "palette": {"kind": "identity", "name": "blue"},
            "encodings": {"x": {"field": x}, "y": {"field": y}},
            "valueFormat": "percent",
            "description": "Periodi test riservati per macchina; nessun nuovo fit. Quote descrittive, non tassi di guasto. N/D non reso come zero.",
            "showDescription": True,
        }
        if color:
            c["encodings"]["color"] = {"field": color}
        charts.append(c)
    table_defs = [
        (
            "splits_table",
            "Training e test separati per macchina",
            "splits",
            "machine",
            "asc",
            [
                ("machine", "Macchina"),
                ("fit_period", "Riferimento fit"),
                ("test_period", "Periodo test"),
                ("neural_training_instants", "Istanti rete"),
                ("cal_instants", "Istanti CAL"),
                ("heldout_from_network", "Esclusa dai pesi"),
            ],
        ),
        (
            "flag0_table",
            "Finestre FLAG0 del test",
            "flag0_summary",
            "machine",
            "asc",
            [
                ("machine", "Macchina"),
                ("dates", "Date osservate"),
                ("heads", "Testine"),
                ("windows", "Finestre"),
                ("decidable", "Decidibili"),
                ("alerts", "Alert"),
                ("alert_share_display", "Quota"),
            ],
        ),
        (
            "heads_table",
            "Testine FLAG0, senza eliminazione futura degli estremi",
            "flag0_heads",
            "alerts",
            "desc",
            [
                ("machine", "Macchina"),
                ("head", "Testina"),
                ("windows", "Finestre"),
                ("decidable", "Decidibili"),
                ("alerts", "Alert"),
                ("alert_share_display", "Quota"),
            ],
        ),
        (
            "flag1_table",
            "Letture FLAG1: confronto con/senza Standby",
            "flag1_modes",
            "machine",
            "asc",
            [
                ("machine", "Macchina"),
                ("mode_label", "Modalità"),
                ("eligible", "Ammesse"),
                ("score_coverage_display", "Copertura score"),
                ("decidable", "Decidibili"),
                ("positive_decidable", "Nonzero decidibili"),
                ("positive_alert_share_display", "Alert nonzero"),
                ("ok_decidable", "OK decidibili"),
                ("ok_alert_share_display", "Alert OK"),
            ],
        ),
        (
            "status_table",
            "Conteggi per status locale e macchina",
            "status_summary",
            "eligible",
            "desc",
            [
                ("machine", "Macchina"),
                ("flag", "Flag"),
                ("status_norm", "Status norm"),
                ("eligible", "Ammesse"),
                ("scored", "Con score"),
                ("decidable", "Decidibili"),
                ("alert_share_display", "Quota alert"),
            ],
        ),
        (
            "coverage_table",
            "Copertura per flag: score e decisione",
            "coverage",
            "machine",
            "asc",
            [
                ("machine", "Macchina"),
                ("flag", "Flag"),
                ("eligible", "Ammesse"),
                ("score_coverage_display", "Con score"),
                ("decision_coverage_display", "Con decisione"),
            ],
        ),
        (
            "audit_table",
            "Audit raw del periodo test",
            "raw_audit",
            "machine",
            "asc",
            [
                ("machine", "Macchina"),
                ("raw_flag0", "Raw FLAG0"),
                ("raw_flag1", "Raw FLAG1"),
                ("eligible", "Ammesse"),
                ("all_head_standby", "All-head Standby"),
                ("incomplete_status", "Status incompleto"),
                ("missing_head_days", "File head/day mancanti"),
            ],
        ),
        (
            "bucket_table",
            "Sensitivity per bucket FLAG1 testina–10 secondi",
            "buckets",
            "machine",
            "asc",
            [
                ("machine", "Macchina"),
                ("mode_label", "Modalità"),
                ("buckets", "Bucket"),
                ("scored", "Con score"),
                ("decidable", "Decidibili"),
                ("positive_decidable", "Nonzero decidibili"),
                ("positive_alert_share_display", "Alert nonzero"),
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
        for i, title, ds, sort, direction, cols in table_defs
    ]
    assert all(len(v) <= 2000 for v in datasets.values())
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
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "artifact.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    (OUT / "source_notes.json").write_text(
        json.dumps(
            {
                "audience": "technical",
                "mode": "mcp-app",
                "question": "Test non-training FLAG0 and FLAG1 local Standby sensitivity with S1 common network",
                "structure": "Title; technical summary; definitions/scope before findings; FLAG0 machine/head; FLAG1/status; coverage; model/validation; next/further questions",
                "chart_map": chart_defs,
                "palette_policy": "single blue root; second meaningful dimension only for modality and machine trajectories; identity labels visible",
                "line_limit": "Day index is observed productive date order, not shared calendar or continuity; individual dates retained in source",
                "source_views": {
                    "counts": counts,
                    "daily": daily,
                    "modecounts": "counts UNION ALL local status<>2",
                },
                "no_notebook": "Repository code-first invariant; frozen runner and actual SQL are source of truth",
                "ND_reason": "M3 CAL200 requires200; only90 available. Scores finite do not make decisions valid.",
                "no_accuracy_ranking": True,
                "no_thesis_changes": True,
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
