"""Technical native report from the closed stable-majority replay."""

# ruff: noqa: E501
import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb

OUT = Path(__file__).resolve().parent
ROOT = next(p for p in OUT.parents if (p / "README.md").exists())
RUN = "backend/data/derived/heldout_machine/AD_PLANT_SHARED_Q99_STABLE_GROUP_20261007_V1/continued"
TITLE = "Gruppo stabile: soglie, testine escluse e dati recuperati"


def build():
    validation = json.loads((ROOT / RUN / "VALIDATION.json").read_text())
    assert validation["status"] == "PASS_TECHNICAL_WITH_CAVEATS"
    freeze = json.loads((ROOT / RUN / "FREEZE.json").read_text())
    con = duckdb.connect()
    queries = {
        "flag0": f"SELECT * FROM read_csv_auto('{RUN}/flag0_summary.csv') WHERE cohort='ORIGINAL_FLAG0_ALL' AND threshold_mode IN ('OLD_RULE','Q99_OWN') ORDER BY machine,variant,threshold_mode",
        "paired": f"SELECT *,baseline_alerts::DOUBLE/nullif(common_scored,0) baseline_rate,group_alerts::DOUBLE/nullif(common_scored,0) group_rate FROM read_csv_auto('{RUN}/paired.csv') ORDER BY machine,variant",
        "coverage": f"SELECT * FROM read_csv_auto('{RUN}/coverage.csv') ORDER BY machine,variant",
        "recovery": f"SELECT c.machine,c.variant,c.recovered_candidates,coalesce(s.scored,0)::BIGINT scored,coalesce(s.decidable,0)::BIGINT decidable,coalesce(s.alerts,0)::BIGINT alerts,s.alert_share FROM read_csv_auto('{RUN}/coverage.csv') c LEFT JOIN read_csv_auto('{RUN}/flag0_summary.csv') s ON c.machine=s.machine AND c.variant=s.variant AND s.cohort='RECOVERED_ACTIVE_OK' AND s.threshold_mode='Q99_OWN' ORDER BY c.machine,c.variant",
        "thresholds": f"SELECT * FROM read_csv_auto('{RUN}/thresholds.csv') ORDER BY machine,variant",
        "flag1": f"SELECT *,alerts::DOUBLE/nullif(decidable,0) alert_share,scored::DOUBLE/nullif(readings,0) score_coverage FROM read_csv_auto('{RUN}/flag1_modes.csv') WHERE threshold_mode='Q99_OWN' ORDER BY machine,variant,\"mode\",population",
        "exclusions": f"SELECT machine,head,min(day)::VARCHAR first_day,max(day)::VARCHAR last_day,count(*) masked_days,bool_or(status_excluded) status_trigger,bool_or(signal_excluded) signal_trigger FROM read_csv_auto('{RUN}/chronic_heads.csv') WHERE trigger=0.5 AND (status_excluded OR signal_excluded) GROUP BY machine,head ORDER BY machine,head",
        "sensitivity": f"SELECT machine,trigger,count(*) FILTER(WHERE status_excluded) status_head_days,count(*) FILTER(WHERE signal_excluded) signal_head_days FROM read_csv_auto('{RUN}/chronic_heads.csv') GROUP BY ALL ORDER BY machine,trigger",
        "top_heads": f"SELECT * FROM read_csv_auto('{RUN}/top_heads.csv') ORDER BY machine,variant,alert_share DESC NULLS LAST",
        "m3_case": f"SELECT m.day::VARCHAR AS \"day\",m.head,m.readings,m.nonok,m.anchors,m.outside,m.nonok::DOUBLE/nullif(m.readings,0) nonok_share,CASE WHEN m.anchors>=50 THEN m.outside::DOUBLE/m.anchors ELSE NULL END outside_share,d.status_excluded,d.signal_excluded FROM read_parquet('{RUN}/days/M3/*_metrics.parquet') m JOIN read_parquet('{RUN}/days/M3/*_decisions.parquet') d ON m.machine=d.machine AND m.day=d.day AND m.head=d.head WHERE m.head='H25' AND d.trigger=0.5 ORDER BY m.day",
        "m3_daily": f"SELECT day::VARCHAR AS \"day\",cohort,sum(windows) windows,sum(scored) scored,sum(decidable) decidable,sum(alerts) alerts,sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share FROM read_csv_auto('{RUN}/flag0_heads_days.csv') WHERE machine='M3' AND variant='STATUS_SIGNAL' AND threshold_mode='Q99_OWN' AND cohort IN ('ORIGINAL_FLAG0_ACTIVE','RECOVERED_ACTIVE_OK') GROUP BY ALL ORDER BY day,cohort",
        "excluded_targets": f"SELECT machine,variant,sum(windows) windows,sum(scored) scored,sum(decidable) decidable,sum(alerts) alerts,sum(alerts)::DOUBLE/nullif(sum(decidable),0) alert_share FROM read_csv_auto('{RUN}/flag0_heads_days.csv') WHERE cohort='EXCLUDED_HEAD_ALL_ON' AND threshold_mode='Q99_OWN' GROUP BY ALL ORDER BY machine,variant",
        "tail": f"SELECT c.machine,c.variant,c.head,c.day::VARCHAR AS \"day\",count(*) tail_rows,max(c.score) maximum_score,t.threshold FROM read_parquet('{RUN}/calibration/*/*/*.parquet',union_by_name=true) c JOIN read_csv_auto('{RUN}/thresholds.csv') t ON c.machine=t.machine AND c.variant=t.variant WHERE t.threshold IS NOT NULL AND c.score>=t.threshold GROUP BY ALL ORDER BY c.machine,c.variant,tail_rows DESC",
        "lost_reasons": f"SELECT b.machine,g.reason,count(*) lost_windows,count(*) FILTER(WHERE b.original_flag0_clean) lost_flag0 FROM read_parquet('{RUN}/scores/*/NONE/*.parquet',union_by_name=true) b JOIN read_parquet('{RUN}/scores/*/STATUS_SIGNAL/*.parquet',union_by_name=true) g USING(machine,head,endpoint) WHERE b.score IS NOT NULL AND g.score IS NULL GROUP BY b.machine,g.reason ORDER BY b.machine,lost_windows DESC",
    }
    datasets, sources = {}, []
    filters = [
        "Reserved retrospective dates in FREEZE.json; no model fit or normalizer fit",
        "Original FLAG0 and recovered FLAG1-derived production are never relabeled or merged",
        "Head masks decided from earlier supported days only; targets remain evaluated",
        "Standby local status2 is removed from WITHOUT_STANDBY counts only",
    ]
    definitions = [
        "Alert share = alerts / finite scored windows or readings with an available machine/variant threshold; ND never zero-rate",
        "Q99 = equal total probability mass per calibration head, not equal mass per machine; >=200 distinct endpoints and >=3 productive days",
        "Fixed comparison uses threshold Q99 NONE in both branches on their common finite-score population, including FLAG0/FLAG1",
        "Recovered = all active heads OK across six preceding 10s buckets, strict active-head majority and all original structural gates",
        "Excluded targets remain separate from calibration and healthy-reference populations",
        "IC95 bootstrap500 by calibration day describes threshold variability, not independent fault-detection performance",
    ]
    for name, sql in queries.items():
        frame = con.execute(sql).df()
        datasets[name] = json.loads(frame.to_json(orient="records", double_precision=12))
        sources.append(
            {
                "id": name,
                "label": "Prova congelata — " + name,
                "path": RUN + "/VALIDATION.json",
                "query": {
                    "sql": sql,
                    "engine": "DuckDB " + duckdb.__version__,
                    "language": "SQL",
                    "description": "Actual aggregation of immutable trial output. Original preprocessing and model are reused by run_trial.py through a separately frozen technical adapter.",
                    "executed_at": datetime.now(UTC).isoformat(),
                    "filters": filters,
                    "metric_definitions": definitions,
                },
            }
        )
    policies = json.loads((ROOT / RUN / "POLICIES.json").read_text())
    for rows in datasets.values():
        for row in rows:
            if "day" in row:
                row["date"] = datetime.strptime(row["day"], "%Y%m%d").strftime("%Y-%m-%d")
            for field in (
                "alert_share",
                "baseline_rate",
                "group_rate",
                "score_coverage",
                "relative_ci_width",
                "seed_cv",
                "nonok_share",
                "outside_share",
            ):
                if field in row:
                    row[field + "_display"] = "N/D" if row[field] is None else f"{row[field]:.2%}"
            if "threshold" in row:
                row["threshold_display"] = (
                    "N/D" if row["threshold"] is None else f"{row['threshold']:.6f}"
                )
                row["ci_display"] = (
                    "N/D"
                    if row.get("ci_low") is None
                    else f"{row['ci_low']:.6f} – {row['ci_high']:.6f}"
                )
    datasets["flag0_chart"] = []
    for row in datasets["flag0"]:
        if row["variant"] == "NONE" and row["alert_share"] is not None:
            datasets["flag0_chart"].append(
                {
                    **row,
                    "rule": "Precedente" if row["threshold_mode"] == "OLD_RULE" else "Q99 nuova",
                }
            )
    datasets["paired_chart"] = []
    for row in datasets["paired"]:
        if row["baseline_rate"] is None:
            continue
        for label, field, numerator in (
            ("Peer originali", "baseline_rate", "baseline_alerts"),
            ("Peer filtrati", "group_rate", "group_alerts"),
        ):
            datasets["paired_chart"].append(
                {
                    **row,
                    "comparison": row["machine"]
                    + " · "
                        + ("S" if row["variant"] == "STATUS" else "S+Z"),
                    "branch": label,
                    "rate": row[field],
                    "alerts": row[numerator],
                }
            )
    datasets["recovery_chart"] = [row for row in datasets["recovery"] if row["variant"] != "NONE"]
    datasets["flag1_chart"] = [
        {**row, "mode_label": "Con Standby" if row["mode"] == "WITH_STANDBY" else "Senza Standby"}
        for row in datasets["flag1"]
        if row["variant"] == "STATUS_SIGNAL"
        and row["population"] == "NONZERO"
        and row["alert_share"] is not None
    ]
    datasets["m3_signal_chart"] = []
    for row in datasets["m3_case"]:
        for label, field in (
            ("Status non-OK", "nonok_share"),
            ("Fuori fascio, se supportato", "outside_share"),
        ):
            if row[field] is not None:
                datasets["m3_signal_chart"].append({**row, "indicator": label, "rate": row[field]})
    datasets["splits"] = [
        {
            "machine": m,
            "fit": " – ".join(
                datetime.strptime(c[k], "%Y%m%d").strftime("%d/%m/%Y")
                for k in ("fit_start", "fit_end")
            ),
            "cal": " – ".join(
                datetime.strptime(c[k], "%Y%m%d").strftime("%d/%m/%Y")
                for k in ("calibration_start", "calibration_end")
            ),
            "test": " – ".join(
                datetime.strptime(c[k], "%Y%m%d").strftime("%d/%m/%Y")
                for k in ("evaluation_start", "evaluation_end")
            ),
            "heldout": m == "M4",
        }
        for m, c in freeze["machines"].items()
    ]
    split_sql = f"WITH configs AS (SELECT key AS machine,value AS config FROM read_text('{RUN}/FREEZE.json'),json_each(json_extract(content,'$.machines'))) SELECT machine,strftime(strptime(config->>'fit_start','%Y%m%d'),'%d/%m/%Y')||' – '||strftime(strptime(config->>'fit_end','%Y%m%d'),'%d/%m/%Y') AS fit,strftime(strptime(config->>'calibration_start','%Y%m%d'),'%d/%m/%Y')||' – '||strftime(strptime(config->>'calibration_end','%Y%m%d'),'%d/%m/%Y') AS cal,strftime(strptime(config->>'evaluation_start','%Y%m%d'),'%d/%m/%Y')||' – '||strftime(strptime(config->>'evaluation_end','%Y%m%d'),'%d/%m/%Y') AS test,machine='M4' AS heldout FROM configs ORDER BY machine"
    split_rows = json.loads(con.execute(split_sql).df().to_json(orient="records"))
    assert split_rows == datasets["splits"]
    sources.append({"id": "splits", "label": "Calendari congelati", "path": RUN + "/FREEZE.json", "query": {"engine": "DuckDB " + duckdb.__version__, "language": "SQL", "sql": split_sql, "description": "Actual SQL reproduction of the frozen calendar; rows checked equal to the Python calendar transformation.", "tables_used": [RUN + "/FREEZE.json"]}})
    blocks, charts, tables = [], [], []

    def md(i, heading, body, source=None):
        block = {"id": i, "type": "markdown", "body": heading + "\n\n" + body}
        if source:
            block["sourceId"] = source
        blocks.append(block)

    def chart(i, title, ds, source, kind, x, y, color=None, percent=True):
        c = {
            "id": i,
            "title": title,
            "dataset": ds,
            "sourceId": source,
            "type": kind,
            "layout": "full",
            "palette": {"kind": "identity", "name": "blue"},
            "encodings": {"x": {"field": x}, "y": {"field": y}},
            "valueFormat": "percent" if percent else "number",
            "description": "Periodi retrospettivi riservati, stessa rete. N/D omessi, mai sostituiti con zero.",
            "showDescription": True,
        }
        if color:
            c["encodings"]["color"] = {"field": color}
        charts.append(c)
        blocks.append({"id": i, "type": "chart", "chartId": i})

    def table(i, title, ds, columns, sort="machine", direction="asc"):
        tables.append(
            {
                "id": i,
                "title": title,
                "dataset": ds,
                "sourceId": ds,
                "defaultSort": {"field": sort, "direction": direction},
                "columns": [{"field": field, "label": label} for field, label in columns],
            }
        )
        blocks.append({"id": i, "type": "table", "tableId": i})

    available = [
        m for m, variants in policies.items() if variants["STATUS_SIGNAL"]["status"] == "AVAILABLE"
    ]
    missing = [m for m in policies if m not in available]
    total_recovered = sum(
        r["scored"] for r in datasets["recovery"] if r["variant"] == "STATUS_SIGNAL"
    )
    md("title", "# " + TITLE, "")
    md(
        "summary",
        "## Sintesi tecnica",
        f"La regola causale è stata applicata a tutte le sei macchine con la stessa rete e normalizzazione congelata. La variante status+segnali identifica {total_recovered:,} finestre con score nella coorte sperimentale recuperabile per il riferimento, separata dall’FLAG0 originale. Non sono nuovi score: erano già valutabili come FLAG1. La soglia propria è disponibile su {', '.join(available)}; {', '.join(missing) if missing else 'nessuna macchina'} resta senza soglia valida. Questo è un esperimento sul riferimento e sulla taratura, non un nuovo training né una prova di guasto. Non viene adottato come policy operativa.",
    )
    md(
        "definitions",
        "## Tre effetti diversi, tre confronti distinti",
        "NONE conserva i peer originali; STATUS esclude dal riferimento le testine persistentemente non-OK; STATUS_SIGNAL aggiunge la persistenza fuori dal fascio della maggioranza. Gli esclusi rimangono target valutati. La quota alert è alert/finestre decidibili: con soglia assente è N/D. Le finestre durano 60 secondi, avanzano ogni 10 e sono dipendenti. FLAG0 originale, produzione recuperata e target esclusi sono popolazioni separate. Nessuna barra va letta come accuracy o guasti confermati.",
    )
    md(
        "original",
        "## La nuova taratura cambia gli alert anche senza escludere testine",
        "Le barre usano esattamente gli score originali sullo stesso FLAG0 pulito del test. Il confronto cambia però sia la formula della soglia sia il supporto di calibrazione: la precedente mediana+3,5MAD usava il budget della prova precedente; la q99 usa tutte le anchor nei cinque giorni riservati, senza tagliare la coda ammessa. Non isola il solo effetto del quantile e una riduzione degli alert non dimostra migliore capacità di rilevamento.",
        "flag0",
    )
    chart(
        "original_plot",
        "Alert FLAG0 con taratura precedente e q99",
        "flag0_chart",
        "flag0",
        "bar",
        "machine",
        "alert_share",
        "rule",
    )
    table(
        "original_table",
        "FLAG0 originale: denominatori e alert",
        "flag0",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("threshold_mode", "Taratura"),
            ("scored", "Con score"),
            ("decidable", "Decidibili"),
            ("alerts", "Alert"),
            ("alert_share_display", "Quota"),
        ],
    )
    md(
        "paired",
        "## Filtrare i peer può cambiare lo score anche senza cambiare la soglia",
        "Ogni coppia applica la stessa q99 NONE alla medesima popolazione con score finito in entrambi i rami, comprendendo FLAG0 e FLAG1. S indica solo-status; S+Z aggiunge i segnali normalizzati. Cambiano soltanto i peer ammessi e quindi gli input residui. L’effetto non va attribuito a nuovi pesi o scale. Gli endpoint aggiunti e persi sono separati nella tabella: ignorarli renderebbe il confronto incompleto.",
        "paired",
    )
    chart(
        "paired_plot",
        "Peer originali e filtrati a soglia fissa",
        "paired_chart",
        "paired",
        "bar",
        "comparison",
        "rate",
        "branch",
    )
    table(
        "paired_table",
        "Popolazione comune e variazione di scoreability",
        "paired",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("common_scored", "Comuni"),
            ("added_scoreable", "Aggiunte"),
            ("lost_scoreable", "Perse"),
            ("baseline_rate_display", "Alert originali"),
            ("group_rate_display", "Alert filtrati"),
        ],
    )
    md(
        "coverage_cost",
        "## Un peer escluso può rendere altre finestre non valutabili",
        "La variante status+segnali perde 55.799 finestre precedentemente con score, di cui 45.910 su M2. Non vengono eliminate dal raw né classificate normali: restano N/D. La tabella riconcilia la perdita con il motivo della pipeline e distingue il sottoinsieme FLAG0. Il consenso di maggioranza non garantisce il minimo di provider richiesto dal normalizzatore congelato: questo costo va considerato insieme al recupero di produzione, non sottratto di nascosto dal denominatore.",
        "paired",
    )
    table(
        "lost_table",
        "Motivi delle finestre che perdono score",
        "lost_reasons",
        [
            ("machine", "Macchina"),
            ("reason", "Motivo"),
            ("lost_windows", "Perse tutti gli ON"),
            ("lost_flag0", "Di cui FLAG0"),
        ],
    )
    md(
        "recover",
        "## Recuperare produzione non significa riscrivere FLAG1 come FLAG0",
        "La produzione recuperata richiede una maggioranza stretta di testine attive, tutte localmente OK durante la finestra, e i gate strutturali originali. Le barre contano soltanto le candidate recuperabili con score, non tutte le candidate. Queste finestre test erano già scoreable come FLAG1: non nasce nuova copertura, cambia l’ammissibilità sperimentale al riferimento. Nessuna di queste finestre future entra nel fit o nella soglia già congelata. La testina esclusa continua a essere valutata separatamente. Il recupero può aumentare il supporto di calibrazione, senza certificare che il gruppo sia sano.",
        "recovery",
    )
    chart(
        "recovery_plot",
        "Candidate recuperabili per il riferimento, con score",
        "recovery_chart",
        "recovery",
        "bar",
        "machine",
        "scored",
        "variant",
        percent=False,
    )
    table(
        "recovery_table",
        "Candidate recuperate, supporto e alert",
        "recovery",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("recovered_candidates", "Candidate"),
            ("scored", "Con score"),
            ("decidable", "Decidibili"),
            ("alerts", "Alert"),
            ("alert_share_display", "Quota"),
        ],
    )
    md(
        "m3",
        "## H25 è un esempio causale, non una label di guasto",
        "Il grafico confronta status non-OK e quota fuori fascio per H25 su M3. Il secondo indicatore è presente solo quando ci sono almeno 50 anchor supportate; non è lo score neurale. Una quota alta oggi può modificare il riferimento soltanto domani. La tabella conserva le date e le maschere attive. Se lo status impedisce di avere finestre localmente OK, il monitor dei segnali può restare N/D: lo status e i segnali non sono evidenze intercambiabili.",
        "m3_case",
    )
    chart(
        "m3_plot",
        "H25 M3: status e deviazione dal gruppo",
        "m3_signal_chart",
        "m3_case",
        "line",
        "date",
        "rate",
        "indicator",
    )
    table(
        "m3_table",
        "H25: supporto e maschera attiva nel giorno",
        "m3_case",
        [
            ("date", "Data"),
            ("readings", "Letture"),
            ("nonok_share_display", "Non-OK"),
            ("anchors", "Anchor"),
            ("outside_share_display", "Fuori fascio"),
            ("status_excluded", "Mask status"),
            ("signal_excluded", "Mask segnali"),
        ],
        sort="date",
    )
    md(
        "exclusions",
        "## Le esclusioni sono temporanee e auditabili",
        "Lo stesso criterio è usato su tutte le macchine, senza indicare a priori quali teste eliminare. Gli intervalli riportati sono prima/ultima data mascherata, non necessariamente periodi continui. La sensitivity 30/50/70% è soltanto un catalogo delle decisioni status: non viene scelta a posteriori la soglia che produce il risultato preferito.",
        "exclusions",
    )
    table(
        "exclusion_table",
        "Testine uscite dal riferimento almeno un giorno",
        "exclusions",
        [
            ("machine", "Macchina"),
            ("head", "Testina"),
            ("first_day", "Prima data"),
            ("last_day", "Ultima data"),
            ("masked_days", "Giorni"),
            ("status_trigger", "Status"),
            ("signal_trigger", "Segnali"),
        ],
    )
    table(
        "sensitivity_table",
        "Sensitivity della regola status",
        "sensitivity",
        [
            ("machine", "Macchina"),
            ("trigger", "Trigger"),
            ("status_head_days", "Head-day status"),
            ("signal_head_days", "Head-day segnali"),
        ],
    )
    md(
        "calibration",
        "## Una soglia disponibile può comunque essere incerta",
        "Sono richiesti almeno 200 istanti anchor distinti e tre giorni produttivi nei cinque riservati, senza prolungamento sul test. Le testine hanno massa totale uguale nella q99. IC95 è ottenuto con 500 ricampionamenti dei giorni; CV seed riguarda i valori delle soglie dei tre seed, non l’accordo sulle decisioni. Questi intervalli sono descrittivi con pochi giorni e non certificano stabilità su nuove macchine. Nelle varianti filtrate la calibrazione include sperimentalmente produzione recuperata: è fuori dal contratto operativo FLAG0 e non viene promossa.",
        "thresholds",
    )
    table(
        "threshold_table",
        "Soglie e incertezza per variante",
        "thresholds",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("status", "Stato"),
            ("threshold_display", "Q99"),
            ("ci_display", "IC95"),
            ("relative_ci_width_display", "Ampiezza relativa"),
            ("seed_cv_display", "CV seed"),
            ("instants", "Istanti"),
            ("days", "Giorni"),
            ("heads", "Testine"),
        ],
    )
    m2_width = policies["M2"]["STATUS_SIGNAL"]["relative_ci_width"]
    md(
        "tail_limits",
        "## Più dati non risolvono da soli la contaminazione della coda",
        f"Su M2, con status+segnali, l’ampiezza dell’IC95 è {m2_width:.1%} della soglia. Il filtro rimuove soltanto teste con persistenza sufficiente: gli estremi isolati ammessi restano nella q99 e possono alzarla. La tabella indica quali teste e giorni contribuiscono agli score oltre soglia in calibrazione; non assegna loro automaticamente una label di errore. È un limite del tentativo, non un motivo per abbassare o rialzare la soglia sul test. Questa regola non seleziona automaticamente il core più sano.",
        "thresholds",
    )
    table(
        "tail_table",
        "Coda di calibrazione oltre la q99, per testina e giorno",
        "tail",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("head", "Testina"),
            ("date", "Data"),
            ("tail_rows", "Anchor in coda"),
            ("maximum_score", "Score massimo"),
            ("threshold", "Q99"),
        ],
    )
    md(
        "flag1",
        "## Togliere Standby dai conteggi non cambia lo score",
        "Il grafico mostra status nonzero FLAG1 della variante status+segnali. Senza Standby vengono tolte soltanto le letture locali con status normalizzato 2, non la riga macchina né le altre testine. I conteggi OK restano identici nelle due modalità, verificati dal validator. Leggere la quota insieme al numero di letture decidibili: supporti piccoli e letture ripetute non misurano fault recall. Gli intervalli all-head Standby sono esclusi in entrambe le modalità.",
        "flag1",
    )
    chart(
        "flag1_plot",
        "Alert su status FLAG1 nonzero, con e senza Standby",
        "flag1_chart",
        "flag1",
        "bar",
        "machine",
        "alert_share",
        "mode_label",
    )
    table(
        "flag1_table",
        "FLAG1: status, denominatori e score coverage",
        "flag1",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("mode", "Standby"),
            ("population", "Status"),
            ("readings", "Letture"),
            ("scored", "Con score"),
            ("decidable", "Decidibili"),
            ("alerts", "Alert"),
            ("alert_share_display", "Quota"),
        ],
    )
    md(
        "heads",
        "## Gli esclusi rimangono visibili nei risultati",
        "Le tabelle mostrano gli esclusi come target in tutti gli ON e le cinque teste più segnalate nell’FLAG0 originale di ogni macchina/variante. N/D non diventa zero problemi. Lo studio dei casi richiede segnali grezzi e riscontro aziendale: un’anomalia residua, un errore controller e un guasto non sono sinonimi.",
        "excluded_targets",
    )
    table(
        "excluded_targets_table",
        "Target esclusi: score e alert conservati",
        "excluded_targets",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("windows", "Finestre"),
            ("scored", "Con score"),
            ("decidable", "Decidibili"),
            ("alerts", "Alert"),
            ("alert_share_display", "Quota"),
        ],
    )
    table(
        "top_heads_table",
        "Cinque testine per macchina e variante, FLAG0 originale",
        "top_heads",
        [
            ("machine", "Macchina"),
            ("variant", "Variante"),
            ("head", "Testina"),
            ("windows", "Finestre"),
            ("decidable", "Decidibili"),
            ("alerts", "Alert"),
            ("alert_share_display", "Quota"),
        ],
    )
    md(
        "model",
        "## Stessa rete e parametri, ma non necessariamente stessi input",
        "Ensemble B600 masked CORE4 4–8–2–8–4, LayerNorm interna, seed 42/2026/7. M0/M1/M2/M3/M5 sono donor, M4 è esclusa dai pesi, M6 fuori ambito. Centri, scale e minimi peer non vengono rifittati. Il filtro modifica i provider e quindi i residui: non è una rete nuova. La normalizzazione peer non è un fit esplicito per recipe_id. La regola segnali usa maggioranza coerente, distanza robusta 3,5, al massimo 200 anchor per testa/giorno e due giorni supportati per ingresso/uscita. Uno spostamento comune può restare invisibile: concordanza non significa salute.",
    )
    md(
        "adapter_limit",
        "## La taratura filtrata include anche un adapter di inferenza",
        "In calibrazione STATUS e STATUS_SIGNAL usano l’adapter che ammette provider FLAG1 localmente OK, mentre NONE conserva la modalità di calibrazione originale. Può quindi cambiare il supporto o lo score di calibrazione anche senza alcuna testa mascherata. Le differenze fra q99 proprie non sono un effetto puro dell’esclusione: combinano adapter, popolazione e filtro. Solo il confronto a soglia fissa sulla popolazione comune del test separa l’effetto del filtro peer. Il training e i riferimenti locali già stimati nei periodi fit restano invariati: questo tentativo non dimostra che bastino 200 finestre per l’intero avvio di una macchina nuova.",
    )
    table(
        "splits_table",
        "Periodi congelati per macchina",
        "splits",
        [
            ("machine", "Macchina"),
            ("fit", "Riferimento precedente"),
            ("cal", "Calibrazione"),
            ("test", "Test"),
            ("heldout", "Esclusa dai pesi"),
        ],
    )
    md(
        "validation",
        "## Verifica tecnica superata; adozione industriale non dimostrata",
        f"Il validator ricostruisce {validation['state_transitions_replayed']:,} stati causali, {validation['quantiles_replayed']} quantili, {validation['bootstrap_replayed']:,} ricampionamenti e {validation['head_day_counts_replayed']:,} righe dei conteggi. I conteggi raw status coincidono con la prova precedente; hash di input, rete, normalizzatori e documenti protetti sono verificati. Trentadue test mirati e sei controlli delle continuazioni passano. Il primo runner si è fermato su duplicati M1 non scoreable: la continuazione conserva tutte le rappresentazioni in quarantine e una sola chiave N/D nella popolazione. Una seconda continuazione corregge soltanto la compatibilità GROUP BY/QUALIFY SQL. Il validator originale conserva il FAIL numerico del bootstrap, circa 5×10⁻¹⁰: il replay indipendente corretto usa lo stesso ordine aritmetico della massa e lo stesso denominatore np.sum, senza chiamare la funzione di taratura e senza cambiare rtol1e-10/atol1e-12. Il replay completo ha poi incontrato uno schema NULL nei parquet vuoti: la lettura union_by_name non aggiunge righe. La versione finale vectorizza il medesimo replay con conteggi head/day indipendenti, confrontati col replay letterale, e ripete tutti gli 8500 bootstrap. Nessuna soglia, score o regola viene ritoccata. I sorgenti congelati conservano avvisi cosmetici Ruff I001/E501. Le finestre mancanti M2 a marzo non sono imputate. Nessun documento della tesi è stato aggiornato.",
    )
    md(
        "next",
        "## Prima verificare i casi, poi decidere il riferimento",
        "La decisione resta KEEP_PILOT. Il ramo solo-status è una pista più conservativa per il recupero: su M3 rende scoreable 90.844 finestre recuperate e non perde score rispetto a NONE; aggiungere il filtro segnali porta il recupero a 91.670 ma perde 6.750 finestre in tutti gli ON. Non basta per promuoverlo, ma suggerisce di usare per ora il fuori-fascio come evidenza da studiare, non come esclusione automatica. Confrontare i casi che cambiano decisione a soglia fissa e le teste mascherate con segnali grezzi e PLANT; controllare le maggioranze stabili ma spostate come possibile deriva comune. Prima di adottare una regola per nuove macchine serve una prova separata fuori sviluppo, con budget finito e criteri decisi prima. Non eliminare automaticamente gli alert dal test per ridurre il tasso.",
    )
    md(
        "questions",
        "## Cosa può ancora cambiare la conclusione",
        "Quali testine mascherate hanno problemi fisici, configurazioni o solo status controller ricorrenti? Le finestre recuperate sono utilizzabili come riferimento operativo senza contaminazione? La q99 mantiene sensibilità su casi verificati a pari budget di alert? Un gruppo concorde può trovarsi interamente in un nuovo regime: serve un canale comune distinto, non una ricalibrazione automatica guidata dal singolo outlier.",
    )
    assert all(len(rows) <= 2000 for rows in datasets.values())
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
        "snapshot": {
            "version": 1,
            "status": "ready",
            "generatedAt": datetime.now(UTC).isoformat(),
            "datasets": datasets,
        },
        "sources": sources,
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for name, value in (("artifact.json", payload), ("sources_queries.json", queries)):
        (OUT / name).write_text(
            json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
        )
    (OUT / "SOURCE_NOTES.json").write_text(
        json.dumps(
            {
                "audience": "technical",
                "delivery": "mcp-app",
                "structure": "Definitions placed before visual findings; model/validation dedicated sections; uncertainty exact-lookup table; title/summary/findings/method/limitations/next/questions retained",
                "chart_map": [
                    {
                        "section": c["id"],
                        "type": c["type"],
                        "fields": c["encodings"],
                        "source": c["sourceId"],
                        "palette": "blue identity; labeled groups, no green/red semantics",
                    }
                    for c in charts
                ],
                "table_omission_rationale": "IC and support use exact audit lookup rather than pseudo-confidence plots; sparse/no-threshold rows remain ND in tables",
                "validation": validation,
                "preview": {k: rows[:10] for k, rows in datasets.items()},
                "protected_files": len(freeze["protected"]),
                "freeze_inputs": len(freeze["inputs"]),
            },
            ensure_ascii=False,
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
                "rows": {k: len(v) for k, v in datasets.items()},
            }
        )
    )


if __name__ == "__main__":
    build()
