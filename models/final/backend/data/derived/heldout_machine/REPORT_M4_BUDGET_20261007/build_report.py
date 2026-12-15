"""Native report payload from saved and validated held-out trial evidence."""

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import duckdb

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "README.md").exists())
RUN = "backend/data/derived/heldout_machine/AD_PLANT_HELDOUT_M4_BUDGET_20261007_V1"
OUT = Path(__file__).resolve().parent


def build():
    result = json.loads((ROOT / RUN / "RESULTS.json").read_text())
    conn = duckdb.connect()
    queries = {
        "budgets": f"""WITH totals AS (
          SELECT network, reference, calibration, sum(rows) AS clean_rows,
                 sum(alerts) AS clean_alerts
          FROM read_csv('{RUN}/head_days.csv', auto_detect=true)
          GROUP BY network,reference,calibration)
          SELECT t.*, clean_alerts::DOUBLE/clean_rows AS alert_share,
                 s.threshold,s.common_rows,s.own_rows,s.cal_heads,s.cal_days
          FROM totals t JOIN read_csv('{RUN}/summary.csv',auto_detect=true) s
          USING(network,reference,calibration)
          ORDER BY network,reference,calibration""",
        "heads": f"""SELECT head,rows,alerts,alerts::DOUBLE/rows AS alert_share,
          median_score_ratio,median_z_Signal1 AS sig1_z,
          median_z_Signal2 AS switch_z,median_z_Signal3 AS lock_z,
          median_z_Signal4 AS turns_z
          FROM read_csv('{RUN}/heads.csv',auto_detect=true)
          WHERE network=600 AND reference=600 AND calibration=600
          ORDER BY alert_share DESC,head""",
        "curves": f"""WITH ranked AS (
          SELECT head FROM read_csv('{RUN}/heads.csv',auto_detect=true)
          WHERE network=600 AND reference=600 AND calibration=600
          ORDER BY alert_share DESC,head LIMIT 3),
          days AS (SELECT * FROM read_csv('{RUN}/head_days.csv',auto_detect=true)
          WHERE network=600 AND reference=600 AND calibration=600)
          SELECT day::VARCHAR AS day,head AS series,rows,alerts,alert_share,
          median_z_Signal1 AS sig1_z,median_raw_sig1 AS raw_sig1,
          median_peer_residual_sig1 AS peer_residual,median_common_sig1 AS common_sig1
          FROM days WHERE head IN (SELECT head FROM ranked)
          UNION ALL SELECT day::VARCHAR,'Mediana altre testine',sum(rows),sum(alerts),
          sum(alerts)::DOUBLE/sum(rows),median(median_z_Signal1),
          median(median_raw_sig1),median(median_peer_residual_sig1),
          median(median_common_sig1) FROM days
          WHERE head NOT IN (SELECT head FROM ranked) GROUP BY day
          ORDER BY day,series""",
        "costs": f"""SELECT machine,budget,instants,head_windows,dates,heads,budget_complete
          FROM read_csv('{RUN}/training_costs.csv',auto_detect=true)
          ORDER BY budget,machine""",
        "input_context": f"""WITH clean AS (
          SELECT * FROM read_parquet('{RUN}/scores/B600_R600.parquet')
          WHERE endpoint>{result["common_start"]} AND fit_allowed AND flag0_rows>0
          AND flag1_rows=0 AND own_ok=n), points AS (
          SELECT endpoint,count(*) AS observed,sum(central_core::INT) AS core
          FROM clean GROUP BY endpoint)
          SELECT (SELECT count(*) FROM clean) AS clean_rows,
          (SELECT avg((stat_score>3.5)::INT) FROM clean) AS outside_core_share,
          (SELECT count(DISTINCT day) FROM clean) AS dates,
          count(*) AS instants,median(core::DOUBLE/observed) AS median_core_fraction,
          avg((2*core>observed)::INT) AS majority_instant_share
          FROM points WHERE observed>=18""",
    }
    datasets = {}
    sources = []
    for name, query in queries.items():
        frame = conn.execute(query).df()
        rows = json.loads(frame.to_json(orient="records", double_precision=12))
        datasets[name] = rows
        sources.append(
            {
                "id": name,
                "label": "Prova M4 esclusa — " + name,
                "path": RUN + "/VALIDATION.json",
                "query": {
                    "engine": "DuckDB " + duckdb.__version__,
                    "language": "SQL",
                    "sql": query,
                    "executed_at": datetime.now(UTC).isoformat(),
                    "description": "Query eseguita sui risultati della nuova run, con conteggi e score verificati da audit indipendente. Fitting e normalizzazione riproducibili nel run_trial.py congelato.",
                    "tables_used": [
                        RUN + "/head_days.csv",
                        RUN + "/heads.csv",
                        RUN + "/summary.csv",
                        RUN + "/training_costs.csv",
                        RUN + "/scores/B600_R600.parquet",
                    ],
                    "filters": [
                        "M4 mai in training o validation neurale",
                        "Budget100/300/600; futuro comune post-calibrazione",
                        "FLAG0 pulito per tassi e curve; FLAG1-OK conservato separatamente nello score store",
                    ],
                    "metric_definitions": [
                        "alert_share=sum(alerts)/sum(rows), non accuracy",
                        "head-window60s con passo10s nella evaluation; anchor60s non sovrapposti nei budget",
                        "Soglia=expm1(mediana pesata(log1p(score))+3.5*1.4826*MAD pesata); calibrazione centrale a pari peso testina",
                        "Le curve sono mediane per testina/giorno, non letture grezze puntuali",
                    ],
                },
            }
        )
    budgets = datasets["budgets"]
    for row in budgets:
        row["cal_label"] = str(row["calibration"]) + " finestre"
        row["reference_label"] = "Riferimento " + str(row["reference"])
        row["alert_display"] = f"{100 * row['alert_share']:.2f}%"
        row["threshold_display"] = f"{row['threshold']:.4f}"
    for row in datasets["heads"]:
        row["alert_display"] = f"{100 * row['alert_share']:.2f}%"
        row["sig1_display"] = f"{row['sig1_z']:+.2f}"
        row["ratio_display"] = f"{row['median_score_ratio']:.2f}"
    for row in datasets["curves"]:
        row["day"] = datetime.strptime(row["day"], "%Y%m%d").strftime("%Y-%m-%d")
    datasets["budget_chart"] = [r for r in budgets if r["network"] == 600]
    datasets["head_chart"] = datasets["heads"][:8]
    policy_full = next(
        r for r in budgets if r["network"] == r["reference"] == r["calibration"] == 600
    )
    start = datetime.fromtimestamp(result["common_start"], UTC).strftime("%d/%m/%Y %H:%M")
    heads = datasets["heads"]
    context = datasets["input_context"][0]
    top_share = sum(r["alerts"] for r in heads[:3]) / sum(r["alerts"] for r in heads)
    more_than_ten = sum(r["alert_share"] > 0.1 for r in heads)
    top = ", ".join(r["head"] for r in heads[:3])
    lo, hi = min(r["alert_share"] for r in budgets), max(r["alert_share"] for r in budgets)
    title = "M4 senza training neurale: prova con dati limitati"
    blocks = []

    def md(id, heading, text, source=None):
        body = heading + "\n\n" + text
        body = re.sub(r"(?<=[a-zà-ÿ])(?=\d)|(?<=\d)(?=[a-zà-ÿ])", " ", body)
        block = {"id": id, "type": "markdown", "body": body}
        if source:
            block["sourceId"] = source
        blocks.append(block)

    md("title", "# " + title, "")
    md(
        "summary",
        "## Sintesi tecnica",
        f"La rete masked è stata riaddestrata da zero su cinque macchine, senza M4 né nel training né nell'early stopping. Tutti i riferimenti locali di M4 a100/300/600istanti coprono le36testine. Sono disponibili {result['available_policies']}/{result['total_policies']} configurazioni: non è una validazione di guasti o un modello promosso.\n\nSul medesimo futuro le quote di segnalazione FLAG0 vanno dal {100 * lo:.2f}% al {100 * hi:.2f}%. Una quota più bassa non identifica una configurazione migliore: può nascondere deviazioni. Il budget massimo prestabilito segnala soprattutto {top}; questi sono casi da studiare, non guasti certificati.",
    )
    md(
        "definitions",
        "## Budget finiti, test separato e denominatori",
        f"100/300/600 indica istanti reali da60s per macchina, con le testine utilizzabili, non il numero totale di righe-testina. Rete, riferimento locale di M4 e calibrazione hanno budget separati, incrociati in27configurazioni. I donor con meno dati non vengono gonfiati.\n\nIl futuro comune inizia dopo il {start} (timestamp sorgente, senza conversione di fuso), fino al25febbraio2025. Comprende {result['common_keys']:,} finestre-testina scoreable nella popolazione comune, incluse FLAG1-OK; i tassi dei grafici usano soltanto FLAG0 pulito. Finestre60s con passo10s nel test: non sono osservazioni indipendenti. Nessuna lettura futura è eliminata perché esce dal core; copertura, unmatched e motivi sono salvati separatamente.",
    )
    md(
        "budget_result",
        "## Più dati cambiano le segnalazioni, non dimostrano maggiore qualità",
        "Il grafico mantiene fisso il training massimo a600istanti per donor e confronta riferimento locale e calibrazione di M4. Ogni barra divide segnalazioni per le stesse letture FLAG0 pulite. Cambiano anche i parametri locali stimati sui diversi prefissi: per isolare un effetto va confrontato un solo asse alla volta. Non scegliamo la combinazione con meno alert.",
        "budgets",
    )
    blocks.append({"id": "budget_plot", "type": "chart", "chartId": "budget_comparison"})
    blocks.append({"id": "all_policies", "type": "table", "tableId": "policy_details"})
    md(
        "support",
        "## Il costo resta limitato, ma alcune macchine hanno meno dati",
        "Il training usa7.668,20.497 e37.567righe-testina nei tre budget. M3 offre68istanti qualificati distribuiti su4date; M2 arriva a374su5date. Il peso è bilanciato per macchina e testina, non proporzionale al volume.\n\nI riferimenti dei donor rimangono quelli già congelati su14giorni civili: il budget neurale non è il costo totale del preprocessing. Su M4 anche la cadenza viene ristimata sulle sole letture dei prefissi limitati. Per misurare il costo d'avvio di tutte le macchine bisognerà estendere questa verifica, senza assumere che il risultato M4 valga universalmente.",
        "costs",
    )
    blocks.append({"id": "support_table", "type": "table", "tableId": "training_support"})
    md(
        "heads_result",
        "## Le testine segnalate vanno studiate individualmente",
        f"Per mostrare i casi usiamo la configurazione600/600/600 fissata come budget massimo, non scelta perché vincente. Su FLAG0 pulito segnala il {100 * policy_full['alert_share']:.2f}%. Il grafico mostra le otto testine con quota maggiore; la tabella include tutte36. Un'alta quota può indicare uno scostamento locale persistente, una scala di riferimento troppo stretta o un cambiamento di regime: non distingue da sola la causa.",
        "heads",
    )
    md(
        "input_result",
        "## Non sono soltanto tre testine a uscire dal riferimento",
        f"Nel budget massimo, {more_than_ten}/36testine superano il10% di segnalazioni e le prime tre raccolgono il {100 * top_share:.1f}% degli alert: il fenomeno non è confinato a loro. Prima ancora della rete, il {100 * context['outside_core_share']:.1f}% delle letture FLAG0 pulite è fuori dal core di input ±3,5. Negli istanti con almeno18testine osservate, la quota mediana nel core è {100 * context['median_core_fraction']:.1f}%. Questi numeri descrivono compatibilità col riferimento, non guasti: la rete e la soglia non sono l'unica possibile causa delle molte segnalazioni.",
    )
    blocks.append({"id": "head_plot", "type": "chart", "chartId": "head_alerts"})
    blocks.append({"id": "head_table", "type": "table", "tableId": "head_detail"})
    md(
        "curves_result",
        "## S1: distinguere scostamento locale e movimento del gruppo",
        f"Le curve confrontano le mediane giornaliere normalizzate di {top} con la mediana delle altre testine. Le tre sono selezionate soltanto per visualizzare le più segnalate dopo il test; non hanno influenzato fit o soglie. Le altre non sono controlli certificati sani. Grezzo, residui peer prima del centraggio e componente comune sono conservati per approfondire eventuali deviazioni già presenti nel riferimento.",
        "curves",
    )
    blocks.append({"id": "curve_plot", "type": "chart", "chartId": "sig1_curves"})
    md(
        "model",
        "## Stessa rete e stessa normalizzazione, nuova taratura robusta",
        "CORE4: segnale 1, Signal2, Signal3 e Signal4. Dense masked4–8–2–8–4 con LayerNorm nascosta; un feature token mascherato, target pulito, nessuna augmentation con rumore. Tre seed42/2026/7, batch512, massimo60epoche e patience8. I checkpoint ripartono da zero e M4 non entra in nessun peso o arresto del training.\n\nPeer della stessa macchina e centri/scale MAD locali stimati dal solo riferimento. Correzione della componente comune, non fit esplicito per recipe_id. Per la soglia: mediana e MAD pesate di log(1+score) delle testine centrali in istanti con maggioranza concorde; moltiplicatore3,5 fissato prima della prova. Niente quantile della coda né adattamento automatico dopo stop.",
    )
    md(
        "limits",
        "## Verifica tecnica non significa guasti confermati",
        "Hash e audit verificano esclusione neurale di M4, cronologia locale, budget, score, soglie e conservazione di tutto il futuro qualificato. L'errore iniziale di conversione microsecondi/nanosecondi è preservato e corretto in una continuazione tecnica separata, senza modificare il runner congelato.\n\nM4 è storicamente già esplorata e le macchine donor hanno date anche successive: questa è una prova retrospettiva di trasferimento fra macchine, non una simulazione di deployment nel febbraio2025 né un blind temporale. Il bootstrap per istante non misura la variabilità fra giornate. Majority-core non certifica salute; il centraggio locale può assorbire un offset già presente. La ricalibrazione dopo stop non è stata automatizzata.",
    )
    md(
        "next",
        "## Prossimo passo: verificare i casi, non scegliere meno alert",
        "Confrontare i casi segnalati tra budget, controllando S1 grezza, residuo peer non centrato, scala e stop. Chiedere ad PLANT se gli scostamenti corrispondono a settaggi, manutenzioni o altre cause. Solo dopo questa verifica valutare una ricalibrazione breve e selettiva per movimento comune.\n\nRestano aperte due domande: quanto del segnale dipende dalla taratura locale e quanto dalla rete? La stessa procedura regge su un'altra macchina esclusa? Nessun risultato viene ora aggiunto ai documenti della tesi.",
    )
    charts = [
        {
            "id": "budget_comparison",
            "title": "Segnalazioni FLAG0 per budget di riferimento e calibrazione",
            "dataset": "budget_chart",
            "sourceId": "budgets",
            "type": "bar",
            "layout": "full",
            "valueFormat": "percent",
            "palette": {"kind": "identity", "name": "blue"},
            "encodings": {
                "x": {"field": "cal_label"},
                "y": {"field": "alert_share"},
                "color": {"field": "reference_label"},
            },
            "description": "Training massimo600istanti; stessa popolazione FLAG0 pulita futura. Non accuracy.",
            "showDescription": True,
        },
        {
            "id": "head_alerts",
            "title": "M4 — otto testine più segnalate, budget600/600/600",
            "dataset": "head_chart",
            "sourceId": "heads",
            "type": "bar",
            "layout": "full",
            "valueFormat": "percent",
            "palette": {"kind": "identity", "name": "blue"},
            "encodings": {"x": {"field": "head"}, "y": {"field": "alert_share"}},
            "description": "Segnalazioni divise per letture FLAG0 pulite della testina; nessuna label di guasto.",
            "showDescription": True,
        },
        {
            "id": "sig1_curves",
            "title": "S1 normalizzata — mediane giornaliere",
            "dataset": "curves",
            "sourceId": "curves",
            "type": "line",
            "layout": "full",
            "palette": {"kind": "identity", "name": "blue"},
            "encodings": {
                "x": {"field": "day"},
                "y": {"field": "sig1_z"},
                "color": {"field": "series"},
            },
            "description": "Tre testine più segnalate e mediana delle altre; FLAG0 pulito, configurazione600/600/600.",
            "showDescription": True,
        },
    ]
    tables = [
        {
            "id": "policy_details",
            "title": "Tutte le 27 configurazioni sulla stessa popolazione FLAG0",
            "dataset": "budgets",
            "sourceId": "budgets",
            "defaultSort": {"field": "network", "direction": "asc"},
            "columns": [
                {"field": k, "label": v}
                for k, v in [
                    ("network", "Budget rete"),
                    ("reference", "Riferimento M4"),
                    ("calibration", "Calibrazione M4"),
                    ("alert_display", "Quota alert"),
                    ("threshold_display", "Soglia"),
                    ("clean_rows", "Finestre FLAG0"),
                    ("cal_days", "Date calibrazione"),
                ]
            ],
        },
        {
            "id": "training_support",
            "title": "Supporto reale nel training della rete",
            "dataset": "costs",
            "sourceId": "costs",
            "defaultSort": {"field": "budget", "direction": "asc"},
            "columns": [
                {"field": k, "label": v}
                for k, v in [
                    ("machine", "Macchina"),
                    ("budget", "Budget massimo"),
                    ("instants", "Istanti usati"),
                    ("head_windows", "Righe-testina"),
                    ("dates", "Date produttive"),
                    ("budget_complete", "Budget raggiunto"),
                ]
            ],
        },
        {
            "id": "head_detail",
            "title": "M4 — tutte le testine, budget600/600/600",
            "dataset": "heads",
            "sourceId": "heads",
            "defaultSort": {"field": "alerts", "direction": "desc"},
            "columns": [
                {"field": k, "label": v}
                for k, v in [
                    ("head", "Testina"),
                    ("rows", "Finestre FLAG0"),
                    ("alerts", "Segnalazioni"),
                    ("alert_display", "Quota"),
                    ("sig1_display", "Mediana S1 z"),
                    ("ratio_display", "Mediana score/soglia"),
                ]
            ],
        },
    ]
    artifact = {
        "surface": "report",
        "manifest": {
            "version": 1,
            "surface": "report",
            "title": title,
            "description": "Prova provvisoria, nessuna modifica ai documenti della tesi.",
            "sources": sources,
            "blocks": blocks,
            "charts": charts,
            "tables": tables,
        },
        "snapshot": {"version": 1, "status": "ready", "datasets": datasets},
        "sources": sources,
    }
    (OUT / "artifact.json").write_text(
        json.dumps(artifact, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    print(
        json.dumps(
            {
                "artifact_path": str(OUT / "artifact.json"),
                "policy_count": len(budgets),
                "top_heads": top,
                "full_rate": policy_full["alert_share"],
                "low_rate": lo,
                "high_rate": hi,
                "common_start": start,
                "common_keys": result["common_keys"],
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    build()
