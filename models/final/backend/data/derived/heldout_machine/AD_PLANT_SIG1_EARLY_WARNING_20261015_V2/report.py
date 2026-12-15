"""Report-only reader: frozen experiment outputs, no fit or threshold changes."""
from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent
BASE = OUT.parent
PARENT = BASE / "AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1"
RAW_SHIFT = BASE / "AD_PLANT_HEAD_SIG1_RAW_SHIFT_20261014_V2"
ROOT = next(p for p in OUT.parents if p.name == "backend").parent
CORE = ("Signal1", "Signal2", "Signal3", "Signal4")
LABELS = {"Signal1":"Segnale 1", "Signal2":"Posizione allo switch", "Signal3":"Posizione fine chiusura", "Signal4":"Giri fine chiusura"}
NOW = datetime.now(UTC).isoformat()
db = duckdb.connect()
queries = {}


def query(name, sql):
    queries[name] = sql
    return db.execute(sql).df()


def relative(path):
    return str(Path(path).relative_to(ROOT)).replace("\\", "/")


def clean_rows(df):
    return json.loads(df.to_json(orient="records", date_format="iso"))


def pretty(v, digits=3):
    return "N/D" if pd.isna(v) else f"{v:.{digits}g}"


def source(identity, label, path, sql=None):
    result={"id":identity,"label":label,"path":relative(path)}
    if sql:
        result["query"]={"engine":"DuckDB 1.5.2", "language":"SQL", "sql":sql,
            "description":"Lettura del risultato sperimentale congelato; trasformazioni dettagliate nel runner della nuova prova.",
            "tables_used":[relative(path)],"executed_at":NOW,
            "filters":["Confronto retrospettivo per testina, dopo calibrazione locale", "Errori status descrittivi, non guasti certificati"],
            "metric_definitions":["Rischio = date future con almeno un esito / coppie", "Tasso = esiti / letture qualificate * 10000", "Alert S1 = score totale > Q99 propria e S1 a massimo |z|; persistenza e matching nel protocollo"]}
    return result


def build():
    pairs=query("pairs",f"SELECT * FROM read_parquet('{relative(OUT/'pairs.parquet')}') ORDER BY machine,branch,error_type,horizon,signal_day,head")
    summary=query("summary",f"SELECT * FROM read_csv_auto('{relative(OUT/'summary.csv')}') ORDER BY machine,branch,error_type,horizon,scope")
    panel=pd.read_parquet(OUT/"panel.parquet")
    refs=pd.read_csv(RAW_SHIFT/"raw_reference.csv")
    main=summary.loc[summary.scope.eq("ALL_MATCHED") & summary.horizon.eq(1) & summary.error_type.eq("WITHOUT_STANDBY")].copy()
    source_summary=source("summary","Anticipo degli esiti: confronto appaiato",OUT/"summary.csv",queries["summary"])
    source_pairs=source("pairs","Coppie segnale/controllo, con date future",OUT/"pairs.parquet",queries["pairs"])
    sources=[source_summary,source_pairs,source("protocol","Definizioni preregistrate della nuova prova",OUT/"PROTOCOL.md")]
    blocks=[]; charts=[]; tables=[]; datasets={}
    def md(identity,body,src=None):
        block={"id":identity,"type":"markdown","body":body}
        if src:block["sourceId"]=src
        blocks.append(block)
    def chart(identity,title,data,fields,src,description,kind="bar",x="Macchina"):
        datasets[identity]=clean_rows(data)
        charts.append({"id":identity,"title":title,"dataset":identity,"sourceId":src["id"],"source":src,
          "type":kind,"layout":"full","description":description,"showDescription":True,
          "palette":{"kind":"identity","name":"blue"},
          "encodings":{"x":{"field":x},"y":{"fields":fields}}})
        blocks.append({"id":identity+"_block","type":"chart","chartId":identity})
    def table(identity,title,data,columns,src,sort):
        datasets[identity]=clean_rows(data)
        tables.append({"id":identity,"title":title,"dataset":identity,"sourceId":src["id"],"source":src,
          "defaultSort":{"field":sort,"direction":"asc"},
          "columns":[{"field":field,"label":label} for field,label in columns]})
        blocks.append({"id":identity+"_block","type":"table","tableId":identity})
    title="S1 e anticipo degli errori macchina"
    md("title","# "+title)
    # All interpretations kept descriptive, including weak/negative results.
    fmain=main.loc[main.branch.eq("F")]
    pooled=query("pooled_F",f"SELECT sum(pairs) AS pairs, sum(positive_alert) AS positive_alert, sum(positive_control) AS positive_control FROM read_csv_auto('{relative(OUT/'summary.csv')}') WHERE branch='F' AND scope='ALL_MATCHED' AND horizon=1 AND error_type='WITHOUT_STANDBY'").iloc[0]
    pooled_text=f"Nelle {int(pooled.pairs)} coppie F ci sono {int(pooled.positive_alert)} orizzonti positivi dopo alert e {int(pooled.positive_control)} dopo controllo ({pooled.positive_alert/pooled.pairs*100:.2f}% in entrambi). Questo aggregato dipende dal mix di macchine e non sostituisce la lettura per testina/macchina."
    signs=[f"{r.machine}: {r.risk_delta_pp:+.2f} punti percentuali ({int(r.pairs)} coppie)" for r in fmain.itertuples()]
    md("summary","## Sintesi tecnica\n\n**Non emerge ancora una capacità di anticipo generale sulle cinque macchine. M0 mostra un’indicazione utile, da verificare; M4 non conferma l’associazione e M1 ha troppo pochi esiti informativi.** La prova misura associazione temporale, non dimostra un guasto imminente né una causa fisica.\n\n"+pooled_text+"\n\nLa differenza di rischio F rispetto ai controlli della stessa testina è: "+"; ".join(signs)+". Il segno e la stabilità fra macchine vanno letti insieme a campione, intervalli e concentrazione per testina. D resta il riferimento precedente; F non viene adottato.\n\nNessun nuovo training, normalizzatore o Q99. Documenti della tesi e run sorgente invariati.","summary")
    md("definition","## Che cosa significa anticipare in questo test\n\nUn segnale S1 richiede uno score totale sopra la **Q99 già salvata**, S1 come ingresso a maggiore deviazione normalizzata, almeno il 10% di anchor segnalati nel giorno e tre anchor consecutivi distanti 60 s, su almeno 30 anchor FLAG0 comuni. La dominanza dell’ingresso non è una spiegazione causale dell’autoencoder.\n\nIl giorno del segnale e quello del controllo sono senza esiti del tipo studiato. Il confronto guarda esclusivamente date successive: prima data con almeno 200 letture entro 7 giorni civili; sensibilità sulle prime tre entro 14 giorni. Il controllo è della stessa testina, nei 28 giorni precedenti, con volumi fra metà e doppio; il suo intero futuro deve terminare prima del giorno segnale. **Non è un test di anticipo in minuti.**", "protocol")
    for branch in ("D","F"):
        g=main.loc[main.branch.eq(branch)].copy()
        g["Macchina"]=g.machine
        g["Dopo alert (%)"]=g.risk_alert*100
        g["Dopo controllo (%)"]=g.risk_control*100
        md("risk_text_"+branch,f"## Ramo {branch}: esiti successivi ad alert e controlli\n\nLe barre mostrano la quota di coppie con almeno un errore **senza Standby** nella data successiva, non l’accuracy. Il confronto è interno alla stessa testina; campioni e controlli possono essere diversi fra D e F, quindi le due figure non sono una classifica diretta dei modelli. Una differenza positiva è un’indicazione da verificare, non una prova di predittività.")
        chart("risk_"+branch,f"Esiti nella data successiva — ramo {branch}",g,["Dopo alert (%)","Dopo controllo (%)"],source_summary,"Errori senza Standby; percentuale di coppie con almeno un esito. Campione e incertezza nella tabella.")
    detail=main.copy()
    detail["IC95 delta (pp)"]=detail.apply(lambda r:f"[{r.ci_low_pp:.2f}; {r.ci_high_pp:.2f}]",axis=1)
    detail["Rischio alert"]=detail.risk_alert.map(lambda v:f"{v*100:.2f}%")
    detail["Rischio controllo"]=detail.risk_control.map(lambda v:f"{v*100:.2f}%")
    detail["Delta pp"]=detail.risk_delta_pp.map(lambda v:f"{v:+.2f}")
    detail["Confronto"]=detail.machine+"/"+detail.branch
    detail["Supporto"]=detail.apply(lambda r:f"{int(r.pairs)} coppie / {int(r.heads)} testine",axis=1)
    detail["Rischi"]=detail["Rischio alert"]+" / "+detail["Rischio controllo"]
    md("uncertainty","## Campione e incertezza cambiano la lettura\n\nSu M0 F il rischio osservato è 9/64 contro4/64: è un indizio, con IC della differenza che arriva a zero. Su M2 il rischio sale lievemente ma il tasso per lettura è inferiore ai controlli: non sono evidenze concordi di peggioramento. Su M4 la relazione è opposta a quella attesa. Su M5 la differenza è piccola e incerta.\n\nL’intervallo è un bootstrap descrittivo per testina, condizionato alle coppie selezionate: non elimina dipendenza temporale o differenze di regime. Tassi elevati possono essere sostenuti da poche testine o episodi. I denominatori sono letture con status qualificato, non bottiglie certificate.")
    md("no_events","### Uno zero osservato non dimostra rischio nullo\n\nSu M1 le coppie F non contengono esiti senza Standby in nessuno dei due gruppi: non c’è informazione sufficiente per giudicare la capacità di anticiparli. Anche un intervallo bootstrap [0;0] in un campione senza eventi è degenere, non una certificazione di assenza di rischio.")
    table("main_table","Rischio appaiato e supporto",detail,[("Confronto","Macchina/ramo"),("Supporto","Supporto"),("Rischi","Alert / controllo")],source_summary,"Confronto")
    md("main_ci_text","Gli intervalli seguenti riguardano la differenza di rischio, in punti percentuali, sugli stessi confronti appena elencati. Non sono probabilità di guasto del modello.")
    table("main_ci","Differenza di rischio e incertezza",detail,[("Confronto","Macchina/ramo"),("Delta pp","Delta pp"),("IC95 delta (pp)","IC95 pp")],source_summary,"Confronto")
    rates=main.loc[main.branch.eq("F")].copy();rates["Macchina"]=rates.machine
    rates["Dopo alert"]=rates.rate_alert_10k;rates["Dopo controllo"]=rates.rate_control_10k
    md("rates_text","## Frequenza e numero degli esiti sono due domande diverse\n\nQuesta figura conta gli esiti ogni 10.000 letture future, anziché la sola presenza di almeno un esito. Se poche giornate concentrano molti codici, il tasso può cambiare molto senza cambiare altrettanto il rischio di incontrare una giornata positiva. Si mantengono entrambi, senza scegliere a posteriori quello più favorevole.")
    chart("rates","Esiti ogni 10.000 letture future — ramo F",rates,["Dopo alert","Dopo controllo"],source_summary,"Stesse coppie della figura F; errori senza Standby. Valore descrittivo, non tasso certificato di difetti sul prodotto.")
    sensitivity=summary.loc[(summary.scope.eq("ALL_MATCHED") & ((summary.horizon.eq(3))|summary.error_type.eq("WITH_STANDBY"))) | summary.scope.eq("NEXT_CALENDAR_DAY")].copy()
    sensitivity["IC95 delta"]=sensitivity.apply(lambda r:"N/D" if pd.isna(r.get("ci_low_pp")) else f"[{r.ci_low_pp:.2f}; {r.ci_high_pp:.2f}]",axis=1)
    sensitivity["Confronto"]=sensitivity.apply(lambda r:f"{r.machine}/{r.branch} · {'senza NL' if r.error_type=='WITHOUT_STANDBY' else 'con NL'} · {int(r.horizon)}d · {'civile+1' if r.scope=='NEXT_CALENDAR_DAY' else 'produttive'}",axis=1)
    sensitivity["Stima"]=sensitivity.apply(lambda r:f"{r.risk_delta_pp:+.2f} pp {r['IC95 delta']}" if pd.notna(r.risk_delta_pp) else "N/D",axis=1)
    md("sensitivity_text","## Standby e orizzonti più lunghi restano confronti separati\n\nLa definizione con Standby richiede zero esiti compresi Standby nel giorno iniziale e produce quindi coppie diverse: non si deve attribuire ogni differenza al solo codice 2. La prova sulle tre date successive e quella limitata al giorno civile seguente verificano quanto il risultato dipenda dall’orizzonte e dagli stop. Le celle senza coppie sono N/D, non zeri di performance.")
    md("horizon_interpretation","### M0 merita una verifica, ma alcuni episodi pesano molto\n\nLimitando il confronto F al giorno civile immediatamente successivo, M0 ha un delta di +12,77 pp su47 coppie; M4 −5,73 pp su157. Sulle tre date produttive successive gli intervalli si allargano. In M0 F, H09 concentra588 dei756 conteggi futuri associati ai segnali a tre date. **Questi conteggi possono ripetere lo stesso esito in orizzonti sovrapposti di coppie diverse: non sono756 errori distinti né756 guasti.** Il risultato giustifica l’approfondimento dei casi, non una promozione del modello.")
    availability=[]
    for m in ("M0","M1","M2","M4","M5"):
        for b in ("D","F"):
            for typ in ("WITHOUT_STANDBY","WITH_STANDBY"):
                p=pairs.loc[pairs.machine.eq(m)&pairs.branch.eq(b)&pairs.error_type.eq(typ)&pairs.horizon.eq(1)]
                availability.append({"machine":m,"branch":b,"definition":typ,"pairs":len(p),"status":"Disponibile" if len(p) else "N/D: nessuna coppia qualificata"})
    md("availability_text","### Con Standby il confronto pulito è molto più limitato\n\nIl requisito di partire da una giornata senza esiti, quando include anche Standby, lascia coppie soltanto dove esistono giornate realmente prive di questi codici. Non allentiamo il requisito dopo avere visto i risultati. La tabella esplicita anche le combinazioni che non hanno prodotto coppie.")
    availability=pd.DataFrame(availability)
    availability["Confronto"]=availability.machine+"/"+availability.branch+" · "+availability.definition.map({"WITHOUT_STANDBY":"senza NL","WITH_STANDBY":"con NL"})
    availability["Esito"]=availability.pairs.map(lambda n:f"{n} coppie" if n else "N/D")
    table("availability","Disponibilità del confronto a una data",availability,[("Confronto","Confronto"),("Esito","Supporto")],source_pairs,"Confronto")
    table("sensitivity","Sensibilità all’orizzonte e ai Standby",sensitivity,[("Confronto","Confronto"),("pairs","Coppie"),("Stima","Delta e IC95 (pp)")],source_summary,"Confronto")
    md("concentration_text","La tabella successiva ripete gli stessi confronti mostrando quale testina concentra più esiti futuri e come cambia il delta di rischio rimuovendola. Questa rimozione è diagnostica: non esclude la testina dal modello o dal test e non è una nuova selezione del riferimento.")
    table("concentration_sensitivity","Dipendenza dalla testina con più esiti",sensitivity,[("Confronto","Confronto"),("top_outcome_head","Testina"),("delta_without_top_head_pp","Delta senza testina (pp)")],source_summary,"Confronto")
    # Full illustrative case catalogue, then one representative per requested cell.
    primary=pairs.loc[pairs.error_type.eq("WITHOUT_STANDBY") & pairs.horizon.eq(1)].copy()
    catalog=[]
    for (machine,branch),g in primary.groupby(["machine","branch"]):
        for cohort,prefix in (("ALERT","signal"),("CONTROL","control")):
            for positive in (True,False):
                eligible=g.loc[g[prefix+"_error"].gt(0).eq(positive)].copy()
                if eligible.empty:continue
                if not positive:
                    eligible["selection_fraction"]=[panel.loc[panel.machine.eq(machine)&panel["head"].eq(h)&panel.day.eq(str(dy)),"fraction_"+branch.lower()].iloc[0] for h,dy in zip(eligible["head"],eligible[prefix+"_day"],strict=True)]
                    eligible=eligible.sort_values(["selection_fraction",prefix+"_day","head"],ascending=[False,True,True])
                else:
                    eligible=eligible.sort_values([prefix+"_error",prefix+"_day","head"],ascending=[False,True,True])
                row=eligible.iloc[0]
                catalog.append({"machine":machine,"head":row["head"],"branch":branch,"cohort":cohort,"future_positive":positive,
                    "day":str(row[prefix+"_day"]),"future_day":str(int(row[prefix+"_future_first"])),
                    "errors":int(row[prefix+"_error"]),"future_readings":int(row[prefix+"_future_readings"]),
                    "paired_day":str(row["control_day" if prefix=="signal" else "signal_day"]),"horizon":1,"future_last":str(int(row[prefix+"_future_last"]))})
    catalog=pd.DataFrame(catalog)
    catalog.to_csv(OUT/"case_catalog.csv",index=False)
    chosen=[]
    for cohort,positive in (("ALERT",True),("ALERT",False),("CONTROL",True),("CONTROL",False)):
        g=catalog.loc[catalog.branch.eq("F") & catalog.cohort.eq(cohort) & catalog.future_positive.eq(positive)]
        if len(g):chosen.append(g.sort_values(["errors","machine","day","head"],ascending=[False,True,True,True]).iloc[0])
    # Dedicated historical case, posthoc descriptive and explicitly three dates.
    h09=pairs.loc[pairs.machine.eq("M0") & pairs["head"].eq("H09") & pairs.branch.eq("F") & pairs.error_type.eq("WITHOUT_STANDBY") & pairs.horizon.eq(3)].sort_values(["signal_error","signal_day"],ascending=[False,True])
    if len(h09):
        r=h09.iloc[0]
        chosen.append(pd.Series({"machine":"M0","head":"H09","branch":"F","cohort":"ALERT","future_positive":bool(r.signal_error>0),"day":str(r.signal_day),"future_day":str(int(r.signal_future_first)),"future_last":str(int(r.signal_future_last)),"errors":int(r.signal_error),"future_readings":int(r.signal_future_readings),"paired_day":str(r.control_day),"horizon":3}))
    selected=pd.DataFrame(chosen)
    selected.to_csv(OUT/"selected_cases.csv",index=False)
    md("cases","## Casi illustrativi: anche i controesempi contano\n\nLe figure seguenti includono, dove disponibili, tutte le quattro situazioni: alert con esiti futuri, alert senza esiti futuri, nessun alert con esiti futuri e nessun alert senza esiti futuri. Sono selezionate dopo i risultati per illustrare il meccanismo, non per stimare precisione o dimostrare causalità. **Un alert senza riscontro non è automaticamente falso; un errore macchina senza alert non certifica un guasto mancato.**")
    for i,case in enumerate(chosen,1):
        date=pd.to_datetime(case.day,format="%Y%m%d")
        g=panel.loc[panel.machine.eq(case.machine) & panel["head"].eq(case["head"]) & panel.date.between(date-pd.Timedelta(days=7),date+pd.Timedelta(days=7))].copy().sort_values("date")
        g["Data"]=g.date.dt.strftime("%d/%m/%Y")
        g["S1 osservata"]=g.sig1_raw;g["Atteso corretto F"]=g.sig1_expected_raw;g["Storico fit"]=g.sig1_history_raw
        path=OUT/"panel.parquet"
        sql=f"SELECT * FROM read_parquet('{relative(path)}') WHERE machine='{case.machine}' AND head='{case['head']}' AND day BETWEEN '{(date-pd.Timedelta(days=7)).strftime('%Y%m%d')}' AND '{(date+pd.Timedelta(days=7)).strftime('%Y%m%d')}' ORDER BY day"
        query("case"+str(i),sql)
        src=source("case"+str(i),f"{case.machine} {case['head']}, S1 e status giornalieri",path,sql)
        sources.append(src)
        r=panel.loc[panel.machine.eq(case.machine) & panel["head"].eq(case["head"]) & panel.day.eq(case.day)].iloc[0]
        future_label=pd.to_datetime(case.future_day).strftime('%d/%m/%Y') if case.horizon==1 else pd.to_datetime(case.future_day).strftime('%d/%m/%Y')+"–"+pd.to_datetime(case.future_last).strftime('%d/%m/%Y')
        sentence=f"Il {date.strftime('%d/%m/%Y')} la quota di anchor con alert S1 F è {r.fraction_f*100:.1f}%. Nell’orizzonte di {case.horizon} data/e produttiva/e successiva/e ({future_label}) risultano {case.errors} esiti senza Standby su {case.future_readings:,} letture. "
        sentence+="Le linee sono mediane giornaliere delle finestre60s FLAG0 comuni, non campioni istantanei. La tabella conserva le quattro feature in unità originali; non si applica ×1000 né il fattore2,65. Giorni senza score non sono valori nulli fisici."
        md("case_text"+str(i),f"## {case.machine} {case['head']} — {'alert' if case.cohort=='ALERT' else 'nessun alert'} / {'esiti successivi' if case.future_positive else 'nessun esito successivo'}\n\n"+sentence)
        chart("case_line"+str(i),f"S1 {case.machine} {case['head']} — {g.Data.iloc[0]}–{g.Data.iloc[-1]}",g,["S1 osservata","Atteso corretto F","Storico fit"],src,"Unità originali esportate PLANT; unità fisica non certificata. Indicatori del giorno caso e degli esiti nella tabella sottostante.","line","Data")
        md("case_outcome_text"+str(i),"La figura successiva mostra gli esiti sulle stesse date, su un asse separato dalla S1: errori senza Standby e soli Standby. Il confronto anticipato riguarda esclusivamente la data futura indicata sopra, non una coincidenza delle due curve.")
        g["Errori senza Standby"]=g.nonok_without_standby
        g["Solo Standby"]=g.standby
        chart("case_outcomes"+str(i),f"Esiti {case.machine} {case['head']} — stesse date",g,["Errori senza Standby","Solo Standby"],src,"Numero di letture qualificate con esito; non numero certificato di bottiglie. Giorni privi di produzione non equivalgono a giorni sani.","bar","Data")
        feature_rows=[]
        feature_sql=[]
        for f in CORE:
            ref=refs.loc[refs.machine.eq(case.machine) & refs["head"].eq(case["head"]) & refs.feature.eq(f)]
            values=[]; value_sql=[]
            for dy in (case.day,case.future_day):
                p=PARENT/"scores"/case.machine/"D"/(dy+".parquet")
                if p.exists():
                    single=f"SELECT median({f}) FROM read_parquet('{relative(p)}') WHERE head='{case['head']}' AND anchor AND original_flag0_clean"
                    values.append(query(f"feature_{i}_{f}_{dy}",single).iloc[0,0])
                    value_sql.append("("+single+")")
                else:
                    values.append(np.nan);value_sql.append("NULL")
            feature_rows.append({"feature":LABELS[f],"reference":pretty(ref.reference_median_raw.iloc[0]) if len(ref) else "N/D",
                "range":f"{pretty(ref.reference_q10_raw.iloc[0])} – {pretty(ref.reference_q90_raw.iloc[0])}" if len(ref) else "N/D",
                "case":pretty(values[0]),"future":pretty(values[1]),"units":"Unità originali esportate"})
            feature_sql.append(f"SELECT '{f}' AS feature, reference_median_raw, reference_q10_raw, reference_q90_raw, {value_sql[0]} AS case_median, {value_sql[1]} AS future_median FROM read_csv_auto('{relative(RAW_SHIFT/'raw_reference.csv')}') WHERE machine='{case.machine}' AND head='{case['head']}' AND feature='{f}'")
        allsql=" UNION ALL ".join(feature_sql)
        query("all_features_case"+str(i),allsql)
        feature_src=source("features"+str(i),"Quattro feature originali e riferimento fit della testina",RAW_SHIFT/"raw_reference.csv",allsql)
        feature_src["query"]["tables_used"]=[relative(RAW_SHIFT/"raw_reference.csv"),*[relative(PARENT/"scores"/case.machine/"D"/(dy+".parquet")) for dy in (case.day,case.future_day) if (PARENT/"scores"/case.machine/"D"/(dy+".parquet")).exists()]]
        sources.append(feature_src)
        feature_rows=pd.DataFrame(feature_rows)
        feature_rows["Fit"]=feature_rows.reference+" ["+feature_rows["range"]+"]"
        feature_rows["Periodi"]=feature_rows["case"]+" / "+feature_rows.future
        table("features"+str(i),f"Valori originali — caso {date.strftime('%d/%m/%Y')}",feature_rows,[("feature","Feature"),("Fit","Fit [q10–q90]"),("Periodi","Caso / prima data futura")],feature_src,"feature")
    md("limits","## Che cosa possiamo e non possiamo concludere\n\nIl confronto è retrospettivo, condizionato a esiti osservati e copertura. Zero esiti nel giorno iniziale evita di chiamare anticipo un errore già presente, ma restringe la popolazione; i controlli storici non eliminano cambi di ricetta, temperatura o manutenzione. Il matching non impone la stessa ricetta perché non è disponibile una chiave verificata nella tabella degli esiti: rimane un confondente importante. Gli orizzonti possono sovrapporsi tra coppie diverse.\n\nIl numero di letture non certifica il numero di bottiglie. Gli status e i dati sono collegati con il contratto sorgente; completezza e qualità del join non equivalgono a ground truth meccanica. Date nella convenzione sorgente, senza assumere un fuso per gli orari. M3 e M6 non sono valutate qui; nessun esito ispettore entra nel fit o in questa etichetta. I pesi comuni possono usare dati di altre macchine successivi nel calendario storico: non è una simulazione di un sistema già disponibile all’epoca.\n\nLa conversione proposta da PLANT può rendere leggibile la coppia equivalente, ma non dimostra che una differenza di S1 produca la stessa differenza sul tappo. Questa prova non fissa limiti fisici1/5/10% né certifica problemi gravi.")
    md("next","## Prossimo passo e domande per PLANT\n\nUsare le coppie e i controesempi per chiedere quali interventi, regolazioni o difetti reali corrispondano ai periodi segnalati. Prima di dichiarare capacità predittiva servono esiti temporalmente allineati e una verifica separata su dati non usati nello sviluppo. Per un anticipo in minuti occorre una nuova prova con status a livello di lettura e timestamp verificati: questi aggregati non lo misurano.\n\nDa confermare: unità e significato di Signal1 e del fattore2,65; compensazione degli attriti già presente nel controllo; mapping testina/interventi; quali status rappresentano davvero una chiusura difettosa. Nessun cambiamento al modello operativo o alla tesi è autorizzato da questo risultato.")
    artifact={"surface":"report","manifest":{"version":1,"surface":"report","title":title,"generatedAt":NOW,"sources":sources,"blocks":blocks,"charts":charts,"tables":tables},
        "snapshot":{"version":1,"status":"ready","generatedAt":NOW,"datasets":datasets},"sources":sources}
    (OUT/"artifact.json").write_text(json.dumps(artifact,ensure_ascii=False,indent=2,allow_nan=False),encoding="utf-8")
    (OUT/"REPORT_QUERIES.json").write_text(json.dumps(queries,ensure_ascii=False,indent=2),encoding="utf-8")
    notes={"audience":"technical","delivery":"mcp-app","sections":["technical_summary","findings","scope_definitions","method","uncertainty","next_steps","questions"],"case_selection":"posthoc illustrative four cells, all-machine catalogue retained", "units":"original exports, SI unverified", "chart_map":[{"id":c["id"],"family":c["type"],"fields":c["encodings"],"source":c["sourceId"]} for c in charts], "no_notebook_reason":"Repo code-first: reproducible frozen runner and synthetic tests are the source of truth; no notebook computation needed."}
    (OUT/"REPORT_NOTES.json").write_text(json.dumps(notes,ensure_ascii=False,indent=2),encoding="utf-8")
    lines=["# S1 e anticipo degli esiti — risultati retrospettivi", "", "Confronto a fine giornata sulla prima successiva data produttiva qualificata. Nessun anticipo in minuti dimostrato.", "", "| Macchina | Ramo | Coppie | Testine | Rischio alert | Rischio controllo | Delta pp | IC95 delta pp | Esiti alert/controllo |", "|---|---|---:|---:|---:|---:|---:|---|---|"]
    for r in main.itertuples():
        lines.append(f"|{r.machine}|{r.branch}|{r.pairs}|{r.heads}|{r.risk_alert*100:.2f}%|{r.risk_control*100:.2f}%|{r.risk_delta_pp:+.2f}|[{r.ci_low_pp:.2f};{r.ci_high_pp:.2f}]|{r.errors_alert}/{r.errors_control}|")
    lines += ["", pooled_text,"", "Risultato descrittivo, non validazione predittiva né diagnosi. Vedere summary.csv per Standby/tre giorni/stop/concentrazione, selected_cases.csv e case_catalog.csv per casi e controesempi.", "", "D e F hanno campioni appaiati differenti: nessuna classifica automatica. Zero nel giorno iniziale e controllo temporalmente disgiunto fissati prima dei risultati. Non si chiamano falsi allarmi gli alert senza riscontro.", "", "Tesi, raw, normalizzatori, rete e soglie delle run chiuse invariati. La V1 è interrotta prima dei risultati per una precisazione del protocollo durante il primo freeze; questa V2 ha un freeze distinto precedente ai calcoli."]
    (OUT/"RESULTS.md").write_text("\n".join(lines)+"\n",encoding="utf-8")
    print("REPORT",len(charts),"charts",len(tables),"tables",len(catalog),"catalog cases",flush=True)


if __name__=="__main__":
    build()
