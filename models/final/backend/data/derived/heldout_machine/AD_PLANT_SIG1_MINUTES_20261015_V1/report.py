"""Canonical native report; reads validated outputs only."""
import json
from pathlib import Path
from datetime import UTC, datetime
import duckdb
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if p.name=='backend').parent
F=OUT.parent/'AD_PLANT_HEAD_SIG1_RAW_SHIFT_20261014_V2'
def rel(p):return str(p.relative_to(ROOT)).replace('\\','/')
def rows(df):return json.loads(df.to_json(orient='records'))
def main():
    assert json.loads((OUT/'VALIDATION.json').read_text())['status']=='PASS'
    assert json.loads((OUT/'INDEPENDENT_AUDIT.json').read_text())['status']=='PASS'
    db=duckdb.connect(); queries={}
    def get(name,sql):queries[name]=sql;return db.execute(sql).df()
    summary=get('summary',f"SELECT * FROM read_csv_auto('{rel(OUT/'summary.csv')}') ORDER BY machine,branch,error_type,horizon,sensitivity")
    pairs=get('pairs',f"SELECT * FROM read_parquet('{rel(OUT/'pairs.parquet')}') ORDER BY machine,head,branch,error_type,horizon,signal_endpoint")
    coverage=get('coverage',f"SELECT machine,branch,error_type,horizon,sum(episodes) episodes,sum(washout_pass) washout_pass,sum(censored) censored,sum(matched) AS \"matched\" FROM read_csv_auto('{rel(OUT/'coverage.csv')}') GROUP BY ALL ORDER BY machine,branch,error_type,horizon")
    sources=[]
    for name in ('summary','pairs','coverage'):
        path=OUT/('pairs.parquet' if name=='pairs' else name+'.csv')
        sources.append({'id':name,'label':{'summary':'Confronto appaiato sui minuti','pairs':'Coppie e orizzonti temporali','coverage':'Supporto, censura e abbinamenti'}[name], 'path':rel(path),'query':{'engine':'DuckDB','language':'SQL','sql':queries[name],'description':'Esiti retrospettivi su alert e controlli della stessa testina; formule nel protocollo congelato','tables_used':[rel(path)],'metric_definitions':['Rischio = orizzonti con almeno uno status del tipo / coppie','Tasso = status del tipo / letture qualificate * 10000','Delta = rischio alert meno rischio controllo in punti percentuali','Minuti osservati = numero bucket qualificati da 10 secondi / 6'],'filters':['Stessi periodi D/F; FLAG0 pulito per segnale; produzione FLAG0/FLAG1 per esiti; controlli solo passati; 60 secondi di guardia']}})
    sources += [{'id':'protocol','label':'Protocollo congelato MINUTES V1','path':rel(OUT/'PROTOCOL.md')},{'id':'calibration','label':'Proposta autocalibrazione, non eseguita','path':rel(OUT/'CALIBRAZIONE_AUTOMATICA_PROPOSTA.md')}]
    blocks=[]; charts=[]; tables=[]; datasets={}
    def md(i,text,source=None):
        x={'id':i,'type':'markdown','body':text}
        if source:x['sourceId']=source
        blocks.append(x)
    def chart(i,title,data,x,y,source,kind,description):
        datasets[i]=rows(data)
        charts.append({'id':i,'title':title,'dataset':i,'sourceId':source,'source':next(s for s in sources if s['id']==source),'type':kind,'layout':'full','description':description,'showDescription':True,'palette':{'kind':'identity','name':'blue'},'encodings':{'x':{'field':x},'y':{'fields':y}}})
        blocks.append({'id':i+'_block','type':'chart','chartId':i})
    def table(i,title,data,fields,source,sort):
        datasets[i]=rows(data); tables.append({'id':i,'title':title,'dataset':i,'sourceId':source,'source':next(s for s in sources if s['id']==source),'defaultSort':{'field':sort,'direction':'asc'},'columns':[{'field':c,'label':c} for c in fields]}); blocks.append({'id':i+'_block','type':'table','tableId':i})
    main=summary.loc[summary.sensitivity.eq('ALL')&summary.error_type.eq('WITHOUT_STANDBY')]
    selected=main.loc[main.branch.eq('f')&main.horizon.eq(60)].sort_values('machine')
    detail='; '.join(f"{r.machine}: {r.delta_pp:+.2f} pp ({r.pairs} coppie; IC {r.ci_low:+.2f} / {r.ci_high:+.2f})" for r in selected.itertuples())
    title='S1: anticipo nei minuti successivi'
    md('title','# '+title)
    md('summary','## Sintesi tecnica\n\n**M0 conserva un’indicazione positiva di associazione temporale; non emerge ancora un anticipo generale sulle cinque macchine.** Il test ora usa gli orari, non soltanto le giornate: verifica gli esiti nei successivi **15, 60 e 240 minuti di produzione osservata**. A 60 minuti, senza Standby, il ramo F mostra rispetto ai controlli: '+detail+'.\n\nSu M1, M2 e M5 a 60 minuti le coppie non contengono esiti del tipo studiato: è scarsità di informazione, non dimostrazione di successo. Su M4 non c’è vantaggio. **Sessanta minuti osservati possono richiedere diverse ore civili**; la sensibilità con gap massimi di 30 secondi ha supporto quasi nullo.\n\nNon bastano meno alert o una singola differenza positiva per dimostrare previsione. La correzione di S1 F resta sperimentale; rete, normalizzazione e Q99 non sono state cambiate. Nessun documento della tesi aggiornato.','summary')
    md('definition','## Il tempo di produzione non coincide con il tempo sul calendario\n\nUn minuto osservato contiene sei intervalli da 10 secondi con almeno una lettura qualificata della testina. Le pause non sono conteggiate; non si ricostruiscono valori mancanti. Il futuro deve essere completo entro 24 ore civili, altrimenti è **non valutabile**, non negativo. Il segnale richiede tre anchor FLAG0 consecutive sopra la Q99 totale con S1 a massimo scostamento normalizzato. È disponibile alla terza anchor, senza conoscere la fine della giornata.\n\nDopo il segnale si attendono 60 secondi civili prima di contare gli esiti. Nei 15 minuti osservati precedenti non devono esserci esiti del tipo studiato. Il controllo è della stessa testina, precedente, con esposizione comparabile; il suo futuro finisce prima del washout del segnale. Lo score descrive una deviazione, non un guasto certificato.','protocol')
    plans=json.loads((OUT/'FREEZE.json').read_text())['plans']; support=[]
    for machine,plan in plans.items():
        sg=pd.read_parquet(OUT/'signals'/f'{machine}.parquet',columns=['head'])
        expected=set(plan['cadence']); observed=set(sg['head'])
        support.append({'Macchina':machine,'Testine con anchor comuni':f'{len(observed)} / {len(expected)}','Senza anchor comuni':', '.join(sorted(expected-observed)) or 'nessuna','Anchor':len(sg)})
    support_sql=" UNION ALL ".join(f"SELECT machine,count(DISTINCT head) AS scoreable_heads,count(*) AS anchors FROM read_parquet('{rel(OUT/'signals'/f'{m}.parquet')}') GROUP BY machine" for m in plans)
    get('score_support',support_sql)
    sources.append({'id':'score_support','label':'Supporto anchor comuni e testine attese','path':rel(OUT/'signals'),'query':{'engine':'DuckDB','language':'SQL','sql':support_sql,'tables_used':[rel(OUT/'signals'),rel(OUT/'FREEZE.json')],'description':'Conteggi dalle anchor comuni; attese dal piano congelato, senza inferire normalità per chi non ha score','metric_definitions':['Testine con anchor = count distinct head con almeno una anchor comune; testine attese = chiavi plans.machine.cadence'],'filters':['FLAG0 pulito, score D/F finiti; intero periodo congelato']}})
    md('population','## La popolazione confrontabile è esplicita\n\nSono presenti circa 2,88 milioni di anchor comuni FLAG0, ma non tutte le testine hanno almeno una finestra con entrambi gli score finiti. Quelle senza anchor comuni non sono controlli sani né casi senza errore. La ricostruzione degli status mantiene invece tutte le testine attese e si riconcilia esattamente con i conteggi giornalieri sorgente. I periodi sono quelli dei test D/F già congelati, non altri periodi scelti adesso.')
    table('score_support_table','Supporto comune D/F',pd.DataFrame(support),['Macchina','Testine con anchor comuni','Senza anchor comuni'],'score_support','Macchina')
    for branch in ('d','f'):
        g=main.loc[main.branch.eq(branch)&main.horizon.eq(60)].copy();g['Macchina']=g.machine;g['Dopo alert (%)']=g.risk_signal;g['Dopo controllo (%)']=g.risk_control
        md('risk_text_'+branch,f'## Ramo {branch.upper()}: confronto entro 60 minuti\n\nLe barre indicano la quota di orizzonti con almeno uno status non-OK, escluso Standby. Il confronto è appaiato nella stessa testina, non fra macchine. Campioni diversi fra D e F impediscono una classifica diretta delle reti. Un alto rischio in entrambi i gruppi può riflettere frequenza degli esiti, non capacità di anticipo.')
        chart('risk_'+branch,'Esiti entro 60 minuti osservati — '+branch.upper(),g,'Macchina',['Dopo alert (%)','Dopo controllo (%)'],'summary','bar','Percentuale delle coppie; status senza Standby. IC e numerosità nei dati di dettaglio.')
    md('horizon','## Tre orizzonti: non scegliere quello più favorevole\n\nIl confronto riporta tutte le durate fissate prima del calcolo. Una differenza positiva significa più orizzonti con esiti dopo il segnale; non dimostra causalità. I campioni possono cambiare con censura e matching. L’intervallo bootstrap è condizionato a questi campioni, non una garanzia sul rischio futuro.','summary')
    pivot=main.loc[main.branch.eq('f')].pivot(index='machine',columns='horizon',values='delta_pp').reset_index().rename(columns={'machine':'Macchina',15:'15 min (pp)',60:'60 min (pp)',240:'240 min (pp)'})
    chart('horizons','Differenza di rischio per orizzonte — F',pivot,'Macchina',['15 min (pp)','60 min (pp)','240 min (pp)'],'summary','bar','Punti percentuali: alert meno controllo; non Standby. Lo zero indica parità osservata.')
    lookup=selected.copy();lookup['Esito']=lookup.apply(lambda r:f"{r.delta_pp:+.2f} pp; IC [{r.ci_low:+.2f}, {r.ci_high:+.2f}]",axis=1);lookup['Campione']=lookup.apply(lambda r:f'{r.pairs} coppie / {r.heads} testine',axis=1)
    table('exact','Confronto F a 60 minuti',lookup,['machine','Campione','Esito'],'summary','machine')
    md('sensitivity','## Pause, Standby e testine dominanti restano visibili\n\nIl risultato principale esclude Standby dall’esito, non elimina le altre testine della stessa riga. La variante che lo include ha un proprio washout e quindi un proprio campione. Non va letta come differenza su popolazione identica. Sono riportate anche la restrizione senza gap oltre 30 secondi e la rimozione della testina con più esiti: se l’indicazione scompare, non è un comportamento generale. Uno zero con pochi esiti non prova affidabilità.','summary')
    sensitivity=summary.loc[summary.branch.eq('f')&summary.horizon.eq(60)].copy();sensitivity['Confronto']=sensitivity.error_type+' / '+sensitivity.sensitivity;sensitivity['Risultato']=sensitivity.apply(lambda r:f'{r.delta_pp:+.2f} pp; n={r.pairs}',axis=1)
    missing_sensitivity=[]
    for m in plans:
        for kind in ('WITHOUT_STANDBY','WITH_STANDBY'):
            for variant in ('ALL','NO_GAPS_GT30','WITHOUT_TOP_HEAD'):
                if not ((sensitivity.machine==m)&(sensitivity.error_type==kind)&(sensitivity.sensitivity==variant)).any():
                    missing_sensitivity.append({'machine':m,'Confronto':kind+' / '+variant,'Risultato':'N/D — zero coppie ammissibili'})
    if missing_sensitivity:sensitivity=pd.concat([sensitivity,pd.DataFrame(missing_sensitivity)],ignore_index=True)
    table('sensitivity','Sensibilità F a 60 minuti',sensitivity,['machine','Confronto','Risultato'],'summary','machine')
    cov=coverage.loc[coverage.branch.eq('f')&coverage.error_type.eq('WITHOUT_STANDBY')&coverage.horizon.eq(60)].copy();cov['Supporto']=cov.apply(lambda r:f'{r.episodes} episodi; {r.washout_pass} washout; {r.censored} censurati; {r.matched} coppie',axis=1)
    table('coverage','Disponibilità del confronto F',cov,['machine','Supporto'],'coverage','machine')
    # Fixed illustrative selection; never used to compute the headline evidence.
    cases=pairs.loc[pairs.branch.eq('f')&pairs.error_type.eq('WITHOUT_STANDBY')&pairs.horizon.eq(60)].sort_values(['signal_endpoint','machine','head'])
    catalog=[]
    for typ,col,positive in [('ALERT_ESITO','s_errors',True),('ALERT_SENZA_ESITO','s_errors',False),('CONTROLLO_ESITO','c_errors',True),('CONTROLLO_SENZA_ESITO','c_errors',False)]:
        eligible=cases.loc[cases[col].gt(0) if positive else cases[col].eq(0)]
        if len(eligible):catalog.append({'case_type':typ,**eligible.iloc[0].to_dict()})
    pd.DataFrame(catalog).to_csv(OUT/'selected_cases.csv',index=False)
    refs=pd.read_csv(F/'raw_reference.csv'); feature_rows=[]
    for i,case in enumerate(catalog):
        prefix='c' if case['case_type'].startswith('CONTROLLO') else 's';ep=int(case['control_endpoint' if prefix=='c' else 'signal_endpoint']);m=case['machine'];h=case['head'];end=int(case[prefix+'_end']);dt=pd.to_datetime(ep,unit='s').strftime('%d/%m/%Y %H:%M')
        sg=pd.read_parquet(OUT/'signals'/f'{m}.parquet');g=sg.loc[sg['head'].eq(h)&sg.endpoint.between(ep-1800,end)].copy()
        g['Tempo sorgente']=pd.to_datetime(g.endpoint,unit='s').dt.strftime('%d/%m %H:%M:%S');g['S1 registrata']=g.Signal1;g['Livello atteso F']=g.sig1_expected_raw
        ref=refs.loc[refs.machine.eq(m)&refs['head'].eq(h)]
        for feature in ('Signal1','Signal2','Signal3','Signal4'):
            rr=ref.loc[ref.feature.eq(feature)].iloc[0]; pre=g.loc[g.endpoint.between(ep-120,ep)]
            feature_rows.append({'Caso':case['case_type'],'Macchina':m,'Testina':h,'Misura':feature,'Mediana segnale':float(pre[feature].median()),'Mediana riferimento':float(rr.reference_median_raw),'P10 riferimento':float(rr.reference_q10_raw),'P90 riferimento':float(rr.reference_q90_raw),'Unita':'unità registrata, non certificata'})
        if case['case_type'] not in ('ALERT_ESITO','CONTROLLO_ESITO'):continue
        srcid='case_'+str(i); tracepath=OUT/(srcid+'_trace.parquet');g.to_parquet(tracepath,index=False)
        query=f"SELECT * FROM read_parquet('{rel(tracepath)}') ORDER BY endpoint";g=get(srcid,query)
        # A gap is explicitly a missing point, never an interpolated trajectory.
        missing=[]
        for j in range(1,len(g)):
            if g.endpoint.iloc[j]-g.endpoint.iloc[j-1]>60:
                missing.append({'endpoint':int(g.endpoint.iloc[j-1])+60,'Tempo sorgente':pd.to_datetime(int(g.endpoint.iloc[j-1])+60,unit='s').strftime('%d/%m %H:%M:%S'),'S1 registrata':None,'Livello atteso F':None})
        if missing:g=pd.concat([g,pd.DataFrame(missing)],ignore_index=True).sort_values('endpoint')
        sources.append({'id':srcid,'label':m+' '+h+' '+dt,'path':rel(tracepath),'query':{'engine':'DuckDB','language':'SQL','sql':query,'tables_used':[rel(tracepath)],'description':'Anchor comuni salvate, S1 in unità originali, prima e dopo il tempo decisionale','metric_definitions':['Valore = mediana della finestra trailing 60s; non campione istantaneo'],'filters':['Caso illustrativo deterministico; origine in selected_cases.csv']}})
        md(srcid+'_text',f"## {m} {h} — {dt}: {case['case_type'].replace('_',' ').lower()}\n\nNel futuro osservato compaiono **{int(case[prefix+'_errors'])} status senza Standby su {int(case[prefix+'_readings'])} letture**. Per completare 60 minuti osservati trascorrono {case[prefix+'_elapsed_min']:.1f} minuti civili dal punto decisionale, inclusa la guardia. La curva usa S1 registrata e il livello individuale corretto F: nessuna moltiplicazione per 1000 o per 2,65. L’asse temporale conserva la convenzione sorgente; il fuso non è assunto. La figura illustra il caso, non misura performance.",'pairs')
        visible=g[['machine','head','endpoint','Tempo sorgente','S1 registrata','Livello atteso F','sig1_history_raw','sig1_common_raw','sig1_raw_z','ratio_e']].copy()
        chart(srcid,'S1 registrata e livello atteso — '+m+' '+h,visible,'Tempo sorgente',['S1 registrata','Livello atteso F'],srcid,'line','Mediane di finestre FLAG0 da 60 s, unità del dato originale non certificata; solo punti osservati.')
        ticks_path=rel(OUT/'ticks'/m/'*.parquet')
        outcome_sql=f"SELECT bucket//60*60 AS minute, sum(readings) AS readings, sum(errors) AS errori, sum(standby) AS standby FROM read_parquet('{ticks_path}') WHERE head='{h}' AND bucket>={ep-1800} AND bucket<{end} GROUP BY ALL ORDER BY minute"
        outcome=get(srcid+'_outcome',outcome_sql);outcome['Tempo sorgente']=pd.to_datetime(outcome.minute,unit='s').dt.strftime('%d/%m %H:%M');outcome['Altri status non OK']=outcome.errori;outcome['Solo Standby']=outcome.standby
        outcomeid=srcid+'_outcome';sources.append({'id':outcomeid,'label':'Esiti temporali '+m+' '+h,'path':rel(OUT/'ticks'/m),'query':{'engine':'DuckDB','language':'SQL','sql':outcome_sql,'tables_used':[rel(OUT/'ticks'/m)],'description':'Conteggi per minuto civile dai tick raw qualificati, separando Standby','metric_definitions':['Conteggio = somma letture status normalizzato del tipo nel minuto; non bottiglie certificate'],'filters':['Stessa testina e periodo della figura corrente; nessun fill dei gap']}})
        md(outcomeid+'_text','### Gli esiti nello stesso intervallo\n\nQuesti conteggi mantengono separati Standby e gli altri status. Sono letture, non numero di guasti. I minuti senza esposizione non vengono riempiti con zeri. Il confronto serve a vedere anche gli esiti che compaiono senza un segnale S1, non soltanto gli esempi favorevoli.')
        chart(outcomeid,'Status macchina — '+m+' '+h,outcome,'Tempo sorgente',['Altri status non OK','Solo Standby'],outcomeid,'bar','Conteggi per minuto civile osservato, nel medesimo intervallo di S1; nessun significato di guasto certificato.')
    feature=pd.DataFrame(feature_rows);feature.to_csv(OUT/'case_features.csv',index=False)
    if len(feature):
        sources.append({'id':'feature','label':'CORE4 nei casi e nei riferimenti','path':rel(OUT/'case_features.csv'),'query':{'engine':'DuckDB','language':'SQL','sql':f"SELECT * FROM read_csv_auto('{rel(OUT/'case_features.csv')}')",'tables_used':[rel(OUT/'case_features.csv')],'description':'Mediane delle tre anchor al punto decisionale e quantili del riferimento F','metric_definitions':['Mediana segnale = mediana anchor fra t-120 e t; riferimento = fit originale F'],'filters':['Casi selezionati nel catalogo illustrativo']}})
        feature['Confronto']=feature.apply(lambda r:f"{r['Mediana segnale']:.5g} vs {r['Mediana riferimento']:.5g} [{r['P10 riferimento']:.5g}, {r['P90 riferimento']:.5g}]",axis=1)
        md('features_text','## Le quattro misure si leggono nella propria unità\n\nLa tabella confronta il livello al punto decisionale con mediana e fascia P10–P90 del fit. Le misure hanno unità diverse e non vanno sommate o confrontate come ampiezze equivalenti. La fascia descrive variabilità osservata, non un limite fisico di errore.')
        feature['Identità']=feature.Caso+' '+feature.Macchina+' '+feature.Testina+' '+feature.Misura
        table('feature_table','CORE4: segnale vs riferimento [P10, P90]',feature,['Identità','Confronto'],'feature','Identità')
    md('calibration_text','## Calibrazione automatica: primi dati validi, non settimana migliore\n\nLa proposta è raccogliere le finestre **in ordine cronologico**, anche separate da stop, con un budget dichiarato. Prima si stima il riferimento individuale; poi, su finestre distinte, si calibra la soglia. Una singola testina che devia non deve trascinare il proprio riferimento. La componente comune si tratta sul segnale, come F, non alzando automaticamente la Q99.\n\nIl prossimo replay proposto confronta budget 200/300/600 per testina, senza scegliere la durata in base agli errori futuri. Si conservano anche i prefissi sfavorevoli: niente salto al periodo più tranquillo. Scala degenerata o supporto insufficiente restano N/D. La ricalibrazione successiva deve iniziare **in shadow**, mostrando le decisioni che cambierebbe senza applicarle.\n\nQuesta è una specifica salvata, **non una nuova calibrazione già validata**. I vecchi tentativi hanno mostrato che rolling libera può assorbire deviazioni e che stabilità iniziale non garantisce stabilità futura. Non riproponiamo quelle politiche come se fossero già risolte.','calibration')
    md('limits','## Che cosa non dimostra ancora la prova\n\nGli status sono esiti descrittivi, non guasti confermati. I minuti sono esposizione osservata a bucket: la perdita di dati può essere indistinguibile da una pausa e resta una limitazione. Ricetta, velocità e temperatura non sono appaiate; stessa testina e volumi non eliminano questi fattori. Il bootstrap per testina è condizionato al matching. Non sono calcolate accuracy sul tappo né una probabilità di guasto; M3 e M6 restano N/D per questa coppia D/F.\n\nL’esito è la presenza di errori nell’orizzonte dopo la guardia, non necessariamente il primo errore di un episodio fisico nuovo. Eventuali esiti nei 60 secondi di guardia non entrano nella metrica. L’anticipo temporale è risolto a bucket di 10 secondi, non al singolo ciclo.\n\nI modelli pooled storici non costituiscono un replay di addestramento interamente online: questo test rende causale il momento del segnale e gli esiti successivi, non retroattivamente tutti i pesi. Il passo successivo è validare il prefisso automatico separatamente, non scegliere una soglia usando queste etichette.')
    artifact={'surface':'report','manifest':{'version':1,'title':title,'blocks':blocks,'sources':sources,'charts':charts,'tables':tables},'snapshot':{'version':1,'status':'ready','datasets':datasets},'sources':sources}
    (OUT/'artifact.json').write_text(json.dumps(artifact,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (OUT/'REPORT_QUERIES.json').write_text(json.dumps(queries,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'REPORT_NOTES.json').write_text(json.dumps({'audience':'technical','structure':'title; technical summary; definitions before quantitative evidence; findings; methodology; sensitivity; recommended calibration next step; further questions merged into limitations','notebook_omission':'Repo code-first; frozen runnable script + independent validator are source of truth','chart_contract':{'questions':['risk after signal vs control','horizon sensitivity','raw S1 vs own reference'],'families':['grouped comparison bars','S1 trace lines'],'palette':'single blue root plus neutrals; separate labeled series','sufficiency':'five machines; three prespecified horizons; minute traces with all observed points','qa':'native validator and packaged reader if MCP unavailable'},'known_reader_limitation':'Previous turn native app not exposed; HTML full QA had desktop overflow; do not assume successful delivery'},indent=2)+'\n',encoding='utf-8')
    print('REPORT',len(charts),'charts',len(tables),'tables',flush=True)
if __name__=='__main__':main()
