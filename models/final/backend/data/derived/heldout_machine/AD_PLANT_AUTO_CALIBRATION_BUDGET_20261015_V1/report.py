"""Report from new frozen-budget outputs; no edits to thesis or prior runs."""
import json
from pathlib import Path
import duckdb
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if p.name=='backend').parent
CORE=['Signal1','Signal2','Signal3','Signal4']
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def rel(p):return str(p.relative_to(ROOT)).replace('\\','/')
def rows(g):return json.loads(g.to_json(orient='records'))

def main():
    assert read(OUT/'INDEPENDENT_AUDIT.json')['status']=='PASS'
    db=duckdb.connect();queries={};sources=[]
    def query(name,sql):queries[name]=sql;return db.execute(sql).df()
    def source(name,path,description,sql=None):
        src={'id':name,'label':description,'path':rel(path)}
        if sql:src['query']={'engine':'DuckDB','language':'SQL','sql':sql,'description':'Lettura degli output del runner e dell’audit congelati; la pipeline originale è in run.py/analyze.py e il protocollo ne fissa i parametri.','tables_used':[rel(path)],'filters':['Prefissi cronologici senza selezione degli score bassi; FLAG0; nessun nuovo fit neurale'],'metric_definitions':['Alert = score rete > Q99 della policy; non guasto','Quota = conteggio / anchor qualificate scoreable della stessa popolazione','COMMON3 = medesime testina/endpoint dopo tutte le tre tarature, tre riferimenti disponibili','Banda S1 = fascia centrale98% del residuo di calibrazione per testina, non tolleranza fisica']}
        sources.append(src);return name
    frames={}
    for name in ['availability','summary','calibration_diagnostics','budget_agreement','head_metrics','day_metrics','case_candidates']:
        path=OUT/(name+'.csv')
        try:
            sql=f"SELECT * FROM read_csv_auto('{rel(path)}')";frames[name]=query(name,sql);source(name,path,name.replace('_',' '),sql)
        except duckdb.InvalidInputException:frames[name]=pd.DataFrame()
    source('protocol',OUT/'PROTOCOL.md','Protocollo prima dei risultati')
    blocks=[];charts=[];tables=[];datasets={}
    def md(i,body,src=None):
        for old,new in [('entro28giorni','entro 28 giorni'),('il70%','il 70%'),('almeno4','almeno 4'),('minimo4','minimo 4'),('reali60s','reali da 60 s'),('finestre60s','finestre da 60 s'),('finestreFLAG0','finestre FLAG0'),('statoFLAG0','stato FLAG0'),('ancheFLAG0','anche FLAG0'),('suM6','su M6'),('SuM6','Su M6'),('diM6','di M6'),('treCORE4','tre CORE4'),('empiricaq01','empirica q01'),('centrale98%','centrale al 98%'),('fallbackIQR','fallback IQR'),('fisico1/5/10%','fisico 1/5/10%'),('almeno60s','almeno 60 s'),('chiamata100%','chiamata 100%')]:
            body=body.replace(old,new)
        b={'id':i,'type':'markdown','body':body}
        if src:b['sourceId']=src
        blocks.append(b)
    def chart(i,title,g,x,y,src,description,kind='bar'):
        datasets[i]=rows(g);charts.append({'id':i,'title':title,'dataset':i,'sourceId':src,'source':next(s for s in sources if s['id']==src),'type':kind,'layout':'full','description':description,'showDescription':True,'palette':{'kind':'identity','name':'blue'},'encodings':{'x':{'field':x},'y':{'fields':y}}});blocks.append({'id':i+'_block','type':'chart','chartId':i})
    def table(i,title,g,columns,src,sort):
        datasets[i]=rows(g);tables.append({'id':i,'title':title,'dataset':i,'sourceId':src,'source':next(s for s in sources if s['id']==src),'defaultSort':{'field':sort,'direction':'asc'},'columns':[{'field':c,'label':c} for c in columns]});blocks.append({'id':i+'_block','type':'table','tableId':i})
    a=frames['availability'];s=frames['summary'];d=frames['calibration_diagnostics'];agree=frames['budget_agreement']
    available=int(a.status.eq('AVAILABLE_PROVISIONAL').sum());diag=d.loc[d.reference_budget.eq(d.calibration_budget)] if len(d) else d
    stable=int(diag.stability_gate.sum()) if len(diag) else 0
    available_by_budget={int(b):int(g.status.eq('AVAILABLE_PROVISIONAL').sum()) for b,g in a.groupby('budget')}
    availability_sentence='; '.join(f'B{b}: {available_by_budget.get(b,0)}/10 segmenti' for b in [200,300,600])
    compared=s.loc[s.scope.eq('COMMON3')&s.reference_budget.eq(s.calibration_budget)].copy() if len(s) else s
    fixed_agreement=agree.loc[agree.left.eq('R600Q200')&agree.right.eq('R600Q600')] if len(agree) else agree
    max_fixed_change=float(((fixed_agreement.right_only-fixed_agreement.left_only)/fixed_agreement.n*100).abs().max()) if len(fixed_agreement) else None
    quantitative_summary=f'**Disponibilità:** {availability_sentence}. La sola disponibilità non dimostra copertura completa delle testine o stabilità.'
    if max_fixed_change is not None:
        quantitative_summary+=f' A riferimento R600 invariato, passare da Q200 a Q600 modifica la quota di alert fino a **{max_fixed_change:.2f} punti percentuali** sulla popolazione appaiata: cambia il giudizio, non il dato né i pesi.'
    if len(compared):
        finite_band=compared.inside_band_pct.dropna()
        if len(finite_band):quantitative_summary+=f' Nei confronti comuni, i tag S1 entro la propria fascia di calibrazione vanno dal **{finite_band.min():.1f}% al {finite_band.max():.1f}%** dei tag con fascia disponibile. Questo diagnostica la coerenza della lettura individuale, non certifica falsi positivi.'
        disagreement=compared.loc[compared.alerts.gt(0)].tag_disagreement/compared.loc[compared.alerts.gt(0)].alerts*100
        if len(disagreement):quantitative_summary+=f' I due tag di attribuzione a S1 discordano nello **{disagreement.min():.1f}–{disagreement.max():.1f}%** degli alert totali: cambiare soltanto il nome della feature dominante non spiega la maggior parte delle differenze.'
    title='Calibrazione automatica e severità di S1'
    md('title','# '+title)
    aux=d.loc[d.reference_budget.ne(d.calibration_budget)&d.stability_gate] if len(d) else d
    aux_text=f' Fra i {len(d)-len(diag)} controlli aggiuntivi a riferimento R600 fisso, {len(aux)} supera il solo gate descrittivo; non è una regola generale.'
    md('summary',f'## Sintesi tecnica\n\nLa regola produce **{available} tarature primarie provvisorie sulle {len(a)} combinazioni segmento–budget** richieste, con uguale budget per riferimento e soglia. Sono state considerate tutte le sette macchine, senza cercare settimane migliori. Tra queste {available} tarature primarie disponibili, **{stable}** soddisfano tutti i controlli descrittivi di stabilità fissati prima dei risultati.{aux_text} Nessuna policy viene adottata.\n\nIl confronto serve a separare tre effetti: riferimento iniziale, durata della calibrazione e interpretazione degli alert su S1. **Meno alert non significa modello migliore.** Una deviazione dalla S1 abituale è una segnalazione statistica, non un errore di tappatura confermato. Rete e pesi sono invariati; nessun documento della tesi è stato modificato.')
    md('findings','## Non abbiamo ancora una taratura universale\n\n'+quantitative_summary+'\n\nM3 non raccoglie abbastanza anchor pulite nel primo intervallo. SuM6 il riferimento di S1 può essere disponibile, ma le altre coordinate impediscono la calibrazione completa. Questi limiti vanno risolti separatamente dalla severità degli alert: non li corregge una soglia più permissiva.')
    md('definition','## Che cosa significano 200, 300 e 600 finestre\n\nIl budget è per testina: prima B finestre per il riferimento, poi B distinte per la soglia, entro28giorni civili dal primo segmento documentato. La raccolta si ferma al primo momento in cui il70% delle testine raggiunge il budget; la taratura richiede il70% delle testine con riferimenti validi, almeno4. Non si cercano giorni consecutivi, valori piccoli o settimane stabili.\n\nSi usano finestre reali60s, statoFLAG0 pulito, supporto e unità del preprocessing concordato. MAD nulla resta N/D. Tutte le anchor FLAG0 future ammissibili vengono considerate nel segmento; il confronto a tre usa la stessa popolazione dopo l’ultima taratura. Il resto resta nei risultati propri e nell’audit, non diventa normale.','protocol')
    availability=a.copy();availability['Budget']=availability.budget.astype(str);availability['Esito']=availability.apply(lambda r:f"{r.status}; {int(r.heads)}/{int(r.expected_heads)} testine",axis=1)
    pivot=availability.pivot(index='epoch',columns='Budget',values='Esito').reset_index()
    table('availability_table','Disponibilità delle tre tarature',pivot,['epoch',*[x for x in ['200','300','600'] if x in pivot]],'availability','epoch')
    onboarding_support=[]
    for path in sorted((OUT/'epochs').glob('*/onboarding_windows.parquet')):
        sql=f"""SELECT head, count_if(anchor) AS anchor_totali,
            count_if(anchor AND fit_allowed AND flag0_rows>0 AND flag1_rows=0 AND own_ok=n
            AND NOT warmup AND NOT boundary AND NOT ambiguous
            AND Signal1_count>=minimum_readings AND Signal2_count>=minimum_readings
            AND Signal3_count>=minimum_readings AND Signal4_count>=minimum_readings
            AND isfinite(Signal1) AND isfinite(Signal2) AND isfinite(Signal3) AND isfinite(Signal4)) AS anchor_qualificate
            FROM read_parquet('{rel(path)}') GROUP BY head ORDER BY head"""
        raw_support=query('onboarding_'+path.parent.name,sql)
        onboarding_support.append({'Segmento':path.parent.name,'Testine':len(raw_support),'Anchor grezze per testina (min–max)':f'{int(raw_support.anchor_totali.min())}–{int(raw_support.anchor_totali.max())}','Anchor qualificate per testina (min–max)':f'{int(raw_support.anchor_qualificate.min())}–{int(raw_support.anchor_qualificate.max())}'})
    if onboarding_support:
        support_data=pd.DataFrame(onboarding_support);support_file=OUT/'onboarding_support_summary.csv';support_data.to_csv(support_file,index=False)
        sql=f"SELECT * FROM read_csv_auto('{rel(support_file)}')";query('onboarding_support',sql);source('onboarding_support',support_file,'Supporto delle prime 4 settimane, tutti i segmenti',sql)
        md('initial_support','## Perché alcuni avvii restano N/D\n\nLa presenza di letture non garantisce abbastanza finestreFLAG0 pulite. Qui si contano le anchor prima e dopo i requisiti della pipeline, senza usare lo score della rete. Il requisito è per testina, non un totale ottenuto sommando testine diverse. Quando manca il supporto non scegliamo un mese migliore; questo è un limite della regola di avvio, non una dichiarazione che l’intero storico sia inutilizzabile.','onboarding_support')
        table('onboarding_support_table','Disponibilità iniziale prima della normalizzazione',support_data,list(support_data.columns),'onboarding_support','Segmento')
    support_parts=[]
    for path in sorted((OUT/'epochs').glob('*/reference_support.csv')):
        part=pd.read_csv(path)
        if len(part): support_parts.append(part)
    if support_parts:
        support=pd.concat(support_parts,ignore_index=True)
        support['both_valid']=support.sig1_valid & support.other_valid
        support_table=support.groupby(['epoch','budget'],as_index=False).agg(testine_attese=('head','size'),s1_valida=('sig1_valid','sum'),altre_CORE3_valide=('other_valid','sum'),riferimenti_completi=('both_valid','sum'))
        support_path=OUT/'reference_support_summary.csv';support_table.to_csv(support_path,index=False)
        sql=f"SELECT * FROM read_csv_auto('{rel(support_path)}')";query('reference_support_summary',sql);source('reference_support_summary',support_path,'Supporto dei riferimenti, non soltanto disponibilità della soglia',sql)
        md('coverage_warning','## Una soglia disponibile non copre necessariamente tutte le testine\n\nLa raccolta del riferimento richiede il70% delle testine attese. Dopo la verifica delle scale, però, la soglia richiede il70% dei riferimenti completi, con minimo4: alcune testine possono rimanere N/D per MAD nulla o per altre coordinate mancanti. La tabella distingue questi due livelli. Un esito provvisorio non dimostra quindi trasferibilità all’intera macchina; le testine escluse dal calcolo non sono dichiarate sane.','reference_support_summary')
        table('reference_support_table','Testine con riferimenti completi',support_table,['epoch','budget','testine_attese','s1_valida','altre_CORE3_valide','riferimenti_completi'],'reference_support_summary','epoch')
        m6=[]
        for b in [200,300,600]:
            path=OUT/'epochs/M6_PROVISIONAL_U00'/f'R{b}'/'peer.json'
            if not path.exists():continue
            state=read(path);current=read(path.parent/'current.json')
            entry={'Budget':b,'S1 F':sum(x is not None for x in current['residual_references'].values())}
            entry.update({feature:sum(refs.get(feature) is not None for refs in state['references'].values()) for feature in CORE[1:]})
            m6.append(entry)
        if m6:
            m6=pd.DataFrame(m6);path=OUT/'m6_reference_coordinates.csv';m6.to_csv(path,index=False)
            sql=f"SELECT * FROM read_csv_auto('{rel(path)}')";query('m6_reference_coordinates',sql);source('m6_reference_coordinates',path,'M6: riferimenti validi per singola coordinata',sql)
            md('m6_coordinates','## M6: distinguere S1 dalle altre coordinate\n\nQui il riferimento di S1 F e quelli delle altre treCORE4 sono controllati separatamente. S1 disponibile non basta se una delle altre coordinate ha MAD nulla, riferimento assente o supporto insufficiente. La rete congelata richiede tutte e quattro: aumentare soltanto la Q99 non risolve ingressi N/D. Non introduciamo un fallbackIQR o un valore artificiale di scala. Questa è una prova sulla prima fase disponibile diM6, non su un successivo periodo scelto come migliore.','m6_reference_coordinates')
            table('m6_coordinates_table','M6 — testine con riferimento valido per coordinata',m6,list(m6.columns),'m6_reference_coordinates','Budget')
    common=s.loc[s.scope.eq('COMMON3')&s.reference_budget.eq(s.calibration_budget)].copy() if len(s) else s
    if len(common):
        md('comparison','## Le quote si confrontano sullo stesso futuro\n\nLe barre usano esclusivamente le anchor scoreable comuni alle tre normalizzazioni, successive a tutte le tarature. Per questo sono confrontabili internamente allo stesso segmento. Non rappresentano accuratezza né veri falsi positivi: ancheFLAG0 può contenere comportamenti non descritti dallo status. Una differenza può dipendere dal centro, dalla scala o dalla Q99; il confronto a riferimento fisso sotto isola quest’ultima.','summary')
        g=common.pivot(index='epoch',columns='reference_budget',values='alert_pct').reset_index().rename(columns={200:'B200 (%)',300:'B300 (%)',600:'B600 (%)'})
        chart('common_rates','Segnalazioni neurali nel futuro comune',g,'epoch',[c for c in ['B200 (%)','B300 (%)','B600 (%)'] if c in g],'summary','Percentuale di anchor FLAG0 comuni; segmenti con almeno una policy N/D non hanno un confronto a tre.')
        exact=common.copy();exact['Campione']=exact.apply(lambda r:f"{int(r.n)} scoreable / {int(r.qualified_anchors)} qualificate ({r.coverage_pct:.1f}%)",axis=1);exact['Risultato']=exact.apply(lambda r:f"B{int(r.reference_budget)}: {r.alert_pct:.2f}% alert; {r.sig1_pct:.2f}% tag S1",axis=1)
        table('counts','Campione comune e segnalazioni',exact,['epoch','Risultato','Campione'],'summary','epoch')
    md('fixed_reference','## Una soglia diversa può cambiare il giudizio senza cambiare il dato\n\nR600Q200, R600Q300 e R600Q600 usano identiche normalizzazioni e identici score: cambia soltanto quante prime finestre calibrano la Q99. È il confronto più diretto per vedere se eravamo troppo severi nella taratura. Nei confronti R200Q200/R300Q300/R600Q600 cambiano invece anche i parametri del riferimento; i due effetti non vanno confusi. Non scegliamo una policy perché fa sparire segnalazioni.','protocol')
    if len(d):
        fixed=d.loc[d.reference_budget.eq(600)].pivot(index='epoch',columns='calibration_budget',values='threshold').reset_index()
        for b in [200,300]:
            if b in fixed and 600 in fixed:fixed[f'Q{b}/Q600']=fixed[b]/fixed[600]
        fields=[c for c in ['Q200/Q600','Q300/Q600'] if c in fixed]
        if len(fixed) and fields:chart('threshold_ratio','Soglie relative con riferimento R600 fisso',fixed,'epoch',fields,'calibration_diagnostics','Rapporto delle soglie dello stesso score; 1 significa stessa Q99, non soglia corretta.')
        quality=d.copy();quality['Policy']=quality.policy;quality['Supporto']=quality.apply(lambda r:f"{int(r.calibration_heads)} testine, {int(r.calibration_rows)} anchor, {int(r.calibration_days)} date",axis=1)
        quality['Stabilità']=quality.apply(lambda r:f"CV seed {r.seed_cv*100:.1f}%; IC/data {r.day_relative_ci_width*100:.1f}%" if pd.notna(r.day_relative_ci_width) else f"CV seed {r.seed_cv*100:.1f}%; IC/data N/D",axis=1)
        quality['Gate']=quality.stability_gate.map({True:'passa solo stabilità descrittiva',False:'non supera tutti i controlli'})
        md('uncertainty','## Una taratura disponibile può essere ancora incerta\n\nCV fra soglie dei seed, bootstrap per data/ora e leave-one-head/day-out misurano aspetti diversi. Con una sola data, l’incertezza fra giorni è N/D; un bootstrap sulle ore di quella data non la sostituisce. Gli intervalli sono condizionati alla rappresentazione stimata, non comprendono tutta l’incertezza dei centri e delle scale. Anche un gate superato non dimostra sensibilità ai guasti.','calibration_diagnostics')
        table('quality','Supporto e stabilità della calibrazione',quality,['epoch','Policy','Supporto','Stabilità','Gate'],'calibration_diagnostics','epoch')
        timing=diag.copy()
        timing['Budget']=timing.reference_budget.astype(int)
        timing['Fine riferimento']=pd.to_datetime(timing.fit_last,unit='s').dt.strftime('%d/%m/%Y %H:%M')
        timing['Soglia disponibile']=pd.to_datetime(timing.calibration_last,unit='s').dt.strftime('%d/%m/%Y %H:%M')
        timing['Giorni civili dall’avvio']=timing.duration_days.round(2)
        timing['Date di calibrazione']=timing.calibration_days.astype(int)
        md('timing_text','## Quanto tempo serve davvero\n\nB è un conteggio di finestre valide della singola testina, non un numero di giorni consecutivi. Stop e finestre non qualificate allungano il tempo civile. La tabella usa il tempo registrato nei dati, senza assumere un fuso; la soglia può essere applicata soltanto alle anchor successive di almeno60s. Il prefisso non viene scelto a posteriori per ridurre gli alert.','calibration_diagnostics')
        table('timing_table','Tempi della raccolta automatica',timing,['epoch','Budget','Fine riferimento','Soglia disponibile','Giorni civili dall’avvio','Date di calibrazione'],'calibration_diagnostics','epoch')
    md('current','## Alto o basso: rispetto a che cosa?\n\nLa S1 non viene confrontata con un valore universale né con S1 assoluta delle altre testine. F usa il livello e la MAD propri della testina; sottrae soltanto il movimento comune concorde degli altri peer. Un riferimento molto stretto può trasformare un piccolo scostamento grezzo in uno z alto. Ciò dimostra rarità rispetto al prefisso, non gravità fisica.\n\nIl tag usato finora richiede alert neurale totale e S1 con massimo|z| degli ingressi. Non è automaticamente la misura che la rete ricostruisce peggio. Il secondo tag confronta gli errori di ricostruzione per feature: anch’esso è descrittivo, non causale. Gli alert totali non vengono modificati.','protocol')
    if len(common):
        direction=common.copy();direction['Budget']=direction.reference_budget.astype(int)
        direction['Tag S1 alti']=direction.positive_sig1_tags.astype(int);direction['Tag S1 bassi']=direction.negative_sig1_tags.astype(int)
        direction['Scostamento assoluto mediano (grezzo)']=direction.delta_abs_median_raw
        direction['Scostamento relativo mediano (%)']=direction.delta_pct_median.round(2)
        md('direction_text','## Direzione e dimensione degli scostamenti di S1\n\nAlto/basso significa sopra/sotto il livello individuale atteso, già corretto per lo spostamento comune accettato. Le ampiezze si riferiscono solo ai tag S1 e sono espresse nell’unità registrata: segmenti o macchine diversi non sono confrontabili in ampiezza senza unità documentate. La percentuale usa il valore atteso della stessa testina e non è calcolata se prossimo a zero. Non fissiamo un limite fisico1/5/10%.','summary')
        table('direction_table','Segno e ampiezza dei tag S1 nel futuro comune',direction,['epoch','Budget','Tag S1 alti','Tag S1 bassi','Scostamento assoluto mediano (grezzo)','Scostamento relativo mediano (%)'],'summary','epoch')
        band=common.pivot(index='epoch',columns='reference_budget',values='inside_band_pct').reset_index().rename(columns={200:'B200 (%)',300:'B300 (%)',600:'B600 (%)'})
        md('band_text','## Alert S1 ancora dentro la fascia storica individuale\n\nLa figura conta quanti tag S1 ricadono nella fascia empiricaq01–q99 del residuo della stessa testina in calibrazione, fra quelli per cui tale fascia è disponibile. È una fascia centrale98%, non la Q99 dello score di rete e non una tolleranza fisica. Una quota alta suggerisce di verificare severità o attribuzione; una relazione multivariata insolita può comunque generare un alert legittimo dentro la fascia. Non sono falsi positivi certificati.','summary')
        chart('band_rates','Tag S1 entro la fascia empirica individuale',band,'epoch',[c for c in ['B200 (%)','B300 (%)','B600 (%)'] if c in band],'summary','Percentuale dei tag S1 con fascia disponibile, non percentuale di tutti gli alert né accuracy.')
        tag=common.copy();tag['Divergenza (%)']=np.where(tag.alerts>0,tag.tag_disagreement/tag.alerts*100,np.nan)
        tag=tag.pivot(index='epoch',columns='reference_budget',values='Divergenza (%)').reset_index().rename(columns={200:'B200 (%)',300:'B300 (%)',600:'B600 (%)'})
        md('attribution_text','## Due attribuzioni diverse possono spiegare parte del problema\n\nLa figura misura, fra tutti gli alert neurali, quante volte i due tag su S1 non coincidono. Se la divergenza è alta, dire che la rete ha trovato un problema di S1 perché|z| è massimo è una lettura troppo forte. Non prova però che lo score totale sia sbagliato: occorre distinguere segnalazione e spiegazione.','summary')
        chart('attribution','Disaccordo fra tag per ingresso e per ricostruzione',tag,'epoch',[c for c in ['B200 (%)','B300 (%)','B600 (%)'] if c in tag],'summary','Percentuale degli alert totali con tag S1 diverso; zero alert -> N/D, non accordo perfetto.')
    if len(agree):
        ag=agree.copy();ag['Confronto']=ag.left+' / '+ag.right;ag['Decisioni']=ag.apply(lambda r:f"Jaccard {r.jaccard:.3f}; {int(r.left_only)} solo sinistra, {int(r.right_only)} solo destra" if pd.notna(r.jaccard) else 'Jaccard N/D — nessun alert nella unione',axis=1)
        md('agreement_text','## Accordo sulle decisioni, non soltanto valore della soglia\n\nIl Jaccard usa gli alert condivisi diviso l’unione, sulla popolazione appaiata. Ogni coppia usa le finestre scoreable comuni alle due policy, dopo tutte le tarature del segmento: il campione può quindi essere più ampio del confronto a tre. Il conteggioN è salvato con ogni confronto. L’accordo su tutti i normali può risultare alto anche con alert molto diversi: per questo sono riportati entrambi negli output. Una unione vuota non viene chiamata100% di Jaccard.','budget_agreement')
        table('agreement_table','Accordo tra budget',ag,['epoch','Confronto','Decisioni'],'budget_agreement','epoch')
    cases=frames['case_candidates']
    chosen=cases.sort_values(['machine','epoch','policy','endpoint']).drop_duplicates('machine').head(4) if len(cases) else cases
    feature_rows=[]
    for i,case in enumerate(chosen.itertuples()):
        folder=OUT/'epochs'/case.epoch;ep=int(case.endpoint);trace=None
        for b in [200,600]:
            paths=[p for p in (folder/'scores'/f'R{b}').glob('*.parquet') if abs((pd.Timestamp(p.stem)-pd.Timestamp(str(case.day))).days)<=1]
            if not paths:continue
            g=pd.concat([pd.read_parquet(p,columns=['head','endpoint',*CORE,'sig1_expected_raw','sig1_raw_z']) for p in paths],ignore_index=True)
            g=g.loc[g['head'].eq(case.head)&g.endpoint.between(ep-7200,ep+7200)].sort_values('endpoint')
            if len(g)<8:
                g=pd.concat([pd.read_parquet(p,columns=['head','endpoint',*CORE,'sig1_expected_raw','sig1_raw_z']) for p in paths],ignore_index=True)
                g=g.loc[g['head'].eq(case.head)].sort_values('endpoint')
            part=g[['endpoint','Signal1','sig1_expected_raw']].rename(columns={'sig1_expected_raw':f'Atteso B{b}'})
            if trace is None:trace=part
            else:trace=trace.merge(part.drop(columns='Signal1'),on='endpoint',how='left',validate='1:1')
        if trace is None or trace.empty:continue
        trace['Tempo sorgente']=pd.to_datetime(trace.endpoint,unit='s').dt.strftime('%d/%m %H:%M')
        trace['S1 registrata']=trace.Signal1
        tracepath=OUT/f'case_{i}_trace.parquet';trace.to_parquet(tracepath,index=False)
        sql=f"SELECT * FROM read_parquet('{rel(tracepath)}') ORDER BY endpoint";trace=query('case_'+str(i),sql);src=source('case_'+str(i),tracepath,f'{case.machine} {case.head} S1 in unità registrate',sql)
        gaps=[]
        for j in range(1,len(trace)):
            if trace.endpoint.iloc[j]-trace.endpoint.iloc[j-1]>60:
                t=int(trace.endpoint.iloc[j-1])+60
                gaps.append({'endpoint':t,'Tempo sorgente':pd.to_datetime(t,unit='s').strftime('%d/%m %H:%M')})
        if gaps:trace=pd.concat([trace,pd.DataFrame(gaps)],ignore_index=True).sort_values('endpoint')
        stamp=pd.to_datetime(ep,unit='s').strftime('%d/%m/%Y %H:%M')
        md(f'case_text_{i}',f'## {case.machine} {case.head} — {stamp}\n\nCaso illustrativo scelto automaticamente fra i tag S1 dentro la fascia di calibrazione: prima la testina con più casi di questo tipo, poi il primo orario. Nel punto scelto il dato è **{case.raw_sig1:.6g}**, l’atteso **{case.expected:.6g}**, con z **{case.z_sig1:.3g}**. Questi numeri non stabiliscono una tolleranza fisica. Le curve confrontano il medesimo dato con i livelli attesi dai diversi budget, in unità originali, senza×1000 o2,65. Il fuso non viene assunto.','case_candidates')
        chart('case_chart_'+str(i),'S1 e livelli attesi — '+case.machine+' '+case.head,trace,'Tempo sorgente',['S1 registrata',*[k for k in ['Atteso B200','Atteso B600'] if k in trace]],src,'Mediane di finestre60s. Unità del dato registrato non certificata; non campioni istantanei.','line')
        onboarding=pd.read_parquet(folder/'onboarding_windows.parquet');selected=pd.read_parquet(folder/'R200/reference_selection.parquet')
        fit=onboarding.merge(selected[['head','endpoint']],on=['head','endpoint'],validate='1:1')
        fit=fit.loc[fit['head'].eq(case.head)]
        signalpath=folder/'scores'/f'R{int(case.policy.split("Q")[0][1:])}'/(str(case.day)+'.parquet')
        signal=pd.read_parquet(signalpath)
        signal=signal.loc[signal['head'].eq(case.head)&signal.endpoint.eq(ep)].iloc[0]
        for feature in CORE:
            fval=fit[feature]
            feature_rows.append({'Caso':case.machine+' '+case.head,'Misura':feature,'Dato segnalato':f'{signal[feature]:.5g}','Riferimento B200':f'{fval.median():.5g} [{fval.quantile(.1):.5g}; {fval.quantile(.9):.5g}]','Nota':'Mediana e fascia P10–P90 grezze; unità registrata'})
    if feature_rows:
        md('raw_features','## Le CORE4 conservano valori grezzi e riferimenti\n\nLa tabella mostra il riferimento grezzo dei casi illustrativi. Le quattro misure non hanno unità confrontabili e non vanno sommate come scostamenti equivalenti. La fascia osservata descrive i dati del prefisso, non certifica normalità fisica.')
        feature=pd.DataFrame(feature_rows);feature.to_csv(OUT/'case_raw_reference.csv',index=False);sql=f"SELECT * FROM read_csv_auto('{rel(OUT/'case_raw_reference.csv')}')";query('case_raw_reference',sql);source('case_raw_reference',OUT/'case_raw_reference.csv','Riferimenti grezzi dei casi',sql)
        table('raw_reference_table','Valori e riferimenti CORE4 nei casi illustrativi',feature,['Caso','Misura','Dato segnalato','Riferimento B200'],'case_raw_reference','Caso')
    md('limits','## Che cosa possiamo decidere e che cosa no\n\nLa prova verifica se una procedura di raccolta limitata e ripetibile produce riferimenti/soglie sufficientemente stabili. Non certifica che i primi dati rappresentino una macchina sana: un difetto già presente all’avvio può diventare riferimento. La fase iniziale diM6 è mantenuta, non sostituita con una settimana tranquilla. N/D non equivale a macchina sana o rete inefficace.\n\nI pesi comuni sono quelli già addestrati e possono usare dati successivi al calendario dell’onboarding simulato: è un replay della taratura, non un sistema integralmente online all’epoca. Ricette, temperatura e manutenzione possono cambiare anche con peer; una fascia storica non distingue sempre queste cause. Nessun esito ispettore entra nel fit/calibrazione. Non abbiamo una soglia fisica di S1 o coppia che certifichi guasti.')
    md('next_steps','## Il prossimo passo non è alzare indiscriminatamente la soglia\n\nNon adottiamo una delle tre durate come regola universale. Il solo budget non garantisce copertura, diversità temporale o stabilità della coda; il confronto a R600 fisso mostra inoltre quanto cambia il giudizio senza cambiare la lettura.\n\nPer una futura variante da preregistrare, i punti da affrontare sono:\n\n- una raccolta cronologica con un controllo esplicito della copertura per testina e della rappresentatività del prefisso, senza cercare il mese con meno alert;\n- una spiegazione di S1 che mostri livello atteso, scostamento grezzo, direzione, durata e coerenza con le altre misure: l’alert statistico non diventa automaticamente errore;\n- il trattamento generale delle coordinate degeneri, distinto dalla Q99: è il blocco incontrato suM6.\n\nQuesti sono punti da sperimentare, non correzioni già validate. Non riadottiamo automaticamente precedenti regole di arresto, non allentiamo le scale MAD e non cambiamo la rete per far sparire segnalazioni. La pipeline operativa e i documenti della tesi restano invariati.')
    for c in charts:
        if c['type']=='line':
            c['settings']={'categoryLabelPolicy':'truncate'}
            c['xAxisTitle']='Orario del dato';c['yAxisTitle']='S1 [unità registrata]'
        else:
            c['xAxisTitle']='Segmento di macchina'
            c['yAxisTitle']={'common_rates':'Finestre segnalate (%)','threshold_ratio':'Rapporto Q/Q600','band_rates':'Tag S1 nella fascia (%)','attribution':'Alert discordanti (%)'}[c['id']]
    artifact={'surface':'report','manifest':{'version':1,'title':title,'sources':sources,'blocks':blocks,'charts':charts,'tables':tables},'snapshot':{'version':1,'status':'ready','datasets':datasets},'sources':sources}
    (OUT/'artifact.json').write_text(json.dumps(artifact,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    (OUT/'REPORT_QUERIES.json').write_text(json.dumps(queries,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    (OUT/'REPORT_NOTES.json').write_text(json.dumps({'audience':'technical','structure':'summary; definitions before comparisons; support; reference-vs-threshold; uncertainty; severity/attribution; cases; limitations and next steps','code_first':'Frozen runnable runner + independent audit, notebook not source of truth per AGENTS','chart_contract':{'comparison':'epoch by budget on COMMON3 only','threshold':'fixed R600 isolates Q changes','severity':'fraction of S1-tags within own empirical98% band; not FP','attribution':'input-max-z vs reconstruction-max contribution, not causal','case_traces':'same original-unit measurements against B200/B600 expected levels','palette':'blue root plus neutrals, labeled series; bars zero based','qa':'native artifact validation and selected reader; HTML only if native unavailable'}},indent=2)+'\n',encoding='utf-8')
    print('REPORT',len(charts),'charts',len(tables),'tables',flush=True)
if __name__=='__main__':main()
