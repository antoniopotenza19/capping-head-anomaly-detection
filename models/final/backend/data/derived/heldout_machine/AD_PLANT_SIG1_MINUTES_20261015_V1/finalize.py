"""Read-only source recheck, and sealing of the new run only."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import UTC,datetime
import hashlib
import json
from pathlib import Path
import pandas as pd

OUT=Path(__file__).resolve().parent
ROOT=next(p for p in OUT.parents if p.name=='backend').parent
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def dump(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2,allow_nan=False)+'\n',encoding='utf-8')
def sha(p):
    with Path(p).open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
def raw():
    f=read(OUT/'FREEZE.json'); root=Path(f['rawroot']); items=read(OUT/'RAW_MANIFEST.json')
    def check(x):return str(x['path']),sha(root/x['path'])==x['sha256']
    checks=[]
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i,x in enumerate(pool.map(check,items)):
            checks.append(x)
            if i%4000==0:print('RAW_RECHECK',i+1,'/',len(items),flush=True)
    errors=[p for p,ok in checks if not ok]
    dump(OUT/'RAW_POSTCHECK.json',{'at':datetime.now(UTC).isoformat(),'status':'PASS' if not errors else 'FAIL','files':len(items),'changed':errors})
    assert not errors,errors

def close():
    assert not (OUT/'COMPLETE.json').exists()
    f=read(OUT/'FREEZE.json')
    for cat in ('inputs','protected'):
        for p,h in f[cat].items():assert sha(ROOT/p)==h,p
    for name in ('RAW_QA.json','RAW_POSTCHECK.json','VALIDATION.json','INDEPENDENT_AUDIT.json'):
        assert read(OUT/name)['status']=='PASS',name
    assert read(OUT/'HTML_QA.json')['structure']['ok']
    summary=pd.read_csv(OUT/'summary.csv')
    main=summary.loc[summary.branch.eq('f')&summary.error_type.eq('WITHOUT_STANDBY')&summary.sensitivity.eq('ALL')]
    lines=['# S1: prova sui minuti — risultato descrittivo','',
      'COMPLETE_DESCRIPTIVE_ONLY / KEEP_PILOT. Nessun fit, soglia, normalizzazione, documento tesi o raw modificato.',
      '', '## Risultato', '',
      'M0 conserva un’associazione temporale positiva tra alert S1 ed esiti successivi. Non emerge una capacità di anticipo generale sulle cinque macchine. F resta sperimentale. Questo test non dimostra che F sia migliore di D: i campioni appaiati sono diversi.', '',
      '| Macchina | Orizzonte osservato | Coppie | Esito dopo alert | Dopo controllo | Delta pp [IC95%] |',
      '|---|---:|---:|---:|---:|---:|']
    for r in main.itertuples():lines.append(f'| {r.machine} | {r.horizon} min | {r.pairs} | {r.risk_signal:.2f}% | {r.risk_control:.2f}% | {r.delta_pp:+.2f} [{r.ci_low:+.2f}; {r.ci_high:+.2f}] |')
    lines += ['', '## Lettura corretta', '',
      '- M0, F, 60 min: 14/258 orizzonti con esiti dopo alert contro 7/258 controlli. 23 contro 12 letture con status senza Standby; 0,543 contro 0,283 esiti ogni 10.000 letture. Anticipo mediano al primo bucket positivo, fra i soli 14 casi positivi: 23,17 minuti osservati. Non è un orizzonte garantito né primo guasto fisico.',
      '- M0 senza la testina con più letture di errore (H05, pari a H09 a 6 ciascuna): delta +2,62 pp, IC [0,00; 7,37]. Il segnale non è sostenuto soltanto da H09, ma l’incertezza resta.',
      '- M1/M2/M5 a 60 min: zero esiti del tipo in entrambi i gruppi, non prova di rischio zero. M5 ha solo 29 coppie F su 1.787 episodi passati al washout: il matching è molto selettivo, non rappresenta tutti gli alert.',
      '- M4 F a 60 min: zero orizzonti positivi dopo alert contro uno nei controlli. Nessuna evidenza favorevole generalizzabile.',
      '- Con Standby i campioni sono diversi e le quote alte in molte macchine; nessuna selezione della definizione più favorevole. Tutte le varianti sono in summary.csv.',
      '- 60 minuti osservati non sono 60 minuti civili. Il clock conta bucket qualificati di 10 s e si ferma nei gap; futuro completo entro 24 ore, altrimenti censura. La sensibilità gap massimo30s a 60min F senza Standby lascia solo 3 coppie M2 e nessuna nelle altre macchine: non c’è supporto per una validazione su produzione ininterrotta.',
      '- La guardia60s è esclusa dal conteggio futuro. L’esito non è necessariamente l’inizio di un nuovo episodio fisico. Risoluzione temporale10s; date/orari sorgente senza conversione di fuso.',
      '', '## Metodo e verifiche', '',
      'Stesse anchor comuni FLAG0 D/F; tre positive consecutive, stesso segmento. Refractory240min osservati, controlli storici della stessa testina con15anchor senza alert, volumi comparabili, futuro del controllo terminato prima del washout del segnale. 15/60/240min fissati prima del calcolo. Standby separato. Status non sono guasti certificati. Nessun ispettore, M3/M6 N/D.', '',
      '5 test sintetici PASS; riconciliazione esatta di8conteggi per tutte22.860testina-date;7invarianti sul confronto PASS; replay indipendente540controlli/5.576coppie e120coppie-futuri campionate;23.174hash raw verificati prima e dopo. Script congelato e documenti protetti invariati.', '',
      'Grafici nativi7 e tabelle5 in artifact.json. Il nuovo report non è esposto nei tab MCP ispezionabili; consegna HTML ufficiale fallita reader_timeout. Il file report_preview_unverified.html è una PREVIEW prodotta dallo stesso renderer, non un PASS completo di interazione/layout. Vedere HTML_QA.json.', '',
      '## Calibrazione automatica: prossimo passo', '',
      'CALIBRAZIONE_AUTOMATICA_PROPOSTA.md definisce primi prefissi cronologici, budget200/300/600, separazione riferimento/calibrazione, memoria individuale congelata, correzione comune distinta dalla soglia, qualità/N/D e proposte shadow. Non è stata applicata né validata qui; nessuna rolling adottata e nessun periodo selezionato a posteriori. Legge i fallimenti precedenti D-088/089/096/097 invece di riproporli come soluzione.', '',
      'Ricetta/velocità/temperatura non sono abbinate; bootstrap condizionato al matching e pochi esiti. Non accuracy sul tappo, causalità o capacità predittiva generale.', '']
    (OUT/'RESULTS.md').write_text('\n'.join(lines),encoding='utf-8')
    dump(OUT/'STATUS.json',{'status':'COMPLETE_DESCRIPTIVE_ONLY','decision':'KEEP_PILOT','automatic_calibration':'PROPOSED_NOT_EXECUTED','delivery':'HTML_PREVIEW_QA_LIMITED','thesis_unchanged':True})
    artifacts={str(p.relative_to(OUT)):sha(p) for p in OUT.rglob('*') if p.is_file() and '__pycache__' not in p.parts and '.pytest_cache' not in p.parts and p.name!='COMPLETE.json'}
    dump(OUT/'COMPLETE.json',{'at':datetime.now(UTC).isoformat(),'status':'COMPLETE_DESCRIPTIVE_ONLY','artifacts':artifacts,'no_operational_adoption':True})
    print('SEALED',len(artifacts),flush=True)

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['raw','close']);args=ap.parse_args();{'raw':raw,'close':close}[args.stage]()
