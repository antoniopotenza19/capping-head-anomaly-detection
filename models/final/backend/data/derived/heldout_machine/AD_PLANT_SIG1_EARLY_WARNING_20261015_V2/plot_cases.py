"""Standalone scientific image fallback after artifact delivery/viewport QA limits."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd

OUT=Path(__file__).resolve().parent
figs=OUT/"figures"
figs.mkdir(exist_ok=True)
panel=pd.read_parquet(OUT/"panel.parquet")
cases=pd.read_csv(OUT/"selected_cases.csv",dtype={"day":str,"future_day":str,"future_last":str})
reference=pd.read_csv(OUT.parent/"AD_PLANT_HEAD_SIG1_RAW_SHIFT_20261014_V2/raw_reference.csv")
BLUE="#3D5A80";GOLD="#C99629";INK="#20252C";GRAY="#B3B5B8"
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,"axes.spines.top":False,"axes.spines.right":False,"axes.labelcolor":INK,"text.color":INK,"svg.fonttype":"none"})
for i,c in enumerate(cases.itertuples(index=False),1):
    t=pd.to_datetime(c.day)
    end=pd.to_datetime(c.future_last)
    data=panel.loc[panel.machine.eq(c.machine)&panel["head"].eq(c.head)&panel.date.between(t-pd.Timedelta(days=7),max(t+pd.Timedelta(days=7),end+pd.Timedelta(days=1)))].sort_values("date")
    ref=reference.loc[reference.machine.eq(c.machine)&reference["head"].eq(c.head)&reference.feature.eq("Signal1")].iloc[0]
    fig,axes=plt.subplots(4,1,figsize=(12,10),sharex=True,gridspec_kw={"height_ratios":[2.3,1.2,1.2,1.3]},layout="constrained")
    ax=axes[0]
    ax.axhspan(ref.reference_q10_raw,ref.reference_q90_raw,color=GRAY,alpha=.25,label="q10–q90 del fit della testina")
    ax.axhline(ref.reference_median_raw,color=INK,ls=":",lw=1.4,label="Mediana fit della testina")
    ax.plot(data.date,data.sig1_raw,"o-",color=BLUE,ms=4,label="S1 osservata (mediana giornaliera)")
    ax.plot(data.date,data.sig1_expected_raw,"--",color=GOLD,lw=1.8,label="Livello atteso corretto F")
    ax.set_ylabel("S1\nunità originali esportate")
    ax.ticklabel_format(axis="y",style="plain",useOffset=False)
    ax.legend(loc="upper left",fontsize=8,ncol=2)
    axes[1].plot(data.date,data.delta_raw,"o-",color=BLUE,ms=4)
    axes[1].axhline(0,color=INK,lw=1)
    axes[1].set_ylabel("S1 − atteso F\nunità originali")
    axes[2].bar(data.date,data.fraction_f*100,color=BLUE,width=.65,label="Anchor FLAG0 segnalati per S1")
    axes[2].axhline(10,color=INK,ls="--",lw=1,label="10%: un requisito del segnale giornaliero")
    axes[2].set_ylim(0,105)
    axes[2].set_ylabel("Anchor S1 F\nsegnalati (%)")
    axes[3].bar(data.date-pd.Timedelta(hours=4),data.nonok_without_standby,width=.3,color=BLUE,label="Errori senza Standby")
    axes[3].bar(data.date+pd.Timedelta(hours=4),data.standby,width=.3,color=GOLD,label="Solo Standby")
    axes[3].set_ylabel("Letture con esito\n(conteggio)")
    axes[3].legend(fontsize=8,ncol=2,loc="upper left")
    for ax in axes:
        ax.axvline(t,color=INK,ls="--",lw=1)
        ax.axvspan(pd.to_datetime(c.future_day)-pd.Timedelta(hours=6),end+pd.Timedelta(hours=12),color=GOLD,alpha=.1)
        ax.grid(axis="y",color="#E5E7EB",lw=.7)
    axes[-1].xaxis.set_major_locator(mdates.DayLocator(interval=2))
    axes[-1].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    label="Alert S1" if c.cohort=="ALERT" else "Nessun alert S1"
    horizon_label="nella data produttiva successiva" if c.horizon==1 else f"nelle {c.horizon} date produttive successive"
    fig.suptitle(f"{c.machine} {c.head} · {t:%d/%m/%Y} · {label}\n{c.errors} esiti senza Standby {horizon_label}; {c.future_readings:,} letture",fontsize=14)
    fig.supxlabel("Date sorgente; tratteggio = giorno iniziale, fascia chiara = orizzonte futuro\nFinestre60s FLAG0: mediane giornaliere, non campioni istantanei. Unità fisica da confermare; nessuna conversione ×1000 o2,65.\nCasi illustrativi posthoc: associazione temporale, non prova di causa o guasto.",fontsize=9)
    fig.savefig(figs/f"caso_{i}_{c.machine}_{c.head}_{c.day}.png",dpi=160,bbox_inches="tight",pad_inches=.15)
    plt.close(fig)

summary=pd.read_csv(OUT/"summary.csv")
main=summary.loc[summary.scope.eq("ALL_MATCHED")&summary.horizon.eq(1)&summary.error_type.eq("WITHOUT_STANDBY")&summary.branch.eq("F")].sort_values("machine")
fig,ax=plt.subplots(figsize=(10,5),layout="constrained")
x=np.arange(len(main));w=.34
ax.bar(x-w/2,main.risk_alert*100,w,color=BLUE,label="Dopo alert S1 F")
ax.bar(x+w/2,main.risk_control*100,w,color=GOLD,label="Dopo controllo della stessa testina")
ax.set_xticks(x,[f"{r.machine}\n{r.pairs} coppie" for r in main.itertuples()])
ax.set_ylim(0,20);ax.set_ylabel("Coppie con ≥1 esito nella data successiva (%)")
ax.set_title("Esiti senza Standby dopo alert e controlli — ramo F")
ax.legend();ax.grid(axis="y",color="#E5E7EB");ax.set_axisbelow(True)
fig.supxlabel("Date produttive qualificate successive, non anticipo in minuti.\nConfronto retrospettivo condizionato al matching; vedere report per IC e differenze di regime.",fontsize=9)
fig.savefig(figs/"confronto_anticipo_F.png",dpi=160)
plt.close(fig)
print("EXPORTED",len(list(figs.glob("*.png"))),"PNG")
