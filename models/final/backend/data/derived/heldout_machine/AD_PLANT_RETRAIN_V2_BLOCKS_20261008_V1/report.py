"""Frozen descriptive comparisons and static PLANT case pages, no model fit."""

from __future__ import annotations

import itertools
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import run as experiment

OUT = Path(__file__).resolve().parent
KEY = experiment.KEY
CORE = experiment.CORE
SEEDS = experiment.SEEDS
COLORS = {"A": "#6b7280", "B": "#0891b2", "C": "#b45309", "D": "#166534", "D_STORICO": "#9333ea"}


def common_frames(frames):
    variants = [v for v in ("A", "B", "C", "D") if v in frames]
    keys = None
    for v in variants:
        f = frames[v].loc[frames[v].scoreable, KEY]
        assert not f.duplicated(KEY).any()
        keys = f if keys is None else keys.merge(f, on=KEY, validate="one_to_one")
    if keys is None:
        return {}, pd.DataFrame(columns=KEY)
    return {v: f.merge(keys, on=KEY, validate="one_to_one") for v, f in frames.items()}, keys


def cohort(f, name):
    if name == "FLAG0":
        return f.loc[f.scoreable & experiment.clean(f)]
    return f.loc[
        f.scoreable & f.flag1_rows.gt(0) & f.own_ok.eq(f.n) & ~f.warmup & ~f.boundary & ~f.ambiguous
    ]


def summarize(f, threshold, scope, machine, variant, label):
    rows = []
    for h, g in f.groupby("head"):
        n = len(g)
        alerts = int(g.score.gt(threshold).sum())
        anchor = g.loc[g.anchor]
        rows.append(
            {
                "machine": machine,
                "variant": variant,
                "scope": scope,
                "cohort": label,
                "day": str(g.day.iloc[0]),
                "head": h,
                "windows": n,
                "alerts": alerts,
                "anchors": len(anchor),
                "anchor_alerts": int(anchor.score.gt(threshold).sum()),
            }
        )
    return rows


def seed_agreement(f, policy, m, v, day):
    rows = []
    flags = {
        s: f[f"score_{s}"].gt(policy["seed_thresholds"][i]).to_numpy() for i, s in enumerate(SEEDS)
    }
    daily = {
        s: pd.Series(flags[s], index=f.index).groupby(f["head"]).mean().ge(0.1).to_numpy()
        for s in SEEDS
    }
    for a, b in itertools.combinations(SEEDS, 2):
        for level, data in (("window", flags), ("head_day", daily)):
            rows.append(
                {
                    "machine": m,
                    "variant": v,
                    "day": day,
                    "seeds": f"{a}/{b}",
                    "level": level,
                    "intersection": int((data[a] & data[b]).sum()),
                    "union": int((data[a] | data[b]).sum()),
                }
            )
    return rows


def trace(f, machine, variant, day):
    rows = []
    anchor = f.loc[f.anchor & f.own_ok.eq(f.n) & ~f.warmup & ~f.boundary & ~f.ambiguous]
    for h, g in anchor.groupby("head"):
        for feature in CORE:
            row = {
                "machine": machine,
                "variant": variant,
                "day": day,
                "head": h,
                "feature": feature,
                "anchor_windows": len(g),
            }
            for level, col in (
                ("raw", feature),
                ("residual", "residual_" + feature),
                ("z", "z_" + feature),
            ):
                values = g[col].to_numpy(float)
                values = values[np.isfinite(values)]
                row[level + "_n"] = len(values)
                for suffix, q in (("q10", 0.1), ("median", 0.5), ("q90", 0.9)):
                    row[level + "_" + suffix] = (
                        float(np.quantile(values, q)) if len(values) else np.nan
                    )
            rows.append(row)
    return rows


def tables():
    experiment.frozen()
    assert (OUT / "EVALUATION_DONE.json").exists()
    policies = experiment.read(OUT / "POLICIES.json")
    counts, coverage, agreements, traces, pairs, status = [], [], [], [], [], []
    frozen = experiment.read(OUT / "FREEZE.json")
    # Descriptive prefix: selected fit/validation/calibration, not test alerts.
    for m, plan in frozen["plans"].items():
        folder = Path(plan["reference"]).parent
        for role in ("fit", "validation", "calibration"):
            f = pd.read_parquet(folder / f"{role}_anchors.parquet")
            for day, group in f.groupby("day"):
                traces.extend(trace(group, m, "D", str(day)))
                if m == "M5":
                    historical = group.copy()
                    for h, refs in frozen["historical"]["state"]["references"].items():
                        for feature, ref in refs.items():
                            if ref is not None:
                                use = historical["head"].eq(h)
                                historical.loc[use, "z_" + feature] = (
                                    historical.loc[use, "residual_" + feature] - ref["center"]
                                ) / ref["scale"]
                    traces.extend(trace(historical, m, "D_STORICO", str(day)))
    # M5 December prefix, exact V2 peer geometry, never passed through the network.
    dual = pd.read_csv(experiment.V2 / "dual_reference.csv", dtype=str)
    hist_sources = dual.loc[dual.version.eq("V2") & dual.machine.eq("M5")]
    state = experiment.read(frozen["plans"]["M5"]["reference"])
    for folder, selection in hist_sources.groupby("historical_folder"):
        if not folder or pd.isna(folder):
            continue
        f = pd.read_parquet(Path(folder) / "fit_anchors.parquet")
        f = experiment.select.PeerP1.restore(state)._peers(f, state["providers"])
        targets = set(selection["head"])
        f = f.loc[f["head"].isin(targets)].copy()
        for v, refstate in (("D", state), ("D_STORICO", frozen["historical"]["state"])):
            current = f.copy()
            for feature in CORE:
                current["z_" + feature] = np.nan
                for h, refs in refstate["references"].items():
                    ref = refs[feature]
                    if ref is not None:
                        use = current["head"].eq(h)
                        current.loc[use, "z_" + feature] = (
                            current.loc[use, "residual_" + feature] - ref["center"]
                        ) / ref["scale"]
            for day, group in current.groupby("day"):
                traces.extend(trace(group, "M5", v, str(day)))
    for m in experiment.MACHINES:
        for path in sorted((OUT / "days" / m).glob("*.json")):
            record = experiment.read(path)
            if not record["testing"]:
                continue
            day = record["day"]
            status.extend(record["status"])
            frames = {v: pd.read_parquet(r["path"]) for v, r in record["outputs"].items()}
            if not frames:
                coverage.append(
                    {
                        "machine": m,
                        "day": day,
                        "variant": "ALL",
                        "reason": "NO_WINDOWS",
                        "rows": 0,
                        "common_scoreable": 0,
                    }
                )
                continue
            common, keys = common_frames(frames)
            for v, f in frames.items():
                for reason, g in f.groupby("reason"):
                    coverage.append(
                        {
                            "machine": m,
                            "day": day,
                            "variant": v,
                            "reason": reason,
                            "rows": len(g),
                            "scoreable_rows": int(g.scoreable.sum()),
                            "common_scoreable": len(keys),
                        }
                    )
                traces.extend(trace(f, m, v, day))
                p = policies[m][v]
                if p["threshold"] is None:
                    continue
                for label in ("FLAG0", "FLAG1_OK"):
                    for scope, population in (("ALL_QUALIFIED", f), ("COMMON", common[v])):
                        counts.extend(
                            summarize(cohort(population, label), p["threshold"], scope, m, v, label)
                        )
                c = cohort(common[v], "FLAG0")
                if len(c):
                    agreements.extend(seed_agreement(c, p, m, v, day))
            for a, b in itertools.combinations(common, 2):
                x = cohort(common[a], "FLAG0")
                y = cohort(common[b], "FLAG0")
                joined = x[KEY + ["score"]].merge(
                    y[KEY + ["score"]], on=KEY, suffixes=("_a", "_b"), validate="one_to_one"
                )
                aa = joined.score_a.gt(policies[m][a]["threshold"])
                bb = joined.score_b.gt(policies[m][b]["threshold"])
                pairs.append(
                    {
                        "machine": m,
                        "day": day,
                        "pair": f"{a}/{b}",
                        "windows": len(joined),
                        "both": int((aa & bb).sum()),
                        "only_a": int((aa & ~bb).sum()),
                        "only_b": int((~aa & bb).sum()),
                        "neither": int((~aa & ~bb).sum()),
                    }
                )
            print("TABLES", m, day, len(keys), flush=True)
    for name, rows in (
        ("daily_summary", counts),
        ("coverage", coverage),
        ("seed_agreement_daily", agreements),
        ("daily_traces", traces),
        ("pairwise_daily", pairs),
        ("status_counts", status),
    ):
        pd.DataFrame(rows).to_csv(OUT / f"{name}.csv", index=False)
    trace_table = pd.DataFrame(traces)
    memories = pd.DataFrame(frozen["memory"])
    memory = trace_table.loc[trace_table.variant.eq("D")].merge(
        memories, on=["machine", "head", "feature"], how="left", validate="many_to_one"
    )
    for suffix in ("q10", "median", "q90"):
        memory["historical_z_" + suffix] = [
            (value - ref["center"]) / ref["scale"] if isinstance(ref, dict) else np.nan
            for value, ref in zip(memory["residual_" + suffix], memory.reference, strict=True)
        ]
    memory.drop(columns=["reference", "original_historical_reference"]).to_csv(
        OUT / "historical_memory.csv", index=False
    )
    daily = pd.DataFrame(counts)
    summary = daily.groupby(["machine", "variant", "scope", "cohort"], as_index=False)[
        ["windows", "alerts", "anchors", "anchor_alerts"]
    ].sum()
    summary["per_10000"] = summary.alerts / summary.windows * 10000
    summary.to_csv(OUT / "summary.csv", index=False)
    heads = daily.groupby(["machine", "variant", "scope", "cohort", "head"], as_index=False)[
        ["windows", "alerts"]
    ].sum()
    heads["rate"] = heads.alerts / heads.windows
    heads.to_csv(OUT / "head_summary.csv", index=False)
    agree = (
        pd.DataFrame(agreements)
        .groupby(["machine", "variant", "seeds", "level"], as_index=False)[
            ["intersection", "union"]
        ]
        .sum()
    )
    agree["jaccard"] = agree.intersection / agree.union.replace(0, np.nan)
    agree.to_csv(OUT / "seed_agreement.csv", index=False)
    pd.DataFrame(pairs).groupby(["machine", "pair"], as_index=False)[
        ["windows", "both", "only_a", "only_b", "neither"]
    ].sum().to_csv(OUT / "pairwise.csv", index=False)


def plot_case(traces, daily, m, h, name=None):
    part = traces.loc[
        traces.machine.eq(m) & traces["head"].eq(h) & traces.feature.eq("Signal1")
    ]
    fig, axes = plt.subplots(4, 1, figsize=(12, 10), sharex=True, layout="constrained")
    order = ("A", "D", "D_STORICO") if "A" in set(part.variant) else ("B", "D")
    variants = [v for v in order if v in set(part.variant)]
    for row, level, label in (
        (0, "raw", "S1 grezza (unità sorgente)"),
        (1, "residual", "S1 − mediana altre testine"),
        (2, "z", "z robusto (riferimento del ramo)"),
    ):
        for v in variants:
            if level == "raw" and v != variants[-1]:
                continue
            p = part.loc[part.variant.eq(v)].sort_values("day")
            p.index = pd.to_datetime(p.day, format="%Y%m%d")
            p = p.reindex(pd.date_range(p.index.min(), p.index.max()))
            x = p.index
            axes[row].plot(x, p[level + "_median"], color=COLORS[v], label=v, linewidth=1.2)
            axes[row].fill_between(
                x, p[level + "_q10"], p[level + "_q90"], color=COLORS[v], alpha=0.12
            )
        axes[row].set_ylabel(label, fontsize=10)
        axes[row].grid(alpha=0.2)
        if row:
            axes[row].axhline(0, color="#888888", linewidth=0.6)
        if row == 2:
            for sign in (-1, 1):
                axes[row].axhline(sign * 3.5, color="#b91c1c", linestyle="--", linewidth=0.7)
    for v in variants:
        p = daily.loc[
            daily.machine.eq(m)
            & daily["head"].eq(h)
            & daily.variant.eq(v)
            & daily.scope.eq("COMMON")
            & daily.cohort.eq("FLAG0")
        ].sort_values("day")
        if len(p):
            axes[3].plot(
                pd.to_datetime(p.day, format="%Y%m%d"),
                p.alerts / p.windows * 100,
                color=COLORS[v],
                label=v,
                linewidth=1.2,
            )
    axes[3].set_ylabel("Finestre FLAG0 segnalate (%)")
    axes[3].set_ylim(0, 100)
    axes[3].grid(alpha=0.2)
    axes[3].xaxis.set_major_locator(mdates.AutoDateLocator(minticks=4, maxticks=8))
    axes[3].xaxis.set_major_formatter(mdates.DateFormatter("%d/%m/%Y"))
    axes[3].legend(loc="upper left", ncol=3)
    fig.suptitle(f"{m} / {h} — livelli dei dati e segnalazioni", fontsize=16)
    fig.supxlabel(
        "Mediana e fascia q10–q90 dei 60 s anchor; alert su finestre FLAG0 comuni (stride10 s).\n"
        "Fasce descrittive, non IC. z≠soglia neurale. Nessuna diagnosi di guasto.",
        fontsize=9,
    )
    dest = OUT / "figures" / (name or f"{m}_{h}.png")
    dest.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(dest, dpi=150)
    plt.close(fig)
    return dest


def charts():
    traces = pd.read_csv(OUT / "daily_traces.csv", dtype={"day": str})
    daily = pd.read_csv(OUT / "daily_summary.csv", dtype={"day": str})
    cases = {("M5", h) for h in ("H24", "H21", "H07", "H12", "H35", "H27")} | {
        ("M2", "H01"),
        ("M0", "H09"),
    }
    frozen = experiment.read(OUT / "FREEZE.json")
    for m, p in frozen["plans"].items():
        cases.update((m, h) for h in p["block"]["left_out"].split())
    review = pd.read_csv(experiment.V2 / "review_list.csv", dtype=str)
    cases.update(zip(review.machine, review["head"], strict=True))
    heads = pd.read_csv(OUT / "head_summary.csv")
    common = heads.loc[heads.scope.eq("COMMON") & heads.cohort.eq("FLAG0")]
    a = common.loc[common.variant.eq("A")]
    d = common.loc[common.variant.eq("D")]
    reductions = a.merge(d, on=["machine", "head"], suffixes=("_a", "_d"))
    reductions = reductions.loc[
        reductions.rate_a.gt(0) & reductions.rate_d.lt(reductions.rate_a / 2)
    ]
    reductions.to_csv(OUT / "alert_reductions_over_half.csv", index=False)
    cases.update(zip(reductions.machine, reductions["head"], strict=True))
    rows = []
    for m, h in sorted(cases):
        if m not in experiment.MACHINES:
            continue
        file = plot_case(traces, daily, m, h)
        rows.append({"machine": m, "head": h, "file": str(file), "status": "DESCRIPTIVE_NOT_FAULT"})
    # M3: saved current outputs only, and visibly labelled as different dates.
    source = []
    for p in sorted((experiment.STABLE / "continued/scores/M3/STATUS").glob("*.parquet")):
        f = pd.read_parquet(p)
        f = f.loc[f["head"].eq("H25")]
        source.extend(trace(f, "M3", "A", str(f.day.iloc[0])) if len(f) else [])
    if source:
        t = pd.DataFrame(source)
        t.to_csv(OUT / "M3_H25_saved_traces.csv", index=False)
        df = []
        threshold = experiment.read(experiment.PEER / "POLICIES.json")["M3"]["P2"]["threshold"]
        for p in sorted((experiment.STABLE / "continued/scores/M3/STATUS").glob("*.parquet")):
            f = pd.read_parquet(p)
            df.extend(
                summarize(
                    cohort(f.loc[f["head"].eq("H25")], "FLAG0"), threshold, "COMMON", "M3", "A", "FLAG0"
                )
            )
        plot_case(t, pd.DataFrame(df), "M3", "H25")
        rows.append(
            {
                "machine": "M3",
                "head": "H25",
                "file": str(OUT / "figures/M3_H25.png"),
                "status": "CURRENT_SAVED_ONLY_NO_NEW_TEST",
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "case_index.csv", index=False)
    s = pd.read_csv(OUT / "summary.csv")
    s = s.loc[s.scope.eq("COMMON") & s.cohort.eq("FLAG0")]
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), layout="constrained")
    for axis, m, vs in ((axes[0], "M4", ("A", "D")), (axes[1], "M5", ("D", "D_STORICO"))):
        part = s.loc[s.machine.eq(m) & s.variant.isin(vs)].set_index("variant").reindex(vs)
        axis.bar(vs, part.per_10000, color=[COLORS[v] for v in vs])
        for v, value, n in zip(vs, part.per_10000, part.windows, strict=True):
            axis.annotate(
                f"{value:.1f}\nn={int(n):,}", (v, value), ha="center", va="bottom", fontsize=10
            )
        axis.set_title(f"{m}: finestre FLAG0 comuni")
        axis.set_ylabel("Segnalazioni ogni 10.000 finestre")
        axis.set_ylim(0, max(part.per_10000) * 1.3 + 1)
    fig.supxlabel("Quote descrittive, non accuracy; minor quota ≠ miglior modello.")
    fig.savefig(OUT / "figures/transfer_and_history.png", dpi=150)
    plt.close(fig)


def narrative():
    policies = experiment.read(OUT / "POLICIES.json")
    summary = pd.read_csv(OUT / "summary.csv")
    common = summary.loc[summary.scope.eq("COMMON") & summary.cohort.eq("FLAG0")]
    head = pd.read_csv(OUT / "head_summary.csv")
    agree = pd.read_csv(OUT / "seed_agreement.csv")
    lines = [
        "# B600 sui blocchi V2 — confronto retrospettivo",
        "",
        "Nuovi pesi M0/M1/M2/M5; M4 fuori dal fit; M3 N/D nuovo test; M6 non aperta.",
        "Quote di segnalazione, non accuracy o guasti confermati. Nessuna modifica della tesi.",
        "",
        "## Soglie e finestre FLAG0 comuni",
        "",
        "|Macchina|Ramo|q99|IC95% per data|CV soglie seed|Alert/10.000|Finestre|",
        "|---|---|---:|---|---:|---:|---:|",
    ]
    for _, row in common.iterrows():
        p = policies[row.machine][row.variant]
        ci = p["bootstrap"]
        lines.append(
            f"|{row.machine}|{row.variant}|{p['threshold']:.6g}|"
            f"{ci['ci_low']:.4g}–{ci['ci_high']:.4g}|{p['seed_cv'] * 100:.1f}%|"
            f"{row.per_10000:.1f}|{int(row.windows):,}|"
        )
    ratio = policies["M5"]["D_STORICO"]["threshold"] / policies["M5"]["D"]["threshold"]
    lines += [
        "",
        f"M5: soglia D_STORICO/D = **{ratio:.3f}**. Lo storico modifica gli ingressi "
        "e la propria soglia: un calo di alert non prova miglioramento.",
        "M2: soltanto B/D nel segmento M2_U01; A/C N/D per confine ambiguo. "
        "M1 B/D hanno esposizione precedente alla calibrazione attuale: fuori dal confronto "
        "2×2, riportata in summary.csv ALL_QUALIFIED.",
        "Le vecchie date non coprivano tutto il test V2: A è inferenza nuova con vecchi "
        "pesi/riferimento, non copia delle vecchie segnalazioni.",
        "Il confronto pesi comprende l'assenza di M3 dai nuovi donor; "
        "non isola unicamente le nuove date.",
        "",
        "## Cinque testine più segnalate per ramo",
        "",
    ]
    for (m, v), part in head.loc[head.scope.eq("COMMON") & head.cohort.eq("FLAG0")].groupby(
        ["machine", "variant"]
    ):
        top = part.sort_values(["rate", "head"], ascending=[False, True]).head(5)
        lines.append(
            f"- {m} {v}: "
            + "; ".join(
                f"{r['head']} {r['rate'] * 100:.2f}% ({int(r['alerts'])}/{int(r['windows'])})"
                for _, r in top.iterrows()
            )
        )
    lines += [
        "",
        "## Accordo seed",
        "",
        "|Macchina|Ramo|Jaccard finestre (min–max)|Jaccard testina/data (min–max)|",
        "|---|---|---|---|",
    ]
    for (m, v), part in agree.groupby(["machine", "variant"]):
        values = []
        for level in ("window", "head_day"):
            p = part.loc[part.level.eq(level), "jaccard"].dropna()
            values.append(f"{p.min():.3f}–{p.max():.3f}" if len(p) else "N/D: nessuna unione")
        lines.append(f"|{m}|{v}|{'|'.join(values)}|")
    lines += [
        "",
        "## Schede e domande per PLANT",
        "",
        "- M5 H24/H21/H07: il riferimento del blocco centra il livello successivo; "
        "lo storico ne conserva lo scostamento. Che cosa è cambiato fra dicembre 2024 "
        "e febbraio 2025? Interventi/regolazioni/sostituzioni?",
        "- M2 H01: episodi di S1 nei due segmenti hanno segno diverso. Sono noti "
        "gli episodi di gennaio e maggio–giugno 2026? Non attribuiamo una causa comune "
        "attraverso il confine di unità.",
        "- M0 H09: coda già presente a ottobre 2025. "
        "Variabilità abituale o interventi/problemi noti?",
        "- M3 H25: pagina dalla rete S1 salvata, nessun nuovo fit/test V2. "
        "Che cosa è successo a H25?",
        "",
        "![Trasferimento e storico](figures/transfer_and_history.png)",
    ]
    for m, h in (
        ("M5", "H24"),
        ("M5", "H21"),
        ("M5", "H07"),
        ("M2", "H01"),
        ("M0", "H09"),
        ("M3", "H25"),
    ):
        lines += ["", f"![{m} {h}](figures/{m}_{h}.png)"]
    lines += [
        "",
        "## Limiti e audit",
        "",
        "I minimi MAD/supporto e gli esclusi V2 restano invariati: N/D non significa normalità. "
        "coverage.csv conserva motivi e tutte le date; daily_traces.csv comprende raw/residui "
        "anche per testine non scoreable.",
        "status_counts.csv distingue nonOK con/senza Standby sulla stessa popolazione raw "
        "valida FLAG0/FLAG1: non si elimina l'intera riga-macchina e non si attribuisce uno score "
        "valido a una testina negativa priva dei requisiti. FLAG1_OK ha denominatore proprio.",
        "Finestre sovrapposte stride10s non sono osservazioni indipendenti; gli anchor60s "
        "sono riportati a parte. Bootstrap della soglia per data (500 repliche), "
        "con sole3 date M2 è particolarmente fragile.",
        "Le unità sono quelle del segmento sorgente, non conversioni fisiche certificate; "
        "nessuna divisione×1000. Il fuso non è verificato: grafici senza orari.",
        "Lo z storico è diagnostico, non entra nel modello salvo D_STORICO dichiarato. "
        "Il riferimento stabile non è certificato sano; minore tasso non dimostra "
        "maggiore sensibilità.",
        "Convalida numerica in VALIDATION.json; QA grafica in CHART_QA.json. "
        "KEEP_PILOT fino all'interpretazione industriale e ulteriori validazioni.",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    tables()
    charts()
    narrative()
