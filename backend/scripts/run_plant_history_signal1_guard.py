"""D / own-history H / bounded-common G ablation with identical other inputs."""

from __future__ import annotations

import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

import run_plant_head_signal1_neural_ablation as source  # noqa: E402

from app.analytics.head_signal1_history_guard import fit_history, transform_history  # noqa: E402
from app.analytics.head_signal1_raw_shift import RawShiftConfig  # noqa: E402
from app.ml.head_signal1_ablation import (  # noqa: E402
    CORE4,
    KEY,
    raw_reference_summary,
    replace_sig1_channel,
)
from app.ml.pooled_masked_60s import MaskedEnsemble  # noqa: E402

RUN_ID = "AD_PLANT_HISTORY_SIG1_GUARD_20261016_V1"
OUT = BACKEND / "data/derived/heldout_machine" / RUN_ID
PARENT = source.PARENT
MACHINES, DONORS, SEEDS = source.MACHINES, source.DONORS, source.SEEDS
VARIANTS = ("H", "G")
CONFIG = RawShiftConfig()
META = [
    "sig1_history_raw",
    "sig1_scale_raw",
    "sig1_individual_delta_raw",
    "sig1_common_raw",
    "sig1_peer_count",
    "sig1_consensus_fraction",
    "sig1_common_reason",
    "sig1_removed_raw",
    "sig1_residual_guard_raw",
    "sig1_expected_guard_raw",
    "sig1_z_h",
    "sig1_z_g",
    "sig1_guard_applied",
    "sig1_scoreable",
]
NEURAL = [
    "score",
    *(f"score_{seed}" for seed in SEEDS),
    *("squared_" + feature for feature in CORE4),
    "dominant_z_feature",
]


def frozen():
    state = source.read(OUT / "FREEZE.json")
    for item in state["inputs"]:
        if source.sha256(ROOT / item["path"]) != item["sha256"]:
            raise RuntimeError(f"Frozen input changed: {item['path']}")
    return state


def freeze():
    if (OUT / "FREEZE.json").exists():
        raise RuntimeError("Run already frozen")
    paths = set(source.source_files())
    paths.update(source.CODE[:-1])
    paths.update(BACKEND.glob("app/analytics/*.py"))
    paths.update(BACKEND.glob("app/ml/*.py"))
    paths.update(
        [
            Path(__file__),
            OUT / "PROTOCOL.md",
            BACKEND / "scripts/validate_plant_history_signal1_guard.py",
            BACKEND / "tests_final/test_head_signal1_history_guard.py",
        ]
    )
    paths.update(source.role_source(machine, "calibration") for machine in MACHINES)
    source.dump(
        OUT / "FREEZE.json",
        {
            "run_id": RUN_ID,
            "status": "FROZEN_BEFORE_RESULTS",
            "authorization": "approved by the author",
            "config": asdict(CONFIG),
            "variants": VARIANTS,
            "donors": DONORS,
            "inputs": [
                {
                    "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                    "sha256": source.sha256(path),
                    "bytes": path.stat().st_size,
                }
                for path in sorted(paths)
            ],
        },
    )
    source.dump(OUT / "STATUS.json", {"status": "FROZEN_BEFORE_RESULTS", "adoption": False})
    print("FROZEN", len(paths), flush=True)


def provider(frame):
    return (
        frame.peer_allowed.fillna(False).astype(bool)
        & frame.own_ok.eq(frame.n)
        & ~frame.warmup.fillna(True).astype(bool)
        & ~frame.boundary.fillna(True).astype(bool)
        & ~frame.ambiguous.fillna(True).astype(bool)
    )


def check_guard(frame):
    good = frame.sig1_scoreable.fillna(False)
    h, g = frame.loc[good, "sig1_z_h"], frame.loc[good, "sig1_z_g"]
    if not (g.abs().le(h.abs() + 1e-10).all() and (g * h).ge(-1e-10).all()):
        raise RuntimeError("Common correction amplified or reversed own-head deviation")


def prepare():
    frozen()
    if (OUT / "PRECHECK.json").exists():
        raise RuntimeError("Preparation already exists")
    audit, references = [], []
    for machine in MACHINES:
        fit = source.canonical(pd.read_parquet(source.role_source(machine, "fit")))
        mask = source.clean_flag0(fit) & fit.anchor.fillna(False).astype(bool)
        state = fit_history(fit, mask, CONFIG)
        source.dump(OUT / "references" / f"{machine}.json", state)
        references.append(raw_reference_summary(fit.loc[mask]))
        for role in ("fit", "validation"):
            original_path = PARENT / "prepared" / f"{machine}_{role}.parquet"
            if not original_path.exists() and machine == "M4":
                continue
            original = pd.read_parquet(original_path)
            full = (
                fit
                if role == "fit"
                else source.canonical(pd.read_parquet(source.role_source(machine, role)))
            )
            transformed = transform_history(full, state, provider(full))
            check_guard(transformed)
            joined = original.merge(
                transformed[[*KEY, *META]], on=list(KEY), how="left", validate="one_to_one"
            )
            coverage = float(joined.sig1_scoreable.fillna(False).mean())
            if coverage != 1:
                raise RuntimeError(
                    f"Own-history reference missing on frozen {machine}/{role}: {coverage}"
                )
            for variant in VARIANTS:
                prepared = replace_sig1_channel(joined, joined["sig1_z_" + variant.lower()])
                other = ["z_" + f for f in CORE4[1:]]
                if not np.array_equal(original[other].to_numpy(), prepared[other].to_numpy()):
                    raise RuntimeError("Non-S1 input changed")
                path = OUT / "branches" / variant / "prepared" / original_path.name
                path.parent.mkdir(parents=True, exist_ok=True)
                prepared.to_parquet(path, index=False)
            audit.append(
                {"machine": machine, "phase": role, "rows": len(original), "coverage": coverage}
            )
        print("PREPARED", machine, flush=True)
    pd.concat(references).to_csv(OUT / "raw_reference.csv", index=False)
    payload = {"status": "PASS", "populations": audit}
    source.dump(OUT / "PRECHECK.json", payload)
    for variant in VARIANTS:
        source.dump(OUT / "branches" / variant / "PRECHECK.json", payload)


def train():
    frozen()
    for variant in VARIANTS:
        source.OUT = OUT / "branches" / variant
        source.verify_freeze = frozen
        print("TRAIN VARIANT", variant, flush=True)
        source.train()


def score(frame, full, state, models):
    full = source.canonical(full)
    transformed = transform_history(full, state, provider(full))
    check_guard(transformed)
    joined = frame.merge(
        transformed[[*KEY, *META]], on=list(KEY), how="left", validate="one_to_one"
    )
    finite = np.isfinite(joined.score) & joined.sig1_scoreable.fillna(False)
    result = joined.loc[finite].copy()
    result["score_D"] = result.score
    for variant in VARIANTS:
        if result.empty:
            for name in NEURAL:
                result[name + "_" + variant] = pd.Series(
                    dtype=object if name == "dominant_z_feature" else float
                )
            continue
        inputs = replace_sig1_channel(result, result["sig1_z_" + variant.lower()])
        inputs["scoreable"] = True
        predicted = models[variant].score(inputs).drop(columns=["day", "anchor"])
        predicted = predicted.rename(columns={name: name + "_" + variant for name in NEURAL})
        result = result.merge(predicted, on=list(KEY), validate="one_to_one")
    return result


def load_models():
    return {
        variant: MaskedEnsemble.load(OUT / "branches" / variant / "models/E_R1")
        for variant in VARIANTS
    }


def calibrate():
    frozen()
    models = load_models()
    policies = {}
    for machine in MACHINES:
        state = source.read(OUT / "references" / f"{machine}.json")
        original = pd.read_parquet(PARENT / "calibration" / machine / "D.parquet")
        full = pd.read_parquet(source.role_source(machine, "calibration"))
        scored = score(original, full, state, models)
        policies[machine] = {}
        for variant in VARIANTS:
            data = replace_sig1_channel(scored, scored["sig1_z_" + variant.lower()])
            for column in NEURAL:
                data[column] = data[column + "_" + variant]
            data["scoreable"] = True
            q99 = source.q99(data)
            seeds = [source.q99(data, f"score_{seed}") for seed in SEEDS]
            policies[machine][variant] = {
                "threshold": q99,
                "seed_thresholds": seeds,
                "seed_cv": float(np.std(seeds) / np.mean(seeds)),
                "rows": len(data),
                "baseline_rows": len(original),
                "coverage_vs_d": len(data) / len(original),
                "days": int(data.day.nunique()),
            }
            path = OUT / "branches" / variant / "calibration" / f"{machine}.parquet"
            path.parent.mkdir(parents=True, exist_ok=True)
            data.to_parquet(path, index=False)
        print("CALIBRATED", machine, policies[machine], flush=True)
    source.dump(OUT / "POLICIES.json", policies)


def decision(frame):
    return np.select(
        [
            frame.alert_D & frame.alert_G,
            frame.alert_D & ~frame.alert_G,
            ~frame.alert_D & frame.alert_G,
        ],
        ["RESTANO", "SPARISCONO", "NUOVE"],
        default="NESSUNA",
    )


def evaluate():
    frozen()
    models, policies = load_models(), source.read(OUT / "POLICIES.json")
    baseline_policies = source.read(PARENT / "POLICIES.json")
    daily, head_rows, case_pool, group_rows = [], [], [], []
    for machine in MACHINES:
        state = source.read(OUT / "references" / f"{machine}.json")
        thresholds = {
            "D": baseline_policies[machine]["D"]["threshold"],
            **{v: policies[machine][v]["threshold"] for v in VARIANTS},
        }
        paths = sorted((PARENT / "scores" / machine / "D").glob("*.parquet"))
        for index, path in enumerate(paths, 1):
            original = pd.read_parquet(path)
            scored = score(original, original, state, models)
            scored["cohort"] = np.where(scored.original_flag0_clean, "FLAG0", "FLAG1_OK_OR_MIXED")
            for variant, threshold in thresholds.items():
                scored["ratio_" + variant] = scored["score_" + variant] / threshold
                scored["alert_" + variant] = scored["ratio_" + variant].gt(1)
            scored["decision"] = decision(scored)
            for cohort in ("ALL", "FLAG0", "FLAG1_OK_OR_MIXED"):
                base_mask = (
                    np.ones(len(original), bool)
                    if cohort == "ALL"
                    else (
                        original.original_flag0_clean
                        if cohort == "FLAG0"
                        else ~original.original_flag0_clean
                    )
                )
                group = scored if cohort == "ALL" else scored.loc[scored.cohort.eq(cohort)]
                row = {
                    "machine": machine,
                    "day": path.stem,
                    "cohort": cohort,
                    "rows": len(group),
                    "baseline_scoreable": int(np.isfinite(original.loc[base_mask, "score"]).sum()),
                    **{f"alert_{v}": int(group["alert_" + v].sum()) for v in ("D", "H", "G")},
                    **{
                        name.lower(): int(group.decision.eq(name).sum())
                        for name in ("RESTANO", "SPARISCONO", "NUOVE")
                    },
                    "sig1_exceed_h": int(group.sig1_z_h.abs().gt(3.5).sum()),
                    "sig1_exceed_g": int(group.sig1_z_g.abs().gt(3.5).sum()),
                    "common_applied": int(group.sig1_guard_applied.sum()),
                    "h_only_vs_g": int((group.alert_H & ~group.alert_G).sum()),
                    "g_only_vs_h": int((~group.alert_H & group.alert_G).sum()),
                }
                daily.append(row)
            for (head, cohort), group in scored.groupby(["head", "cohort"]):
                head_rows.append(
                    {
                        "machine": machine,
                        "day": path.stem,
                        "head": head,
                        "cohort": cohort,
                        "rows": len(group),
                        **{f"alert_{v}": int(group["alert_" + v].sum()) for v in ("D", "H", "G")},
                        "sig1_median_raw": float(group.Signal1.median()),
                        "common_median_raw": float(group.sig1_common_raw.median()),
                    }
                )
            for reason, group in scored.groupby("sig1_common_reason"):
                group_rows.append(
                    {
                        "machine": machine,
                        "day": path.stem,
                        "reason": reason,
                        "rows": len(group),
                        "guard_applied": int(group.sig1_guard_applied.sum()),
                    }
                )
            compact_columns = [
                *KEY,
                "day",
                "cohort",
                "decision",
                *CORE4,
                *(f + "_min" for f in CORE4),
                *(f + "_max" for f in CORE4),
                *META,
                *("score_" + v for v in ("D", "H", "G")),
                *("ratio_" + v for v in ("D", "H", "G")),
                *("alert_" + v for v in ("D", "H", "G")),
            ]
            compact = scored[compact_columns]
            destination = OUT / "scores" / machine / path.name
            destination.parent.mkdir(parents=True, exist_ok=True)
            compact.to_parquet(destination, index=False)
            for label in ("RESTANO", "SPARISCONO", "NUOVE"):
                subset = compact.loc[compact.decision.eq(label) & compact.cohort.eq("FLAG0")].copy()
                if len(subset):
                    subset["strength"] = subset[["ratio_D", "ratio_G"]].max(axis=1)
                    case_pool.append(subset.nlargest(1, "strength"))
            if machine == "M0":
                subset = compact.loc[
                    compact["head"].eq("H08")
                    & compact.cohort.eq("FLAG0")
                    & compact.decision.eq("SPARISCONO")
                ].copy()
                if len(subset):
                    subset["strength"] = subset.ratio_D
                    subset["case_scope"] = "M0_H08_TARGETED"
                    case_pool.append(subset.nlargest(1, "strength"))
            if index % 10 == 0 or index == len(paths):
                print("EVALUATE", machine, index, "/", len(paths), flush=True)
    pd.DataFrame(daily).to_csv(OUT / "daily_comparison.csv", index=False)
    pd.DataFrame(head_rows).to_csv(OUT / "head_day_comparison.csv", index=False)
    pd.DataFrame(group_rows).to_csv(OUT / "common_support.csv", index=False)
    pool = pd.concat(case_pool, ignore_index=True)
    pool["case_scope"] = pool.get("case_scope", pd.Series(index=pool.index, dtype=str)).fillna(
        "GENERAL"
    )
    selected = (
        pool.sort_values("strength", ascending=False)
        .groupby(["machine", "decision", "case_scope"], sort=False)
        .head(1)
    )
    selected.to_csv(OUT / "case_windows.csv", index=False)


def chart_case(case, references, path):
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    for axis, feature in zip(axes.flat, CORE4, strict=True):
        reference = references.loc[
            references.machine.eq(case.machine)
            & references["head"].eq(case["head"])
            & references.feature.eq(feature)
        ].iloc[0]
        axis.vlines(
            0, reference.reference_q10_raw, reference.reference_q90_raw, color="#8A8F98", lw=8
        )
        axis.scatter(0, reference.reference_median_raw, color="#263238", marker="s", zorder=3)
        axis.vlines(1, case[feature + "_min"], case[feature + "_max"], color="#D97706", lw=8)
        axis.scatter(1, case[feature], color="#263238", marker="o", zorder=3)
        if feature == "Signal1":
            axis.axhline(
                case.sig1_history_raw,
                color="#263238",
                linestyle=":",
                label="Centro individuale H",
            )
            axis.axhline(
                case.sig1_expected_guard_raw,
                color="#3D5A80",
                linestyle="--",
                label="Riferimento compensato G",
            )
            axis.legend(fontsize=8, frameon=False)
        axis.set_xticks(
            [0, 1],
            ["Storico stessa testina\nq10–q90 e mediana", "Finestra 60 s\nmin–max e mediana"],
        )
        axis.set_title(feature)
        axis.set_ylabel("Unità originale esportata PLANT")
        axis.grid(axis="y", color="#E5E7EB")
    day = str(case.day)
    date = f"{day[6:8]}/{day[4:6]}/{day[:4]}"
    fig.suptitle(
        f"{case.machine} {case['head']} · {date} · {case.decision} rispetto a D · FLAG0\n"
        f"Score/q99 D={case.ratio_D:.2f}, H={case.ratio_H:.2f}, G={case.ratio_G:.2f}; "
        f"S1 comune rimossa={case.sig1_removed_raw:+.5g}",
        fontsize=12,
    )
    fig.text(
        0.5,
        0.01,
        "Valori grezzi, nessuna conversione ×1000. Unità fisiche da confermare. "
        "Esempio scelto per score elevato, non rappresentativo di tutti i casi.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def chart_day(case, path):
    table = pd.read_parquet(OUT / "scores" / case.machine / f"{case.day}.parquet")
    table = table.loc[table["head"].eq(case["head"]) & table.cohort.eq("FLAG0")].sort_values(
        "endpoint"
    )
    x = np.arange(len(table))
    fig, axes = plt.subplots(2, 1, figsize=(12, 7), sharex=True)
    axes[0].plot(
        x, table.Signal1, color="#263238", label="S1 grezza, mediana finestra60s"
    )
    axes[0].plot(
        x, table.sig1_history_raw, color="#929BA5", linestyle=":", label="Centro individuale H"
    )
    axes[0].plot(
        x,
        table.sig1_expected_guard_raw,
        color="#3D5A80",
        linestyle="--",
        label="Riferimento compensato G",
    )
    selected = table.endpoint.eq(case.endpoint).to_numpy().nonzero()[0]
    for position in selected:
        axes[0].axvline(position, color="#D97706", linewidth=1)
        axes[1].axvline(position, color="#D97706", linewidth=1)
    for variant, color, style in zip(
        ("D", "H", "G"), ("#929BA5", "#3D5A80", "#D97706"), (":", "--", "-"), strict=True
    ):
        axes[1].plot(
            x, table["ratio_" + variant], color=color, linestyle=style, label=variant + " score/q99"
        )
    axes[1].axhline(1, color="#263238", linewidth=1, label="Soglia propria=1")
    axes[0].set_ylabel("S1 · unità esportata PLANT")
    axes[1].set_ylabel("Score / propria q99")
    axes[1].set_xlabel(
        "Finestre FLAG0 valutabili ordinate nel giorno (pause non rappresentate in scala)"
    )
    for axis in axes:
        axis.grid(axis="y", color="#E5E7EB")
        axis.legend(fontsize=8, frameon=False, loc="upper left")
    fig.suptitle(
        f"{case.machine} {case['head']} · {case.day} · caso {case.decision}\n"
        f"Intero giorno FLAG0 disponibile: {len(table):,} finestre; linea verticale = caso mostrato"
    )
    fig.text(
        0.5,
        0.01,
        "Finestre60s stride10s sovrapposte; unità fisiche/fuso da confermare. "
        "Nessuna conversione ×1000.",
        ha="center",
        fontsize=8,
    )
    fig.tight_layout(rect=(0, 0.03, 1, 0.92))
    fig.savefig(path, dpi=160)
    fig.savefig(path.with_suffix(".svg"))
    plt.close(fig)


def report():
    frozen()
    daily = pd.read_csv(OUT / "daily_comparison.csv")
    policies = source.read(OUT / "POLICIES.json")
    old_policies = source.read(PARENT / "POLICIES.json")
    rows = []
    for (machine, cohort), group in daily.groupby(["machine", "cohort"]):
        total = group.rows.sum()
        base = group.baseline_scoreable.sum()
        rows.append(
            {
                "machine": machine,
                "cohort": cohort,
                "windows": int(total),
                "coverage_pct": 100 * total / base if base else np.nan,
                **{
                    f"alert_{v}_pct": 100 * group["alert_" + v].sum() / total if total else np.nan
                    for v in ("D", "H", "G")
                },
                **{
                    name: int(group[name].sum())
                    for name in [
                        "restano",
                        "spariscono",
                        "nuove",
                        "sig1_exceed_h",
                        "sig1_exceed_g",
                        "common_applied",
                        "h_only_vs_g",
                        "g_only_vs_h",
                    ]
                },
                "seed_cv_D_pct": 100 * old_policies[machine]["D"]["seed_cv"],
                **{f"seed_cv_{v}_pct": 100 * policies[machine][v]["seed_cv"] for v in VARIANTS},
                "calibration_coverage_pct": 100
                * min(policies[machine][v]["coverage_vs_d"] for v in VARIANTS),
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(OUT / "summary.csv", index=False)
    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    for cohort in ("FLAG0", "ALL"):
        data = summary.loc[summary.cohort.eq(cohort)].set_index("machine")
        axis = data[[f"alert_{v}_pct" for v in ("D", "H", "G")]].plot.bar(
            figsize=(10, 5),
            color=["#929BA5", "#3D5A80", "#E09F3E"],
            edgecolor="#263238",
            linewidth=0.4,
        )
        axis.set_title(
            f"Finestre segnalate · {cohort}\nStesse finestre comuni; "
            "q99 propria, test successivo alla calibrazione"
        )
        axis.set_ylabel("Finestre segnalate (%)")
        axis.set_xlabel("Macchina")
        axis.legend(
            [
                "D · precedente peer",
                "H · solo storico individuale",
                "G · storico + comune limitato",
            ],
            frameon=False,
        )
        axis.tick_params(axis="x", rotation=0)
        axis.grid(axis="y", color="#E5E7EB")
        plt.tight_layout()
        plt.savefig(figures / f"alert_comparison_{cohort}.png", dpi=160)
        plt.savefig(figures / f"alert_comparison_{cohort}.svg")
        plt.close()
    references = pd.read_csv(OUT / "raw_reference.csv")
    cases = pd.read_csv(OUT / "case_windows.csv", dtype={"day": str})
    case_links = []
    for _, case in cases.iterrows():
        name = f"raw_{case.machine}_{case['head']}_{case.day}_{case.decision}_{case.case_scope}.png"
        chart_case(case, references, figures / name)
        day_name = name.replace("raw_", "day_")
        chart_day(case, figures / day_name)
        case_links.append(
            f"- [{case.machine} {case['head']} {case.day}: {case.decision}](figures/{name})"
        )
        case_links.append(f"  [S1 e score nel giorno](figures/{day_name})")
    losses = []
    for variant in ("D", "H", "G"):
        path = (
            PARENT / "models/B600/manifest.json"
            if variant == "D"
            else OUT / "branches" / variant / "models/E_R1/manifest.json"
        )
        for seed, history in source.read(path)["history"].items():
            losses.append(
                {
                    "variant": variant,
                    "seed": seed,
                    "loss": history["best_validation_loss"],
                    "best_epoch": history["best_epoch"],
                }
            )
    pd.DataFrame(losses).to_csv(OUT / "validation_loss.csv", index=False)
    compact = summary.loc[
        summary.cohort.eq("FLAG0"),
        [
            "machine",
            "windows",
            "alert_D_pct",
            "alert_H_pct",
            "alert_G_pct",
            "restano",
            "spariscono",
            "nuove",
        ],
    ]
    lines = [
        f"# {RUN_ID}",
        "",
        "## Confronto primario FLAG0",
        "",
        source.markdown_table(compact.round(4)),
        "",
        "D: rete precedente. H: stessa architettura riaddestrata, S1 confrontata "
        "solo con il proprio fit storico. G: come H, compensazione comune limitata "
        "al movimento proprio concorde; le altre tre feature sono identiche a D.",
        "",
        "Il comune non può amplificare o invertire lo scostamento di S1. "
        "Questo vincolo sugli ingressi non garantisce meno alert dell'intera rete, "
        "che è riaddestrata e calibrata con una propria q99.",
        "",
        "Le quote sono segnalazioni, non falsi allarmi o guasti certificati. "
        "Le finestre60s hanno stride10s e non sono eventi indipendenti.",
        "",
        "## Tutte le coorti e stabilità",
        "",
        source.markdown_table(summary.round(4)),
        "",
        "## Grafici grezzi",
        "",
        "Assi originali esportati PLANT, senza conversioni non certificate. "
        "Grigio: q10–q90/mediana fit della testina. Arancione: min–max/mediana finestra60s. "
        "Linee S1: centro individuale e centro più la componente comune "
        "effettivamente rimossa.",
        "",
        *case_links,
        "",
        "## Limiti",
        "",
        "Riferimenti individuali fissi dal solo fit; nessun nuovo regime futuro "
        "assorbito automaticamente. G considera nullo un movimento nella direzione "
        "del gruppo fino alla sua ampiezza: non cerca un difetto di risposta rispetto "
        "al gruppo se la testina resta sul suo livello o si muove meno. "
        "Il comune resta registrato.",
        "",
        "Le altre feature restano peer-normalizzate e possono ancora generare alert. "
        "La q99 della rete è locale alla macchina con uguale peso alle testine; "
        "non è una mediana grezza di S1.",
        "",
        "M0/M1/M2/M5 donor; M4 fuori dai pesi. M3 N/D, M6 separata. "
        "Test retrospettivo, nessuna adozione o modifica tesi.",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def verify():
    frozen()
    models, policies = load_models(), source.read(OUT / "POLICIES.json")
    checks = {}
    for machine in MACHINES:
        for variant in VARIANTS:
            data = pd.read_parquet(
                OUT / "branches" / variant / "calibration" / f"{machine}.parquet"
            )
            checks[f"{machine}_{variant}_q99"] = bool(
                np.isclose(
                    source.q99(data),
                    policies[machine][variant]["threshold"],
                    rtol=1e-12,
                    atol=1e-12,
                )
            )
            checks[f"{machine}_{variant}_scores"] = bool(
                np.allclose(models[variant].score(data).score, data.score, rtol=1e-6, atol=1e-8)
            )
            check_guard(data)
    independent = source.read(OUT / "INDEPENDENT_AUDIT.json")
    checks["independent"] = independent["status"] == "PASS"
    summary = pd.read_csv(OUT / "summary.csv")
    coverage = bool(
        summary.coverage_pct.dropna().ge(95).all() and summary.calibration_coverage_pct.ge(95).all()
    )
    checks["sig1_exceedance_not_increased"] = bool(
        (summary.sig1_exceed_g <= summary.sig1_exceed_h).all()
    )
    technical = all(checks.values())
    source.dump(
        OUT / "VALIDATION.json",
        {
            "technical_status": "PASS" if technical else "FAIL",
            "coverage_gate": coverage,
            "checks": checks,
        },
    )
    if not technical:
        raise RuntimeError(checks)
    source.dump(
        OUT / "STATUS.json",
        {"status": "COMPLETE_DIAGNOSTIC_ONLY", "coverage_gate": coverage, "adoption": False},
    )
    outputs = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "COMPLETE.json")
    source.dump(
        OUT / "COMPLETE.json",
        {
            "status": "COMPLETE_DIAGNOSTIC_ONLY",
            "freeze_sha256": source.sha256(OUT / "FREEZE.json"),
            "outputs": [
                {
                    "path": str(p.relative_to(OUT)).replace("\\", "/"),
                    "sha256": source.sha256(p),
                    "bytes": p.stat().st_size,
                }
                for p in outputs
            ],
        },
    )
    print("VERIFIED", technical, coverage, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage", choices=["freeze", "prepare", "train", "calibrate", "evaluate", "report", "verify"]
    )
    globals()[parser.parse_args().stage]()
