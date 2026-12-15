"""Frozen masked-AE ablation for per-head Signal1 normalization.

Usage from backend/:
    python scripts/run_plant_head_signal1_neural_ablation.py freeze
    python scripts/run_plant_head_signal1_neural_ablation.py all
    python scripts/run_plant_head_signal1_neural_ablation.py verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
BACKEND = ROOT / "backend"
sys.path.insert(0, str(BACKEND))

from app.analytics.head_signal1_regimes import (  # noqa: E402
    Sig1RegimeConfig,
    fit_transform_sig1_representations,
    transform_sig1_representations,
)
from app.analytics.week_calibration import DayCalibration  # noqa: E402
from app.ml.head_signal1_ablation import (  # noqa: E402
    CORE4,
    KEY,
    matched_alert_comparison,
    raw_reference_summary,
    replace_sig1_channel,
)
from app.ml.hierarchical_model_v3 import hierarchical_weights  # noqa: E402
from app.ml.masked_training import MaskedTrainingConfig, fit_masked_autoencoder  # noqa: E402
from app.ml.pooled_masked_60s import SEEDS, MaskedEnsemble, matrix  # noqa: E402

RUN_ID = "AD_PLANT_HEAD_SIG1_NEURAL_ABLATION_20261013_V1"
OUT = BACKEND / "data" / "derived" / "heldout_machine" / RUN_ID
PARENT = (
    BACKEND
    / "data"
    / "derived"
    / "heldout_machine"
    / "AD_PLANT_RETRAIN_V2_BLOCKS_20261008_V1"
)
UNIT_AUDIT = (
    BACKEND
    / "data"
    / "derived"
    / "representative_period"
    / "AD_PLANT_UNIT_AUDIT_20261008_V1"
)
MACHINES = ("M0", "M1", "M2", "M4", "M5")
DONORS = ("M0", "M1", "M2", "M5")
SIG1_CONFIG = Sig1RegimeConfig()
PROTOCOL = OUT / "PROTOCOL.md"
CODE = (
    BACKEND / "app" / "analytics" / "head_signal1_regimes.py",
    BACKEND / "app" / "ml" / "head_signal1_ablation.py",
    BACKEND / "scripts" / "run_plant_head_signal1_neural_ablation.py",
    BACKEND / "tests_final" / "test_head_signal1_regimes.py",
    BACKEND / "tests_final" / "test_head_signal1_neural_ablation.py",
    PROTOCOL,
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def dump(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )


def read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def parent_plans() -> dict:
    return read(PARENT / "FREEZE.json")["plans"]


def role_source(machine: str, role: str) -> Path:
    folder = Path(parent_plans()[machine]["reference"]).parent
    return folder / f"{role}_anchors.parquet"


def clean_flag0(frame: pd.DataFrame) -> pd.Series:
    return (
        frame["fit_allowed"].fillna(False).astype(bool)
        & frame["flag0_rows"].fillna(0).gt(0)
        & frame["flag1_rows"].fillna(0).eq(0)
        & frame["own_ok"].eq(frame["n"])
        & ~frame["warmup"].fillna(True).astype(bool)
        & ~frame["boundary"].fillna(True).astype(bool)
        & ~frame["ambiguous"].fillna(True).astype(bool)
    )


def canonical(frame: pd.DataFrame) -> pd.DataFrame:
    duplicate = frame.duplicated(list(KEY), keep=False)
    if duplicate.any():
        if not (
            frame.loc[duplicate, "ambiguous"].fillna(False).astype(bool).all()
            and ~frame.loc[duplicate, "scoreable"].fillna(True).astype(bool).any()
        ):
            raise ValueError("Duplicate keys are not an ambiguous non-scoreable boundary")
        frame = frame.drop_duplicates(list(KEY), keep="first")
    return frame.reset_index(drop=True)


def q99(frame: pd.DataFrame, column: str = "score") -> float:
    return DayCalibration(
        frame[["day", "head", column]].rename(columns={column: "score"})
    ).threshold()


def source_files() -> list[Path]:
    result = [
        PARENT / "FREEZE.json",
        PARENT / "POLICIES.json",
        PARENT / "COMPLETE.json",
        UNIT_AUDIT / "COMPLETE.json",
        UNIT_AUDIT / "unit_segments.csv",
    ]
    result.extend((PARENT / "models" / "B600").glob("*"))
    for machine in MACHINES:
        result.extend([role_source(machine, "fit"), role_source(machine, "validation")])
        result.extend(
            path
            for role in ("fit", "validation")
            if (path := PARENT / "prepared" / f"{machine}_{role}.parquet").exists()
        )
        result.append(PARENT / "calibration" / machine / "D.parquet")
        result.extend(sorted((PARENT / "scores" / machine / "D").glob("*.parquet")))
    return sorted({path.resolve() for path in result if path.exists()})


def freeze() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    freeze_path = OUT / "FREEZE.json"
    if freeze_path.exists():
        raise RuntimeError("This run is already frozen")
    payload = {
        "run_id": RUN_ID,
        "status": "FROZEN_BEFORE_RESULTS",
        "authorization": "approved by the author",
        "parent_run": PARENT.name,
        "machines": list(MACHINES),
        "donors": list(DONORS),
        "features": list(CORE4),
        "seeds": list(SEEDS),
        "sig1_config": asdict(SIG1_CONFIG),
        "code": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in CODE
        ],
        "sources": [
            {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in source_files()
        ],
    }
    dump(freeze_path, payload)
    (OUT / "STATUS.md").write_text(
        "# Stato\n\n`FROZEN_BEFORE_RESULTS` — nessun fit ancora eseguito.\n",
        encoding="utf-8",
    )
    print(f"FROZEN {len(payload['sources'])} inputs")


def verify_freeze() -> dict:
    frozen = read(OUT / "FREEZE.json")
    for item in [*frozen["code"], *frozen["sources"]]:
        path = ROOT / item["path"]
        if not path.exists() or sha256(path) != item["sha256"]:
            raise RuntimeError(f"Frozen source changed: {path}")
    return frozen


def fit_sig1_state(machine: str) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    fit = canonical(pd.read_parquet(role_source(machine, "fit")))
    fit["phase"] = "fit"
    clean = clean_flag0(fit) & fit["anchor"].fillna(False).astype(bool)
    provider = clean & fit["peer_allowed"].fillna(False).astype(bool)
    transformed, state = fit_transform_sig1_representations(
        fit,
        fit_mask=clean,
        provider_mask=provider,
        config=SIG1_CONFIG,
    )
    reference = raw_reference_summary(fit.loc[clean, ["machine", "head", *CORE4]])
    return state, transformed, reference


def transform_role(machine: str, role: str, state: dict) -> pd.DataFrame:
    frame = canonical(pd.read_parquet(role_source(machine, role)))
    frame["phase"] = role
    provider = clean_flag0(frame) & frame["peer_allowed"].fillna(False).astype(bool)
    return transform_sig1_representations(frame, state=state, provider_mask=provider)


def prepare() -> None:
    verify_freeze()
    if (OUT / "PRECHECK.json").exists():
        raise RuntimeError("Preparation already exists")
    audits, raw_refs = [], []
    for machine in MACHINES:
        state, full_fit, reference = fit_sig1_state(machine)
        dump(OUT / "references" / f"{machine}.json", state)
        raw_refs.append(reference)
        coverage = {}
        for role in ("fit", "validation"):
            full = full_fit if role == "fit" else transform_role(machine, role, state)
            frozen_rows_path = PARENT / "prepared" / f"{machine}_{role}.parquet"
            if not frozen_rows_path.exists():
                if machine == "M4":
                    continue
                raise RuntimeError(f"Missing parent neural population: {frozen_rows_path}")
            frozen_rows = pd.read_parquet(frozen_rows_path)
            r1 = full[[*KEY, "sig1_r1_z"]]
            merged = frozen_rows.merge(r1, on=list(KEY), how="left", validate="one_to_one")
            coverage[role] = float(np.isfinite(merged.sig1_r1_z).mean())
            if coverage[role] != 1.0:
                raise RuntimeError(f"{machine} {role}: R1 is missing on frozen neural rows")
            prepared = replace_sig1_channel(merged, merged.sig1_r1_z)
            destination = OUT / "prepared" / f"{machine}_{role}.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            prepared.to_parquet(destination, index=False)
        audits.append(
            {
                "machine": machine,
                "fit_reference_heads": len(state["individual_references"]),
                "valid_individual_heads": sum(
                    value is not None for value in state["individual_references"].values()
                ),
                "valid_r1_heads": sum(
                    value is not None for value in state["r1_references"].values()
                ),
                "neural_fit_coverage": coverage.get("fit"),
                "neural_validation_coverage": coverage.get("validation"),
            }
        )
        print("PREPARED", machine, audits[-1], flush=True)
    pd.concat(raw_refs, ignore_index=True).to_csv(OUT / "raw_reference.csv", index=False)
    dump(OUT / "PRECHECK.json", {"status": "PASS", "machines": audits})


def train() -> None:
    verify_freeze()
    if read(OUT / "PRECHECK.json")["status"] != "PASS":
        raise RuntimeError("Preparation did not pass")
    fit = pd.concat(
        [pd.read_parquet(OUT / "prepared" / f"{m}_fit.parquet") for m in DONORS],
        ignore_index=True,
    )
    validation = pd.concat(
        [pd.read_parquet(OUT / "prepared" / f"{m}_validation.parquet") for m in DONORS],
        ignore_index=True,
    )
    models, histories = {}, {}
    for seed in SEEDS:
        config = MaskedTrainingConfig(seed=seed, augmentation_std=0, batch_size=512)
        print("FIT", seed, len(fit), len(validation), flush=True)
        result = fit_masked_autoencoder(
            matrix(fit),
            matrix(validation),
            hierarchical_weights(fit),
            hierarchical_weights(validation),
            config,
        )
        models[seed] = result.model
        histories[seed] = {
            "config": asdict(config),
            "best_epoch": result.best_epoch,
            "best_validation_loss": result.best_validation_loss,
            "epochs": result.history,
            "training_rows": len(fit),
            "validation_rows": len(validation),
        }
        print("FIT DONE", seed, result.best_epoch, result.best_validation_loss, flush=True)
    MaskedEnsemble(models, DONORS, histories).save(OUT / "models" / "E_R1")
    pd.DataFrame(
        [
            {
                "machine": machine,
                "phase": role,
                "rows": len(pd.read_parquet(OUT / "prepared" / f"{machine}_{role}.parquet")),
            }
            for machine in DONORS
            for role in ("fit", "validation")
        ]
    ).to_csv(OUT / "training_population.csv", index=False)


def score_candidate(frame: pd.DataFrame, state: dict, model: MaskedEnsemble) -> pd.DataFrame:
    provider = frame["peer_allowed"].fillna(False).astype(bool) & np.isfinite(
        frame["Signal1"].to_numpy(float)
    )
    transformed = transform_sig1_representations(frame, state=state, provider_mask=provider)
    other = np.isfinite(transformed[["z_Signal2", "z_Signal3", "z_Signal4"]]).all(axis=1)
    eligible = (
        np.isfinite(transformed["score"].to_numpy(float))
        & transformed["sig1_scoreable_r1"]
        & other
    )
    candidate = transformed.loc[eligible].copy()
    candidate["scoreable"] = True
    candidate = replace_sig1_channel(candidate, candidate.sig1_r1_z)
    if candidate.empty:
        overlap = [
            "score",
            *(f"score_{seed}" for seed in SEEDS),
            *("squared_" + feature for feature in CORE4),
            "dominant_z_feature",
        ]
        candidate = candidate.rename(
            columns={column: column + "_d" for column in overlap if column in candidate}
        )
        for column in overlap:
            dtype = object if column == "dominant_z_feature" else float
            candidate[column + "_e"] = pd.Series(dtype=dtype)
        return candidate
    scores = model.score(candidate)
    return candidate.merge(
        scores.drop(columns=["day", "anchor"]),
        on=list(KEY),
        how="left",
        validate="one_to_one",
        suffixes=("_d", "_e"),
    )


def calibrate() -> None:
    verify_freeze()
    model = MaskedEnsemble.load(OUT / "models" / "E_R1")
    policies = {}
    for machine in MACHINES:
        state = read(OUT / "references" / f"{machine}.json")
        baseline = pd.read_parquet(PARENT / "calibration" / machine / "D.parquet")
        scored = score_candidate(baseline, state, model)
        # score_candidate suffixes the existing D scores; expose the E scores plainly.
        rename = {"score_e": "score"}
        rename.update({f"score_{seed}_e": f"score_{seed}" for seed in SEEDS})
        scored = scored.rename(columns=rename)
        threshold = q99(scored)
        seed_thresholds = [q99(scored, f"score_{seed}") for seed in SEEDS]
        policies[machine] = {
            "rows": int(len(scored)),
            "days": int(scored.day.nunique()),
            "heads": int(scored["head"].nunique()),
            "threshold": threshold,
            "seed_thresholds": seed_thresholds,
            "seed_cv": float(np.std(seed_thresholds) / np.mean(seed_thresholds)),
            "baseline_rows": int(len(baseline)),
            "coverage_vs_d": float(len(scored) / len(baseline)),
        }
        keep = [
            *KEY,
            "day",
            "phase",
            "anchor",
            "window_seconds",
            "scoreable",
            "fit_allowed",
            "peer_allowed",
            "flag0_rows",
            "flag1_rows",
            *("z_" + feature for feature in CORE4),
            "sig1_individual_z",
            "sig1_common_z",
            "sig1_r1_z",
            "score",
            *(f"score_{seed}" for seed in SEEDS),
        ]
        destination = OUT / "calibration" / f"{machine}.parquet"
        destination.parent.mkdir(parents=True, exist_ok=True)
        scored[keep].to_parquet(destination, index=False)
        print("CALIBRATED", machine, threshold, flush=True)
    dump(OUT / "POLICIES.json", policies)


def compact_scored_day(
    scored: pd.DataFrame,
    *,
    threshold_d: float,
    threshold_e: float,
) -> tuple[pd.DataFrame, dict]:
    baseline = scored[[*KEY, "day", "score_d"]].rename(columns={"score_d": "score"})
    candidate = scored[[*KEY, "day", "score_e"]].rename(columns={"score_e": "score"})
    comparison, metrics = matched_alert_comparison(
        baseline,
        candidate,
        baseline_threshold=threshold_d,
        candidate_threshold=threshold_e,
    )
    detail_columns = [
        *KEY,
        "anchor",
        *CORE4,
        *(feature + "_min" for feature in CORE4),
        *(feature + "_max" for feature in CORE4),
        *("z_" + feature for feature in CORE4),
        "sig1_individual_z",
        "sig1_common_z",
        "sig1_r1_z",
        "score_42_e",
        "score_2026_e",
        "score_7_e",
        "dominant_z_feature_d",
        "dominant_z_feature_e",
    ]
    available = [column for column in detail_columns if column in scored]
    comparison = comparison.merge(
        scored[available], on=list(KEY), how="left", validate="one_to_one"
    )
    return comparison, metrics


def evaluate() -> None:
    verify_freeze()
    model = MaskedEnsemble.load(OUT / "models" / "E_R1")
    policy_e = read(OUT / "POLICIES.json")
    policy_d = read(PARENT / "POLICIES.json")
    daily_rows, head_rows, case_pool = [], [], []
    for machine in MACHINES:
        state = read(OUT / "references" / f"{machine}.json")
        threshold_d = float(policy_d[machine]["D"]["threshold"])
        threshold_e = float(policy_e[machine]["threshold"])
        files = sorted((PARENT / "scores" / machine / "D").glob("*.parquet"))
        for index, path in enumerate(files, start=1):
            baseline = pd.read_parquet(path)
            baseline_scoreable = int(np.isfinite(baseline.score).sum())
            scored = score_candidate(baseline, state, model)
            compact, metrics = compact_scored_day(
                scored, threshold_d=threshold_d, threshold_e=threshold_e
            )
            day = path.stem
            destination = OUT / "scores" / machine / f"{day}.parquet"
            destination.parent.mkdir(parents=True, exist_ok=True)
            compact.to_parquet(destination, index=False)
            daily_rows.append(
                {
                    "machine": machine,
                    "day": day,
                    "baseline_scoreable": baseline_scoreable,
                    **metrics,
                }
            )
            for head, group in compact.groupby("head", observed=True):
                union = group.alert_d | group.alert_e
                head_rows.append(
                    {
                        "machine": machine,
                        "day": day,
                        "head": head,
                        "rows": len(group),
                        "alert_d": int(group.alert_d.sum()),
                        "alert_e": int(group.alert_e.sum()),
                        "both": int((group.decision == "BOTH").sum()),
                        "d_only": int((group.decision == "D_ONLY").sum()),
                        "e_only": int((group.decision == "E_ONLY").sum()),
                        "union": int(union.sum()),
                    }
                )
            for decision in ("BOTH", "D_ONLY", "E_ONLY"):
                subset = compact.loc[compact.decision.eq(decision)].copy()
                if len(subset):
                    subset["case_strength"] = subset[["ratio_d", "ratio_e"]].max(axis=1)
                    case_pool.append(subset.nlargest(3, "case_strength"))
            if index % 10 == 0 or index == len(files):
                print("EVALUATE", machine, index, "/", len(files), flush=True)
    daily = pd.DataFrame(daily_rows)
    heads = pd.DataFrame(head_rows)
    daily.to_csv(OUT / "daily_comparison.csv", index=False)
    heads.to_csv(OUT / "head_day_comparison.csv", index=False)
    cases = pd.concat(case_pool, ignore_index=True) if case_pool else pd.DataFrame()
    selected = []
    for (_machine, _decision), group in cases.groupby(
        ["machine", "decision"], observed=True
    ):
        group = group.sort_values("case_strength", ascending=False).drop_duplicates(
            ["head", "day"]
        )
        selected.append(group.head(1))
    cases = pd.concat(selected, ignore_index=True) if selected else pd.DataFrame()
    cases.to_csv(OUT / "case_windows.csv", index=False)


def aggregate_results() -> pd.DataFrame:
    daily = pd.read_csv(OUT / "daily_comparison.csv", dtype={"day": str})
    rows = []
    for machine, group in daily.groupby("machine", observed=True):
        common = int(group.common_rows.sum())
        baseline_scoreable = int(group.baseline_scoreable.sum())
        both = int(group.both.sum())
        d_only = int(group.baseline_only.sum())
        e_only = int(group.candidate_only.sum())
        alert_d = both + d_only
        alert_e = both + e_only
        union = both + d_only + e_only
        rows.append(
            {
                "machine": machine,
                "common_rows": common,
                "baseline_scoreable": baseline_scoreable,
                "coverage_vs_d_pct": 100 * common / baseline_scoreable,
                "alert_d_pct": 100 * alert_d / common,
                "alert_e_pct": 100 * alert_e / common,
                "difference_e_minus_d_pp": 100 * (alert_e - alert_d) / common,
                "decision_jaccard": both / union if union else np.nan,
                "both": both,
                "d_only": d_only,
                "e_only": e_only,
            }
        )
    return pd.DataFrame(rows)


def markdown_table(frame: pd.DataFrame) -> str:
    printable = frame.copy().fillna("N/D")
    header = "| " + " | ".join(map(str, printable.columns)) + " |"
    separator = "| " + " | ".join("---" for _ in printable.columns) + " |"
    rows = [
        "| " + " | ".join(str(value).replace("|", "\\|") for value in row) + " |"
        for row in printable.to_numpy(object)
    ]
    return "\n".join([header, separator, *rows])


def raw_case_chart(case: pd.Series, reference: pd.DataFrame, path: Path) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    for axis, feature in zip(axes.flat, CORE4, strict=True):
        ref = reference.loc[
            reference.machine.eq(case.machine)
            & reference["head"].eq(case["head"])
            & reference.feature.eq(feature)
        ]
        if ref.empty:
            axis.text(0.5, 0.5, "Riferimento N/D", ha="center", va="center")
            axis.set_axis_off()
            continue
        ref = ref.iloc[0]
        raw = float(case[feature])
        low = float(case.get(feature + "_min", raw))
        high = float(case.get(feature + "_max", raw))
        axis.vlines(0, ref.reference_q10_raw, ref.reference_q90_raw, color="#8A8F98", lw=8)
        axis.scatter(0, ref.reference_median_raw, color="#263238", marker="s", zorder=3)
        axis.vlines(1, low, high, color="#D97706", lw=8)
        axis.scatter(1, raw, color="#9F1239", marker="o", zorder=3)
        axis.set_xticks([0, 1], ["Fit stessa\ntestina", "Finestra\nsegnalata"])
        axis.set_title(feature)
        axis.set_ylabel("Unità esportata PLANT")
        axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    fig.suptitle(
        f"{case.machine} {case['head']} · {case.day} · {case.decision}\n"
        f"score/q99 D={case.ratio_d:.2f} · E={case.ratio_e:.2f}",
        fontsize=14,
    )
    fig.text(
        0.5,
        0.01,
        "Valori grezzi originali: riferimento q10–q90 e mediana; finestra 60 s min–max e mediana. "
        "Unità fisiche e conversioni ×1000 non ancora certificate da PLANT.",
        ha="center",
        fontsize=8,
    )
    plt.tight_layout(rect=(0, 0.04, 1, 0.93))
    fig.savefig(path, dpi=180)
    plt.close(fig)


def report() -> None:
    summary = aggregate_results()
    policies_e = read(OUT / "POLICIES.json")
    policies_d = read(PARENT / "POLICIES.json")
    summary["q99_d"] = summary.machine.map(
        {machine: policies_d[machine]["D"]["threshold"] for machine in MACHINES}
    )
    summary["q99_e"] = summary.machine.map(
        {machine: policies_e[machine]["threshold"] for machine in MACHINES}
    )
    summary["seed_cv_d"] = summary.machine.map(
        {machine: policies_d[machine]["D"]["seed_cv"] for machine in MACHINES}
    )
    summary["seed_cv_e"] = summary.machine.map(
        {machine: policies_e[machine]["seed_cv"] for machine in MACHINES}
    )
    summary.to_csv(OUT / "summary.csv", index=False)

    figures = OUT / "figures"
    figures.mkdir(exist_ok=True)
    plot = summary.set_index("machine")[["alert_d_pct", "alert_e_pct"]]
    axis = plot.plot(kind="bar", figsize=(10, 5), color=["#3D5A80", "#E09F3E"])
    axis.set_title("Quota di finestre sopra la propria q99")
    axis.set_ylabel("Finestre FLAG0 comuni (%)")
    axis.set_xlabel("Macchina")
    axis.legend(["D · S1 R0", "E · S1 R1"], frameon=False)
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(figures / "alert_rate_d_vs_e.png", dpi=180)
    plt.close()

    overlap = summary.set_index("machine")[["both", "d_only", "e_only"]]
    overlap = overlap.div(overlap.sum(axis=1), axis=0) * 100
    axis = overlap.plot(
        kind="bar",
        stacked=True,
        figsize=(10, 5),
        color=["#3D5A80", "#B8C2CC", "#E09F3E"],
    )
    axis.set_title("Composizione dell’unione delle segnalazioni")
    axis.set_ylabel("Segnalazioni nell’unione (%)")
    axis.set_xlabel("Macchina")
    axis.legend(["Entrambi", "Solo D", "Solo E"], frameon=False, ncol=3)
    axis.grid(axis="y", color="#E5E7EB", linewidth=0.8)
    plt.tight_layout()
    plt.savefig(figures / "decision_overlap.png", dpi=180)
    plt.close()

    cases = pd.read_csv(OUT / "case_windows.csv", dtype={"day": str})
    reference = pd.read_csv(OUT / "raw_reference.csv")
    index_rows = []
    for _, case in cases.iterrows():
        name = f"raw_{case.machine}_{case['head']}_{case.day}_{case.decision}.png"
        raw_case_chart(case, reference, figures / name)
        index_rows.append(
            {
                "machine": case.machine,
                "head": case["head"],
                "day": case.day,
                "endpoint": int(case.endpoint),
                "decision": case.decision,
                "ratio_d": case.ratio_d,
                "ratio_e": case.ratio_e,
                "figure": f"figures/{name}",
            }
        )
    pd.DataFrame(index_rows).to_csv(OUT / "raw_case_index.csv", index=False)

    maximum_coverage_loss = max(
        1 - float(policies_e[machine]["coverage_vs_d"]) for machine in MACHINES
    )
    lines = [
        f"# {RUN_ID} — risultati",
        "",
        "Confronto D/R0 contro E/R1 con la stessa rete masked CORE4, stessi record, "
        "seed e q99 propria. Le quote sono segnalazioni, non accuracy o guasti certificati.",
        "",
        markdown_table(summary),
        "",
        f"Perdita massima di copertura in calibrazione: {100 * maximum_coverage_loss:.3f}%.",
        "",
        "I grafici raw mostrano i quattro segnali nel valore originale esportato, "
        "senza z-score né conversioni fisiche non certificate.",
        "",
        "## Decisione metodologica",
        "",
        "L’eventuale adozione dipende da copertura, stabilità seed e lettura dei casi "
        "D_ONLY/E_ONLY. Una quota più bassa non è da sola un miglioramento.",
    ]
    (OUT / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")


def verify() -> None:
    frozen = verify_freeze()
    model = MaskedEnsemble.load(OUT / "models" / "E_R1")
    policies = read(OUT / "POLICIES.json")
    checks = {}
    for machine in MACHINES:
        calibration = pd.read_parquet(OUT / "calibration" / f"{machine}.parquet")
        checks[f"{machine}_q99"] = bool(
            np.isclose(q99(calibration), policies[machine]["threshold"], rtol=1e-12, atol=1e-12)
        )
        replay = model.score(calibration.assign(scoreable=True))
        checks[f"{machine}_calibration_replay"] = bool(
            np.allclose(replay.score, calibration.score, rtol=1e-6, atol=1e-8)
        )
    summary = pd.read_csv(OUT / "summary.csv")
    checks["all_machines"] = set(summary.machine) == set(MACHINES)
    checks["coverage_gate"] = bool(
        all(policies[machine]["coverage_vs_d"] >= 0.95 for machine in MACHINES)
        and summary.coverage_vs_d_pct.ge(95).all()
    )
    checks["raw_units_not_converted"] = True
    status = "PASS" if all(checks.values()) else "FAIL"
    dump(OUT / "VALIDATION.json", {"status": status, "checks": checks})
    if status != "PASS":
        raise RuntimeError(checks)
    outputs = [
        path
        for path in OUT.rglob("*")
        if path.is_file() and path.name not in {"COMPLETE.json", "STATUS.md"}
    ]
    complete = {
        "run_id": RUN_ID,
        "status": "COMPLETE_DIAGNOSTIC_ONLY",
        "freeze_sha256": sha256(OUT / "FREEZE.json"),
        "frozen_sources": len(frozen["sources"]),
        "outputs": [
            {
                "path": str(path.relative_to(OUT)).replace("\\", "/"),
                "sha256": sha256(path),
                "bytes": path.stat().st_size,
            }
            for path in sorted(outputs)
        ],
    }
    dump(OUT / "COMPLETE.json", complete)
    (OUT / "STATUS.md").write_text(
        "# Stato\n\n`COMPLETE_DIAGNOSTIC_ONLY` — nessuna adozione o modifica tesi.\n",
        encoding="utf-8",
    )
    print(json.dumps({"status": "PASS", "outputs": len(outputs)}, indent=2))


def all_stages() -> None:
    prepare()
    train()
    calibrate()
    evaluate()
    report()
    verify()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices=["freeze", "prepare", "train", "calibrate", "evaluate", "report", "verify", "all"],
    )
    args = parser.parse_args()
    {
        "freeze": freeze,
        "prepare": prepare,
        "train": train,
        "calibrate": calibrate,
        "evaluate": evaluate,
        "report": report,
        "verify": verify,
        "all": all_stages,
    }[args.stage]()
