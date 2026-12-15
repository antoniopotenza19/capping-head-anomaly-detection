"""Explicit fresh CORE4/G training, calibration and evaluation from daily raw files.

This creates a NEW diagnostic run. It never replaces the preserved final model.
"""

from __future__ import annotations

import argparse
import json
import platform
import re
import sys
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "backend"))


def sha(path: Path) -> str:
    """Hash the actual input bytes, without loading a measurement table."""
    import hashlib

    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path: Path, value: dict) -> None:
    """Write portable metadata, rejecting nonfinite values."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


def validate(config: dict, output: Path) -> list[dict]:
    """Require disjoint chronological phases and every raw/status input upfront."""
    import pandas as pd

    from app.workspace.pipeline_config import TrainingSettings

    required = ("fit", "validation", "calibration", "evaluation")
    allowed_training = {
        "batch_size",
        "max_epochs",
        "patience",
        "learning_rate",
        "augmentation_std",
        "min_delta",
    }
    if set(config.get("training", {})) - allowed_training:
        raise ValueError(
            "Training options must preserve the delivered masked CORE4 architecture."
        )
    config["training"] = TrainingSettings(**config.get("training", {})).model_dump(
        include=allowed_training
    )
    if not config.get("machines") or not config.get("donors"):
        raise ValueError("Declare machines and training donors explicitly.")
    if set(config["donors"]) - set(config["machines"]):
        raise ValueError("Every donor must have a machine configuration.")
    if len(set(config["donors"])) != len(config["donors"]):
        raise ValueError("Duplicate donors.")
    records = []
    roots = []
    for machine, spec in config["machines"].items():
        if not re.fullmatch(r"M\d+", machine):
            raise ValueError("Use logical machine IDs M0, M1, ... .")
        heads = spec["heads"]
        if set(spec["phases"]) != set(required):
            raise ValueError(
                "Declare exactly fit, validation, calibration and evaluation phases."
            )
        if set(spec.get("excluded_heads", [])) - set(heads):
            raise ValueError("Excluded heads must belong to this machine.")
        if len(set(heads)) != len(heads) or len(heads) < 4:
            raise ValueError("Require at least four unique heads.")
        if any(not re.fullmatch(r"H\d{2}", head) for head in heads):
            raise ValueError("Use logical head IDs H01, H02, ... .")
        data, status = (Path(spec[k]).resolve(strict=True) for k in ("data", "status"))
        roots.extend((data, status))
        previous = None
        declared_missing = set(spec.get("missing_days", []))
        declared_days = set()
        for phase in required:
            start, end = [datetime.strptime(s, "%Y%m%d") for s in spec["phases"][phase]]
            if start > end or (previous is not None and start <= previous):
                raise ValueError(f"Overlapping or unordered phases: {machine}/{phase}")
            previous = end
            for stamp in pd.date_range(start, end):
                day = stamp.strftime("%Y%m%d")
                declared_days.add(day)
                paths = [
                    data / "Daily data" / day / f"{head}_{day}.parquet"
                    for head in heads
                ]
                paths.append(status / "Daily status" / f"{day}_status.parquet")
                if day in declared_missing:
                    if any(p.exists() or p.is_symlink() for p in paths):
                        raise ValueError(
                            f"Declared missing day has input files: {machine}/{day}"
                        )
                    records.extend({"path": str(p), "absent": True} for p in paths)
                    continue
                for path in paths:
                    resolved = path.resolve(strict=True)
                    if path.is_symlink() or not resolved.is_file():
                        raise ValueError(f"Not a regular input file: {path}")
                    records.append(
                        {
                            "path": str(resolved),
                            "sha256": sha(resolved),
                            "bytes": resolved.stat().st_size,
                        }
                    )
        if declared_missing - declared_days:
            raise ValueError("Missing days must belong to a declared phase.")
    for source in roots:
        if output.is_relative_to(source) or source.is_relative_to(output):
            raise ValueError("Keep the new output separate from raw inputs.")
    if output.exists():
        raise ValueError(
            "Output exists: choose a new run directory; no overwrite/resume."
        )
    return records


def prepare(config: dict, output: Path) -> dict:
    """Extract audited windows, fit P1/G on fit only and freeze the new populations."""
    import numpy as np

    from app.anomaly_detection.shift.common import RawShiftConfig
    from app.anomaly_detection.shift.history import fit_history, transform_history
    from app.anomaly_detection.preprocessing.day import (
        canonical,
        clean,
        sig1_providers,
    )
    from app.anomaly_detection.preprocessing.masks import apply_mask
    from app.anomaly_detection.preprocessing.peer import PeerP1
    from app.anomaly_detection.preprocessing.production import PreprocessingConfig
    from scripts import run_plant_normalized_periods as raw

    raw.OUT = output / "window_cache"
    population = {}
    for machine, spec in config["machines"].items():
        heads = spec["heads"]
        data, status = Path(spec["data"]), Path(spec["status"])
        # The frozen extractor reads data and status from independent roots.
        raw.kernel.RAW, raw.kernel.HEADS = status, heads
        fit_start, fit_end = spec["phases"]["fit"]
        for day in raw.days(fit_start, fit_end):
            record = raw.extract_day(machine, day, data, heads)
            require_audit(record, set(spec.get("missing_days", [])))
        cadence = raw.requirement(
            {"fit_start": fit_start, "fit_end": fit_end}, machine, heads
        )
        write(output / "references" / f"{machine}_cadence.json", cadence)
        frames = {}
        for phase, (start, end) in spec["phases"].items():
            frame, _, audits = raw.load_phase(
                machine, start, end, phase, cadence, data, heads
            )
            require_audit({"audit": audits}, set(spec.get("missing_days", [])))
            frames[phase] = canonical(
                apply_mask(frame, set(spec.get("excluded_heads", [])))
            )
        processor = PeerP1(PreprocessingConfig(machine=machine, heads=tuple(heads)))
        processor.fit(frames["fit"])
        write(output / "references" / f"{machine}_p1.json", processor.export_state())
        transformed = {
            phase: processor.transform(frame) for phase, frame in frames.items()
        }
        history = fit_history(
            transformed["fit"],
            clean(transformed["fit"]) & transformed["fit"].anchor,
            RawShiftConfig(),
        )
        write(output / "references" / f"{machine}_g.json", history)
        population[machine] = {}
        for phase, frame in transformed.items():
            current = transform_history(frame, history, sig1_providers(frame))
            frame["z_Signal1"] = current.sig1_z_g
            finite = np.isfinite(
                frame[["z_" + f for f in processor.config.features]]
            ).all(axis=1)
            frame["scoreable"] &= finite & current.sig1_scoreable
            frame["original_flag0_clean"] = clean(frame)
            selected = frame.scoreable.copy()
            if phase != "evaluation":
                selected &= clean(frame) & frame.anchor
            if phase == "fit":
                selected &= (
                    np.abs(frame[["z_" + f for f in processor.config.features]])
                    .max(axis=1)
                    .le(3.5)
                )
            population[machine][phase] = {
                "total": len(frame),
                "selected": int(selected.sum()),
            }
            folder = output / "prepared"
            folder.mkdir(exist_ok=True)
            frame.loc[~selected].to_parquet(
                folder / f"{machine}_{phase}_excluded.parquet", index=False
            )
            part = frame.loc[selected].copy()
            if part.empty:
                raise ValueError(f"No scoreable population: {machine}/{phase}")
            part.to_parquet(folder / f"{machine}_{phase}.parquet", index=False)
        print("PREPARED", machine, flush=True)
    write(output / "POPULATION.json", population)
    return population


def require_audit(record: dict, missing_days: set | None = None) -> None:
    """Reject absent/incompatible schemas and status, without inventing a mapping."""
    audit = [
        row for row in record["audit"] if row["day"] not in (missing_days or set())
    ]
    if any(
        row.get("schema") != "OK" or row.get("status_note") != "OK" for row in audit
    ):
        raise ValueError(
            "Incompatible/missing raw schema or status; inspect window_cache audit."
        )


def train_and_score(config: dict, output: Path) -> None:
    """Train three seeds, calibrate per machine and evaluate without updating references."""
    import pandas as pd

    from app.analytics.week_calibration import DayCalibration
    from app.anomaly_detection.autoencoder.ensemble import (
        MaskedEnsemble,
        check_windows,
        matrix,
    )
    from app.anomaly_detection.autoencoder.masking import (
        MaskedTrainingConfig,
        fit_masked_autoencoder,
    )
    from app.anomaly_detection.statistics.weights import hierarchical_weights

    fit, validation = [
        pd.concat(
            [
                pd.read_parquet(output / "prepared" / f"{m}_{p}.parquet")
                for m in config["donors"]
            ],
            ignore_index=True,
        )
        for p in ("fit", "validation")
    ]
    for phase, frame in (("fit", fit), ("validation", validation)):
        check_windows(frame, phase)
    if any(len(fit.loc[fit.machine.eq(m)]) < 1000 for m in config["donors"]):
        raise ValueError("Require at least 1000 fit rows per donor.")
    rules = {
        "batch_size": 512,
        "max_epochs": 60,
        "patience": 8,
        "learning_rate": 0.001,
        "augmentation_std": 0.0,
        **config.get("training", {}),
    }
    models, histories = {}, {}
    for seed in (42, 2026, 7):
        recipe = MaskedTrainingConfig(seed=seed, **rules)
        fitted = fit_masked_autoencoder(
            matrix(fit),
            matrix(validation),
            hierarchical_weights(fit),
            hierarchical_weights(validation),
            recipe,
        )
        models[seed] = fitted.model
        histories[seed] = {
            "config": asdict(recipe),
            "best_epoch": fitted.best_epoch,
            "best_validation_loss": fitted.best_validation_loss,
            "epochs": fitted.history,
        }
    ensemble = MaskedEnsemble(models, tuple(config["donors"]), histories)
    ensemble.save(output / "models/E_R1")
    policies, summary = {}, []
    for machine in config["machines"]:
        calibration = pd.read_parquet(
            output / "prepared" / f"{machine}_calibration.parquet"
        )
        check_windows(calibration, "calibration")
        scores = ensemble.score(calibration)
        if scores.day.nunique() < 3 or scores.endpoint.nunique() < 200:
            raise ValueError(
                "Calibration requires three productive days and 200 distinct anchors."
            )
        threshold = DayCalibration(scores[["day", "head", "score"]]).threshold()
        policies[machine] = {
            "threshold": threshold,
            "quantile": 0.99,
            "weighting": "equal_head",
            "comparison": ">",
        }
        for phase in ("calibration", "evaluation"):
            frame = pd.read_parquet(output / "prepared" / f"{machine}_{phase}.parquet")
            predicted = ensemble.score(frame)
            predicted["threshold"], predicted["alert"] = threshold, predicted.score.gt(
                threshold
            )
            predicted.to_parquet(
                output / f"{machine}_{phase}_scores.parquet", index=False
            )
            summary.append(
                {
                    "machine": machine,
                    "phase": phase,
                    "scoreable": len(predicted),
                    "alerts": int(predicted.alert.sum()),
                }
            )
    write(output / "POLICIES.json", policies)
    pd.DataFrame(summary).to_csv(output / "summary.csv", index=False)


def main() -> None:
    """Check only by default; require --execute for raw extraction and fitting."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--execute", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    output = args.output.resolve()
    if output.is_relative_to(ROOT / "models"):
        raise ValueError(
            "Never create a reproduction inside the delivered model package."
        )
    records = validate(config, output)
    if not args.execute:
        print(
            json.dumps(
                {
                    "status": "INPUTS_VERIFIED",
                    "files": len(records),
                    "fitting_executed": False,
                },
                indent=2,
            )
        )
        return
    output.mkdir(parents=True)
    sources = [
        *ROOT.joinpath("backend/app/anomaly_detection").rglob("*.py"),
        ROOT / "backend/scripts/run_plant_normalized_periods.py",
        ROOT / "backend/scripts/run_m0_representative_period.py",
        ROOT / "backend/scripts/run_m2_segmented_windows.py",
        Path(__file__),
    ]
    sources.extend(ROOT.joinpath("backend/app/analytics").glob("*.py"))
    from importlib.metadata import version

    versions = {
        name: version(name)
        for name in ("torch", "numpy", "pandas", "polars", "pyarrow", "scikit-learn")
    }
    write(
        output / "FREEZE.json",
        {
            "config": config,
            "raw_inputs": records,
            "code": {p.relative_to(ROOT).as_posix(): sha(p) for p in sources},
            "python": platform.python_version(),
            "libraries": versions,
            "status": "NEW_DIAGNOSTIC_RUN",
            "original_final_model_modified": False,
        },
    )
    try:
        prepare(config, output)
        train_and_score(config, output)
        for record in records:
            if record.get("absent"):
                if Path(record["path"]).exists():
                    raise ValueError(
                        "A declared missing raw input appeared during computation."
                    )
                continue
            if sha(Path(record["path"])) != record["sha256"]:
                raise ValueError("Raw input changed during computation.")
        frozen = json.loads((output / "FREEZE.json").read_text(encoding="utf-8"))
        if any(
            sha(ROOT / name) != expected for name, expected in frozen["code"].items()
        ):
            raise ValueError("Source code changed during computation.")
        artifacts = [
            {"path": p.relative_to(output).as_posix(), "sha256": sha(p)}
            for p in sorted(output.rglob("*"))
            if p.is_file()
        ]
        write(
            output / "COMPLETE.json",
            {
                "status": "COMPLETE_DIAGNOSTIC_ONLY",
                "outputs": artifacts,
                "bitwise_historical_parity_claimed": False,
            },
        )
    except Exception as exc:
        write(output / "FAILED.json", {"error": str(exc)})
        raise
    print(output)


if __name__ == "__main__":
    main()
