"""Exercise the data-free handover using generated inputs, never industrial data."""

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def load_script(name):
    """Import a root command without confusing it with backend/scripts."""
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def synthetic(tmp_path_factory):
    """Generate valid daily data and status with a qualified four-head population."""
    folder = tmp_path_factory.mktemp("raw-reproduction") / "inputs"
    recipe = load_script("generate_synthetic_raw").generate(folder)
    return recipe


def test_preflight_has_no_side_effects_and_rejects_leakage(synthetic):
    """No-fit verification must reject intersecting phases before any output exists."""
    runner = load_script("reproduce_from_raw")
    config = json.loads(synthetic.read_text())
    output = synthetic.parent.parent / "no-write"
    records = runner.validate(config, output)
    assert len(records) == 40
    assert all(len(r["sha256"]) == 64 for r in records)
    assert not output.exists()
    config["machines"]["M0"]["phases"]["validation"] = ["20260103", "20260104"]
    with pytest.raises(ValueError, match="Overlapping"):
        runner.validate(config, output)
    assert not output.exists()


def test_missing_days_are_explicit_absences_not_silent_input_loss(synthetic):
    """Absent dates are recorded; a declared absence containing data is rejected."""
    runner = load_script("reproduce_from_raw")
    config = json.loads(synthetic.read_text())
    machine = config["machines"]["M0"]
    machine["phases"]["fit"][0] = "20251231"
    machine["missing_days"] = ["20251231"]
    records = runner.validate(config, synthetic.parent.parent / "absence-check")
    assert len([r for r in records if r.get("absent")]) == 5
    machine["missing_days"].append("20260101")
    with pytest.raises(ValueError, match="Declared missing day has input files"):
        runner.validate(config, synthetic.parent.parent / "absence-check")


@pytest.mark.parametrize("invalid", ["architecture", "phase", "head"])
def test_unknown_scientific_options_are_rejected_before_output(synthetic, invalid):
    """Reject configurations that would produce an incompatible or unverified run."""
    runner = load_script("reproduce_from_raw")
    config = json.loads(synthetic.read_text())
    if invalid == "architecture":
        config["training"]["hidden_dim"] = 64
    elif invalid == "phase":
        config["machines"]["M0"]["phases"]["unverified_extra"] = [
            "20260109",
            "20260109",
        ]
    else:
        config["machines"]["M0"]["excluded_heads"] = ["H99"]
    output = synthetic.parent.parent / "rejected"
    with pytest.raises(ValueError):
        runner.validate(config, output)
    assert not output.exists()


def test_reproduction_from_raw_completes_and_preserves_final_model(synthetic):
    """Real extractor, three fitted seeds and calibration must complete on synthetic raw."""
    output = synthetic.parent.parent / "result"
    package = ROOT / "models/final/PACKAGE.json"
    before = package.read_bytes()
    subprocess.run(  # noqa: S603 - fixed repository command and generated temporary inputs
        [
            sys.executable,
            str(ROOT / "scripts/reproduce_from_raw.py"),
            "--config",
            str(synthetic),
            "--output",
            str(output),
            "--execute",
        ],
        check=True,
        capture_output=True,
        text=True,
        timeout=300,  # Eight raw days plus cold ML imports on Windows storage.
    )
    complete = json.loads((output / "COMPLETE.json").read_text())
    assert complete["status"] == "COMPLETE_DIAGNOSTIC_ONLY"
    assert not complete["bitwise_historical_parity_claimed"]
    manifest = json.loads((output / "models/E_R1/manifest.json").read_text())
    assert manifest["seeds"] == [42, 2026, 7]
    policies = json.loads((output / "POLICIES.json").read_text())
    assert policies["M0"]["threshold"] > 0
    assert policies["M0"]["comparison"] == ">"
    population = json.loads((output / "POPULATION.json").read_text())["M0"]
    assert population["fit"]["selected"] >= 1000
    assert population["evaluation"]["total"] > population["evaluation"]["selected"]
    assert package.read_bytes() == before
    with pytest.raises(ValueError, match="Output exists"):
        load_script("reproduce_from_raw").validate(
            json.loads(synthetic.read_text()), output
        )


def test_final_package_loads_without_historical_measurements():
    """The actual delivered weights, metadata and reader must load in a fresh process."""
    result = (
        subprocess.run(  # noqa: S603 - fixed repository verifier in a fresh interpreter
            [sys.executable, str(ROOT / "scripts/check_final_model.py")],
            check=True,
            capture_output=True,
            text=True,
            timeout=60,
        )
    )
    check = json.loads(result.stdout)
    assert check["status"] == "PASS"
    assert (
        check["ensemble_sha256"]
        == "10529686eca040eeeca04d5905b85e7d8ba56d80d42c0967ff11dc33e3a67fb1"
    )
    assert check["seeds"] == [7, 42, 2026]
    assert not check["raw_measurements_read"]
