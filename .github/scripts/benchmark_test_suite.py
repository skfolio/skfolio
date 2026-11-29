"""Compare pytest execution settings with an unchanged suite and environment."""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import platform
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from pathlib import Path


def test_outcomes(path: Path) -> list[tuple[str, str, str]]:
    """Return every reported test and outcome, preserving duplicate entries."""
    root = ET.parse(path).getroot()
    outcomes = []
    for case in root.iter("testcase"):
        status = "passed"
        for outcome in ("error", "failure", "skipped"):
            if case.find(outcome) is not None:
                status = outcome
                break
        outcomes.append((case.get("classname", ""), case.get("name", ""), status))
    return sorted(outcomes)


def main() -> int:
    """Run a balanced baseline/candidate comparison and save its evidence."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--coverage", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)

    # We populate the shared dataset cache before timing either configuration so
    # a first download cannot make the baseline appear slower than the candidate.
    from skfolio.datasets import (
        load_ftse100_dataset,
        load_nasdaq_dataset,
        load_sp500_implied_vol_dataset,
    )

    for loader in (
        load_ftse100_dataset,
        load_nasdaq_dataset,
        load_sp500_implied_vol_dataset,
    ):
        loader()

    variables = {
        "OPENBLAS_NUM_THREADS": "1",
        "OMP_NUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "BLIS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "LOKY_MAX_CPU_COUNT": "2",
    }
    summary = {
        "revision": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "python": sys.version,
        "platform": platform.platform(),
        "cpu_count": os.cpu_count(),
        "baseline_environment": {key: os.environ.get(key) for key in variables},
        "candidate_environment": variables,
        "versions": {
            name: importlib.metadata.version(name)
            for name in (
                "numpy",
                "scipy",
                "pandas",
                "cvxpy-base",
                "clarabel",
                "scikit-learn",
                "joblib",
                "pytest",
                "pytest-xdist",
                "pytest-cov",
            )
        },
        "runs": [],
    }
    reference = None
    successful = True
    # Reversing the second pair balances the order and exposes warm-cache effects.
    for index, variant in enumerate(
        ("baseline", "candidate", "candidate", "baseline"), 1
    ):
        label = f"{index}-{variant}"
        report = output / f"{label}.xml"
        environment = os.environ.copy()
        if variant == "candidate":
            environment.update(variables)
        command = [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "--durations=50",
            f"--junitxml={report}",
        ]
        if args.coverage:
            command.extend(("--cov=skfolio", "--cov-report=xml"))
        else:
            command.append("tests")
        print(f"::group::{label}", flush=True)
        started = time.perf_counter()
        with (output / f"{label}.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen(
                command,
                env=environment,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            assert process.stdout is not None
            for line in process.stdout:
                log.write(line)
                print(line, end="", flush=True)
            returncode = process.wait()
        elapsed = time.perf_counter() - started
        print("::endgroup::", flush=True)
        outcomes = test_outcomes(report) if report.exists() else []
        if reference is None:
            reference = outcomes
        matches = outcomes == reference
        successful &= returncode == 0 and matches and bool(outcomes)
        row = {
            "label": label,
            "seconds": elapsed,
            "returncode": returncode,
            "tests": len(outcomes),
            "matches_baseline_outcomes": matches,
            "outcome_fingerprint": hashlib.sha256(
                json.dumps(outcomes).encode()
            ).hexdigest(),
        }
        summary["runs"].append(row)
        (output / "summary.json").write_text(json.dumps(summary, indent=2))
        print(json.dumps(row), flush=True)
    return 0 if successful else 1


if __name__ == "__main__":
    raise SystemExit(main())
