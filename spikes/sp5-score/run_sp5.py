"""S5-SYN only. No T3, no network, no GPU."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

from errors import die

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "out" / "S5-SYN"
RESULTS = ROOT / "results"
ARTIFACTS = Path("/opt/cursor/artifacts/sp5")
PROOF = [
    "summary.json",
    "reader_changes_nothing.json",
    "scores.csv",
    "metrics.json",
    "run_log.json",
    "truth_S5-SYN.json",
    "points_S5-SYN.json",
    "plot_S5-SYN.png",
    "contact_S5-SYN.png",
    "control_flags_S5-SYN.png",
]


def _step(argv: list[str], sentence: str) -> None:
    print(" ".join(argv), flush=True)
    completed = subprocess.run(argv, cwd=ROOT)
    if completed.returncode != 0:
        die(sentence, f"exit code {completed.returncode}")


def _copy_proofs() -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    for name in PROOF:
        source = OUT / name
        if not source.is_file():
            if name.startswith("control_flags"):
                continue
            die("A proof file is missing after the run.", name)
        shutil.copy2(source, RESULTS / name)
        shutil.copy2(source, ARTIFACTS / name)
    unit = RESULTS / "unit_tests.txt"
    if unit.is_file():
        shutil.copy2(unit, ARTIFACTS / "unit_tests.txt")


def main() -> None:
    python = sys.executable
    RESULTS.mkdir(parents=True, exist_ok=True)
    unit_log = RESULTS / "unit_tests.txt"
    with unit_log.open("w") as handle:
        completed = subprocess.run(
            [python, "-m", "unittest", "test_score_reader.py", "test_frame_metrics.py", "test_synthetic.py", "-v"],
            cwd=ROOT,
            stdout=handle,
            stderr=subprocess.STDOUT,
        )
    print(unit_log.read_text(), flush=True)
    if completed.returncode != 0:
        die("The SP5 unit tests failed.", f"exit code {completed.returncode}")
    _step([python, "make_s5_syn.py"], "S5-SYN could not be written.")
    _step([python, "run_with_reader.py"], "The reader run exited non-zero.")
    _step([python, "run_twin.py"], "The twin run exited non-zero.")
    _step([python, "analyze_sp5.py"], "S5-SYN analysis failed.")
    _copy_proofs()
    print("S5-SYN proof files are in results/ and the artifact folder.", flush=True)


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as exc:
        die("The S5-SYN run failed.", exc)
