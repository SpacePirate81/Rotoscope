"""The same SAM pass with score_reader not imported."""

from __future__ import annotations

from clip_run import run
from errors import die

if __name__ == "__main__":
    try:
        run(False)
    except SystemExit:
        raise
    except Exception as exc:
        die("The twin run failed.", exc)
