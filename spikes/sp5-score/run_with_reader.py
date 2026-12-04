"""SAM pass that reads object_score_logits. This process imports score_reader."""

from __future__ import annotations

from clip_run import run
from errors import die

if __name__ == "__main__":
    try:
        run(True)
    except SystemExit:
        raise
    except Exception as exc:
        die("The reader run failed.", exc)
