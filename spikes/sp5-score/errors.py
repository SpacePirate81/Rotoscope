"""Failures print a plain sentence and the raw error, then exit non-zero."""

from __future__ import annotations

import sys


def die(sentence: str, err: object) -> None:
    raw = str(err)
    text = sentence if raw == sentence else f"{sentence}\n{raw}"
    print(text, flush=True)
    sys.stderr.write(text + "\n")
    raise SystemExit(1)
