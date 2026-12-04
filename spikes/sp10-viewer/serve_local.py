#!/usr/bin/env python3
"""Serve spikes/sp10-viewer/site with Cache-Control: no-cache.

This is the local stand-in for the Cloudflare Pages _headers file.
It does not deploy anything.
"""

from __future__ import annotations

import argparse
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parent
SITE = ROOT / "site"


class NoCacheHandler(SimpleHTTPRequestHandler):
    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


def main() -> None:
    parser = argparse.ArgumentParser(description="Serve the SP10 site locally.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if not SITE.is_dir():
        print(f"The site folder is missing: {SITE}")
        raise SystemExit(1)
    handler = partial(NoCacheHandler, directory=str(SITE))
    server = ThreadingHTTPServer((args.host, args.port), handler)
    print(f"Serving {SITE} at http://{args.host}:{args.port}/ with Cache-Control: no-cache")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
