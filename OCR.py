#!/usr/bin/env python3
"""Compatibility launcher. Prefer: python -m llm_boost demo"""

from __future__ import annotations

import sys

from llm_boost.cli import main

if __name__ == "__main__":
    arguments = sys.argv[1:]
    if not arguments:
        arguments = ["demo"]
    elif arguments[0] not in {"demo", "ocr", "voice"} and not arguments[0].startswith(
        "-"
    ):
        arguments = ["ocr", *arguments]
    raise SystemExit(main(arguments))
