#!/usr/bin/env python3
"""Compatibility launcher. Prefer: python -m llm_boost voice AUDIO"""

from __future__ import annotations

import sys

from llm_boost.cli import main

if __name__ == "__main__":
    raise SystemExit(main(["voice", *sys.argv[1:]]))
