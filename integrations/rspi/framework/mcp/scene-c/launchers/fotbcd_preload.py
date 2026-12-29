"""Preload native FOTBCD dependencies before opening MCP stdio."""
from contextlib import redirect_stdout
from hashlib import sha256
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
ENTRY = ROOT / "payload/week4/local-verification/paired/layout/mcp-guide/mcp_services/fotbcd/server.py"
ENTRY_SHA256 = "85ef040c4aa26d3dc00a2f867ac637dc13e018a0ae5d56f0ca54755e00dea144"

source = ENTRY.read_bytes()
if sha256(source).hexdigest() != ENTRY_SHA256:
    raise ValueError("Pinned FOTBCD service source changed")

with redirect_stdout(sys.stderr):
    import numpy
    import torch
    import timm

    print(f"FOTBCD dependency preload ready: numpy {numpy.__version__}, torch {torch.__version__}, timm {timm.__version__}", file=sys.stderr)

__file__ = str(ENTRY)
exec(compile(source, __file__, "exec"), globals())
