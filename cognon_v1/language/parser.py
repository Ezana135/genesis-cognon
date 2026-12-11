"""Deterministic controlled command grammar — no LLM."""

from __future__ import annotations

import re
from typing import Any


def parse_command(line: str) -> dict[str, Any]:
    text = line.strip()
    if not text:
        return {"status": "empty"}

    m = re.match(r'^observe\s+(\S+)\s+(.+)$', text)
    if m:
        domain, rest = m.group(1), m.group(2).strip()
        values = _parse_values(rest)
        return {"cmd": "observe", "domain": domain, "values": values}

    m = re.match(r'^name\s+(\S+)\s+"([^"]+)"\s*$', text)
    if m:
        return {"cmd": "name", "representation_id": m.group(1), "name": m.group(2)}

    m = re.match(r'^predict\s+(\S+)\s+(.+)$', text)
    if m:
        return {"cmd": "predict", "domain": m.group(1), "inputs": _parse_values(m.group(2).strip())}

    m = re.match(r'^describe\s+(\S+)\s*$', text)
    if m:
        return {"cmd": "describe", "representation_id": m.group(1)}

    m = re.match(r'^solve\s+(.+)$', text)
    if m:
        return {"cmd": "solve", "equation_system": m.group(1).strip()}

    m = re.match(r'^why\s+(\S+)\s*$', text)
    if m:
        return {"cmd": "why", "prediction_id": m.group(1)}

    m = re.match(r'^unknown\s+(\S+)\s*$', text)
    if m:
        return {"cmd": "unknown", "domain": m.group(1)}

    return {"status": "unrecognized", "text": text}


def _parse_values(s: str) -> list:
    # Accept: binary strings, lists like [0,1,0], or key=value pairs
    s = s.strip()
    if s.startswith("[") and s.endswith("]"):
        inner = s[1:-1].strip()
        if not inner:
            return []
        parts = [p.strip() for p in inner.split(",")]
        out = []
        for p in parts:
            if re.fullmatch(r"-?\d+/\d+", p):
                out.append(p)
            elif re.fullmatch(r"-?\d+", p):
                out.append(int(p))
            else:
                out.append(p)
        return out
    if re.fullmatch(r"[01]+", s):
        return [int(c) for c in s]
    # space-separated
    parts = s.split()
    if all(re.fullmatch(r"[01]+", p) for p in parts):
        # multiple binary groups
        return [ [int(c) for c in p] for p in parts ]
    return parts
