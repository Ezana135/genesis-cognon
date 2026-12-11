"""Executable dependency graph for Cognons."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


CONNECTION_TYPES = {
    "READS",
    "PRODUCES",
    "DEPENDS_ON",
    "COMPOSES_WITH",
    "SHARES_FUNCTION",
}


@dataclass
class Connection:
    source_id: str
    target_id: str
    type: str
    input_binding: str = ""
    output_binding: str = ""
    context: str = ""
    evidence: tuple[str, ...] = ()
    status: str = "established"  # established | candidate

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class CognonGraph:
    def __init__(self) -> None:
        self.cognons: dict[str, Any] = {}
        self.connections: list[Connection] = []
        self.output_index: dict[tuple[str, int], list[str]] = {}
        # (domain_id, output_channel) -> cognon ids

    def clear(self) -> None:
        self.cognons.clear()
        self.connections.clear()
        self.output_index.clear()

    def add_cognon(self, cognon) -> None:
        self.cognons[cognon.id] = cognon
        for ch in cognon.output_bindings:
            key = (cognon.domain_id, int(ch))
            self.output_index.setdefault(key, [])
            if cognon.id not in self.output_index[key]:
                self.output_index[key].append(cognon.id)

    def add_connection(self, conn: Connection) -> None:
        if conn.type not in CONNECTION_TYPES:
            raise ValueError(f"unsupported connection type {conn.type}")
        if self._would_cycle(conn.source_id, conn.target_id):
            raise ValueError(
                f"cycle detected: {conn.source_id} -> {conn.target_id}"
            )
        self.connections.append(conn)

    def _would_cycle(self, source: str, target: str) -> bool:
        """True if adding source->target creates a cycle among DEPENDS_ON/COMPOSES_WITH."""
        adj: dict[str, list[str]] = {}
        for c in self.connections:
            if c.type in ("DEPENDS_ON", "COMPOSES_WITH"):
                adj.setdefault(c.source_id, []).append(c.target_id)
        adj.setdefault(source, []).append(target)

        # DFS from target looking for source
        stack = [target]
        seen = set()
        while stack:
            n = stack.pop()
            if n == source:
                return True
            if n in seen:
                continue
            seen.add(n)
            stack.extend(adj.get(n, []))
        return False

    def cognons_for_output(self, domain_id: str, channel: int) -> list[str]:
        return list(self.output_index.get((domain_id, channel), []))

    def dependencies_of(self, cognon_id: str) -> list[Connection]:
        return [
            c
            for c in self.connections
            if c.target_id == cognon_id and c.type in ("READS", "DEPENDS_ON", "COMPOSES_WITH")
        ]

    def layers(self) -> dict[str, list[str]]:
        """Five logical columns for UI."""
        sensory = [f"x{i}" for i in range(6)] + ["a0", "a1"]
        features = ["1"] + [f"z{i}" for i in range(8)]
        learned = []
        composed = []
        for cid, c in self.cognons.items():
            if c.parent_ids:
                composed.append(cid)
            else:
                learned.append(cid)
        predictions = [f"y{i}" for i in range(6)]
        return {
            "sensory": sensory,
            "features": features,
            "learned": sorted(learned),
            "composed": sorted(composed),
            "predictions": predictions,
        }

    def build_connections_from_cognons(self) -> None:
        """Derive READS/PRODUCES from function AST variables and output bindings."""
        self.connections = [
            c for c in self.connections if c.type not in ("READS", "PRODUCES", "DEPENDS_ON")
        ]
        for cid, cognon in self.cognons.items():
            vars_used = _collect_vars(cognon.function_ast)
            status = "candidate" if cognon.status == "candidate" else "established"
            for v in sorted(vars_used):
                self.connections.append(
                    Connection(
                        source_id=v,
                        target_id=cid,
                        type="READS",
                        input_binding=v,
                        evidence=tuple(cognon.evidence_ids),
                        status=status,
                    )
                )
            for ch in cognon.output_bindings:
                self.connections.append(
                    Connection(
                        source_id=cid,
                        target_id=f"delta{ch}",
                        type="PRODUCES",
                        output_binding=str(ch),
                        evidence=tuple(cognon.evidence_ids),
                        status=status,
                    )
                )
            for pid in cognon.parent_ids:
                self.add_connection(
                    Connection(
                        source_id=pid,
                        target_id=cid,
                        type="COMPOSES_WITH",
                        evidence=tuple(cognon.evidence_ids),
                        status=status,
                    )
                )


def _collect_vars(node: dict) -> set[str]:
    op = node.get("op")
    if op == "VARIABLE":
        return {node["name"]}
    out: set[str] = set()
    for a in node.get("args", []):
        out |= _collect_vars(a)
    return out
