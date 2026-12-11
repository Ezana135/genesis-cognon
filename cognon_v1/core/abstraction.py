"""Create / merge / split / prune Cognons and maintain a function library."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .cognon import Cognon, canonicalize_ast, function_hash, ast_to_string
from .graph import CognonGraph, Connection


@dataclass
class FunctionDef:
    id: str
    field: str
    arity: int
    canonical_ast: dict
    output_semantics: str
    hash: str
    evidence_ids: tuple[str, ...] = ()


@dataclass
class FunctionBinding:
    function_id: str
    domain_id: str
    input_map: dict[str, str]
    output_bindings: tuple
    cognon_id: str


@dataclass
class FunctionLibrary:
    functions: dict[str, FunctionDef] = field(default_factory=dict)
    bindings: list[FunctionBinding] = field(default_factory=list)
    _next: int = 1

    def register(self, cognon: Cognon) -> str:
        h = function_hash(
            cognon.field,
            len(cognon.input_schema),
            cognon.function_ast,
            output_semantics="delta",
        )
        for fid, fdef in self.functions.items():
            if fdef.hash == h:
                self.bindings.append(
                    FunctionBinding(
                        function_id=fid,
                        domain_id=cognon.domain_id,
                        input_map={v: v for v in cognon.input_schema},
                        output_bindings=cognon.output_bindings,
                        cognon_id=cognon.id,
                    )
                )
                return fid
        fid = f"F{self._next:03d}"
        self._next += 1
        self.functions[fid] = FunctionDef(
            id=fid,
            field=cognon.field,
            arity=len(cognon.input_schema),
            canonical_ast=canonicalize_ast(cognon.function_ast),
            output_semantics="delta",
            hash=h,
            evidence_ids=cognon.evidence_ids,
        )
        self.bindings.append(
            FunctionBinding(
                function_id=fid,
                domain_id=cognon.domain_id,
                input_map={v: v for v in cognon.input_schema},
                output_bindings=cognon.output_bindings,
                cognon_id=cognon.id,
            )
        )
        return fid

    def candidates_for_arity(self, field: str, arity: int) -> list[FunctionDef]:
        return [f for f in self.functions.values() if f.field == field and f.arity == arity]


class StructureManager:
    def __init__(self, graph: CognonGraph, library: FunctionLibrary | None = None) -> None:
        self.graph = graph
        self.library = library or FunctionLibrary()
        self.archive: list[Cognon] = []
        self.events: list[dict[str, Any]] = []
        self._next_cognon = 1

    def next_cognon_id(self) -> str:
        cid = f"C{self._next_cognon:03d}"
        self._next_cognon += 1
        return cid

    def reconcile(self, proposed: list[Cognon]) -> list[dict[str, Any]]:
        """Merge / split / create relative to current graph units for the same domain."""
        events: list[dict[str, Any]] = []
        if not proposed:
            return events
        domain = proposed[0].domain_id
        existing = [c for c in self.graph.cognons.values() if c.domain_id == domain and not c.parent_ids]

        # Index existing by sorted output bindings
        by_outputs = {tuple(sorted(c.output_bindings)): c for c in existing}
        by_ast = {ast_to_string(canonicalize_ast(c.function_ast)): c for c in existing}

        new_by_outputs = {tuple(sorted(c.output_bindings)): c for c in proposed}

        # Splits: existing group broken
        for outs, old in list(by_outputs.items()):
            survivors = [p for p in proposed if set(p.output_bindings) & set(outs)]
            if not survivors:
                continue
            if len(survivors) == 1 and tuple(sorted(survivors[0].output_bindings)) == outs:
                # update in place
                updated = survivors[0]
                updated.id = old.id
                updated.version = old.version + (0 if updated.function_ast == old.function_ast else 1)
                self.graph.cognons[old.id] = updated
                events.append({"type": "update", "cognon_id": old.id, "version": updated.version})
            elif set(outs) != set().union(*(set(s.output_bindings) for s in survivors)) or len(survivors) > 1:
                # split
                self.archive.append(old)
                del self.graph.cognons[old.id]
                events.append(
                    {
                        "type": "split",
                        "parent_id": old.id,
                        "reason": "signature divergence",
                    }
                )
                for s in survivors:
                    if s.id in [c.id for c in self.graph.cognons.values()]:
                        continue
                    # ensure unique ids
                    if not s.id or s.id == old.id:
                        s.id = self.next_cognon_id()
                    s.parent_ids = (old.id,)
                    self.graph.add_cognon(s)
                    self.library.register(s)
                    events.append({"type": "create", "cognon_id": s.id, "from_split": old.id})

        # Creates / merges for proposed not handled
        for p in proposed:
            outs = tuple(sorted(p.output_bindings))
            # already in graph?
            if any(
                tuple(sorted(c.output_bindings)) == outs and c.domain_id == domain
                for c in self.graph.cognons.values()
            ):
                # merge into shared function if AST matches another
                key = ast_to_string(canonicalize_ast(p.function_ast))
                match = by_ast.get(key)
                if match and match.id in self.graph.cognons and match.id != p.id:
                    # share computation: keep match, extend bindings if needed
                    existing_c = self.graph.cognons[match.id]
                    merged_outs = tuple(sorted(set(existing_c.output_bindings) | set(p.output_bindings)))
                    if merged_outs != existing_c.output_bindings:
                        existing_c.output_bindings = merged_outs
                        self.graph.output_index.clear()
                        for c in self.graph.cognons.values():
                            for ch in c.output_bindings:
                                self.graph.output_index.setdefault((c.domain_id, int(ch)), []).append(c.id)
                        events.append({"type": "merge", "cognon_id": existing_c.id, "outputs": merged_outs})
                        self.graph.add_connection(
                            Connection(
                                source_id=existing_c.id,
                                target_id=existing_c.id,
                                type="SHARES_FUNCTION",
                                status="established",
                            )
                        )
                continue

            if not p.id or p.id.startswith("tmp"):
                p.id = self.next_cognon_id()
            # avoid duplicate ids from extract
            if p.id in self.graph.cognons:
                p.id = self.next_cognon_id()
            self.graph.add_cognon(p)
            self.library.register(p)
            events.append({"type": "create", "cognon_id": p.id, "function": ast_to_string(p.function_ast)})

        self.graph.build_connections_from_cognons()
        self.events.extend(events)
        return events

    def prune_retired(self) -> list[str]:
        retired = []
        for cid, c in list(self.graph.cognons.items()):
            if c.status == "retired":
                self.archive.append(c)
                del self.graph.cognons[cid]
                retired.append(cid)
                self.events.append({"type": "prune", "cognon_id": cid})
        if retired:
            self.graph.output_index.clear()
            for c in self.graph.cognons.values():
                for ch in c.output_bindings:
                    self.graph.output_index.setdefault((c.domain_id, int(ch)), []).append(c.id)
            self.graph.build_connections_from_cognons()
        return retired
