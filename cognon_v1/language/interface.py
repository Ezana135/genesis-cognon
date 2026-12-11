"""Grounded answers from actual learned state."""

from __future__ import annotations

from typing import Any

from .parser import parse_command
from ..core.cognon import ast_to_string


class LanguageInterface:
    def __init__(self, runtime) -> None:
        self.runtime = runtime

    def handle(self, line: str) -> str:
        parsed = parse_command(line)
        if parsed.get("status") == "empty":
            return ""
        if parsed.get("status") == "unrecognized":
            return "Unrecognized command. Supported: observe, name, predict, describe, solve, why, unknown."

        cmd = parsed["cmd"]
        if cmd == "name":
            rid = parsed["representation_id"]
            name = parsed["name"]
            if rid not in self.runtime.graph.cognons:
                return f"No representation {rid} exists to name."
            self.runtime.store.set_symbol(name, rid, "founder statement")
            return f'Symbol "{name}" now refers to {rid}.'

        if cmd == "describe":
            rid = parsed["representation_id"]
            c = self.runtime.graph.cognons.get(rid)
            if not c:
                return f"Unknown representation {rid}."
            return (
                f"Cognon {c.id}\n"
                f"Candidate function: {ast_to_string(c.function_ast)}\n"
                f"Output bindings: {list(c.output_bindings)}\n"
                f"Hypothesis family: degree-{c.model_degree} {c.field}\n"
                f"Status: {c.status}\n"
                f"Evidence: {list(c.evidence_ids)[:12]}"
            )

        if cmd == "predict":
            domain = parsed["domain"]
            inputs = parsed["inputs"]
            # Expect [state_bits..., action_bits...] or two groups
            if inputs and isinstance(inputs[0], list):
                state, action = inputs[0], inputs[1]
            else:
                # flat 8 bits: 6 state + 2 action
                flat = inputs
                state, action = flat[:6], flat[6:8]
            pred = self.runtime.predict_readonly(domain, state, action)
            if pred.get("status") == "entailed_within_model":
                bits = "".join(str(b) for b in pred["predicted_after"])
                return f"The predicted output is {bits}."
            return "The available observations do not determine this result."

        if cmd == "unknown":
            domain = parsed["domain"]
            fam = self.runtime.kernel.family_report(domain)
            return f"Domain {domain} family state: {fam}"

        if cmd == "why":
            pid = parsed["prediction_id"]
            # Look through last report
            pred = self.runtime.last_report.get("prediction") or {}
            if pred.get("id") == pid or pid == "last":
                evid = pred.get("evidence") or []
                return (
                    f"This prediction follows from observations {evid} "
                    f"under the selected model (status={pred.get('status')})."
                )
            return f"No stored prediction {pid}."

        if cmd == "observe":
            return "Use the application Submit observation control for structured observe events."

        if cmd == "solve":
            return (
                "Solve is available via the numerical inverse API on acquired affine Cognons; "
                f"received: {parsed['equation_system']}"
            )

        return "Unsupported."
