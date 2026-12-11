"""Reproducible source-frozen program reuse comparison; no autonomous workflow.

Run explicitly: PYTHONPATH=experiments python -m cognon_v1.evaluation.program_reuse
This is an exploratory mechanism check on three declared numeric cases. It is
not a broad-intelligence benchmark, an independent cohort, or a parity claim.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
import copy
import hashlib
import json
import time
from typing import Callable

from cognon_v1.core.mind import Mind
from cognon_v1.core.typesystem import Unknown
from cognon_v1.core.expr_search import numeric


@dataclass(frozen=True)
class Case:
    name: str
    source: Callable
    target: Callable


CASES = (
    Case("shifted_square", lambda x: x*x, lambda x: (x+1)**2),
    Case("shifted_cube", lambda x: x**3, lambda x: (x+1)**3),
    Case("scaled_reciprocal", lambda x: Fraction(1,x+2), lambda x: Fraction(3,x+2)),
)
PROTOCOL = {
    "id": "numeric_program_reuse_v1",
    "cohort": "exploratory_development",
    "source_train_inputs": [0,1,2,3,4],
    "target_train_inputs": [0,1,2,3,4],
    "target_holdout_inputs": [7,11,19],
    "source_candidate_budget": 5000,
    "target_candidate_budgets": [128,512,1200,5000],
    "seconds_per_search": 2.0,
    "max_depth": 5,
    "closed_form_solver": False,
    "conditions": {
        "experienced": "Prior source program available as an executable search operator",
        "fresh": "Same engine without prior acquired programs",
        "operators_disabled": "Same prior programs/evidence; operators disabled only for new search",
        "memory": "Exact target-training-input lookup, no synthesis",
    },
    "scope": "three hand-designed rational/arithmetic composition cases",
    "statistical_generalization_claim": False,
    "general_intelligence_established": False,
}


def engine_digest():
    package = Path(__file__).resolve().parents[1]
    digest = hashlib.sha256()
    for path in sorted(package.rglob("*.py")):
        digest.update(str(path.relative_to(package)).encode())
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _pairs(fn, xs): return [({"x":x},fn(x)) for x in xs]


def _score(mind, cid, fn, inputs):
    rows = []
    for x in inputs:
        value = mind.predict_value(cid,{"x":x}) if cid else None
        correct = False
        if value is not None and not isinstance(value,Unknown):
            try: correct = numeric(value)==numeric(fn(x))
            except (TypeError,ValueError,OverflowError): pass
        rows.append({"x":x,"prediction":str(value),"expected":str(fn(x)),"correct":correct})
    return {"holdout":rows,"correct":sum(r["correct"] for r in rows),"total":len(rows)}


def run_program_reuse_evaluation() -> dict:
    engine_before = engine_digest()
    started = time.perf_counter()
    rows = []
    for case in CASES:
        experienced = Mind()
        source_started = time.perf_counter()
        prior = experienced.learn_from_pairs(_pairs(case.source,PROTOCOL["source_train_inputs"]),["x"],
            allow_closed_form=False,max_seconds=PROTOCOL["seconds_per_search"],
            max_candidates=PROTOCOL["source_candidate_budget"],max_depth=PROTOCOL["max_depth"])
        source_cost = {"seconds":time.perf_counter()-source_started,
                       "candidates":prior.get("candidates_evaluated",0),
                       "observations":len(PROTOCOL["source_train_inputs"]),
                       "success":bool(prior.get("cognon_id"))}
        # A and C receive the exact same checkpoint, not sequentially learned targets.
        for budget in PROTOCOL["target_candidate_budgets"]:
            for name in ("experienced","fresh","operators_disabled","memory"):
                learner = Mind() if name in {"fresh","memory"} else copy.deepcopy(experienced)
                before = learner.state_digest()
                search_started = time.perf_counter()
                if name == "memory":
                    memory = dict(zip(PROTOCOL["target_train_inputs"],
                                      [case.target(x) for x in PROTOCOL["target_train_inputs"]]))
                    holdout = [{"x":x,"prediction":str(memory.get(x)),"expected":str(case.target(x)),
                                "correct":memory.get(x)==case.target(x)}
                               for x in PROTOCOL["target_holdout_inputs"]]
                    score = {"holdout":holdout,"correct":sum(r["correct"] for r in holdout),"total":len(holdout)}
                    learned = {"candidates_evaluated":0,"meta":{},"best":None}
                else:
                    learned = learner.learn_from_pairs(_pairs(case.target,PROTOCOL["target_train_inputs"]),["x"],
                        allow_library=name!="operators_disabled",allow_closed_form=False,
                        max_seconds=PROTOCOL["seconds_per_search"],max_candidates=budget,max_depth=PROTOCOL["max_depth"])
                    score = _score(learner,learned.get("cognon_id"),case.target,PROTOCOL["target_holdout_inputs"])
                target_seconds = time.perf_counter()-search_started
                retained = None
                if prior.get("cognon_id") and name in {"experienced","operators_disabled"}:
                    retained = _score(learner,prior["cognon_id"],case.source,PROTOCOL["target_holdout_inputs"])
                rows.append({"case":case.name,"condition":name,"candidate_budget":budget,
                    "target_observations":len(PROTOCOL["target_train_inputs"]),
                    "source_training_cost":source_cost if name in {"experienced","operators_disabled"} else None,
                    "candidates_evaluated":learned.get("candidates_evaluated",0),
                    "first_exact_at":learned.get("meta",{}).get("first_exact_at"),
                    "seconds":target_seconds,"learned_expression":(learned.get("best") or {}).get("expression"),
                    "used_acquired_operators":(learned.get("best") or {}).get("uses_library",[]),
                    "state_changed":before!=learner.state_digest(),"source_retention":retained,**score})
    summaries = []
    for budget in PROTOCOL["target_candidate_budgets"]:
        summary = {"candidate_budget":budget}
        for name in PROTOCOL["conditions"]:
            part = [r for r in rows if r["candidate_budget"]==budget and r["condition"]==name]
            summary[name] = {"correct":sum(r["correct"] for r in part),"total":sum(r["total"] for r in part),
                             "unsolved_cases":sum(r["correct"]<r["total"] for r in part)}
        summaries.append(summary)
    engine_after = engine_digest()
    return {"protocol":PROTOCOL,"engine_before":engine_before,"engine_after":engine_after,
        "engine_fixed":engine_before==engine_after,"elapsed_seconds":time.perf_counter()-started,
        "rows":rows,"summary":summaries,
        "limitations":["Finite supplied arithmetic grammar; three hand-designed cases, not general cognition.",
            "Prior training cost is recorded separately; experienced learners have additional prior evidence.",
            "Failures remain in denominators. Candidate limits are compared across a declared curve.",
            "This development cohort has no significance or frontier-model parity claim."]}


if __name__ == "__main__":
    print(json.dumps(run_program_reuse_evaluation(),indent=2))
