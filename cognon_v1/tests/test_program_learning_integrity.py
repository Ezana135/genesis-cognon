"""Meaningful regressions for acquired programs, persistence and intact controls."""
from __future__ import annotations

from fractions import Fraction
import copy
import json
import sqlite3
import time

import pytest

from cognon_v1.core.abstract_lib import (
    anti_unify, expand_library_calls, extract_abstractions, rewrite_with_abstraction,
)
from cognon_v1.core.cognon import eval_ast
from cognon_v1.core.discovery import Candidate as OldCandidate, fit_candidates
from cognon_v1.core.expr_search import Candidate, LibraryEntry, discover, fit_observations, numeric
from cognon_v1.core.experience import PredictionRecord
from cognon_v1.core.mind import Mind
from cognon_v1.core.typesystem import UNKNOWN, TypedValue
from cognon_v1.core.unit import make_cognon


def var(name="x"): return {"op":"VARIABLE","name":name}
def const(n): return {"op":"CONSTANT","value":n}
def op(name,*args): return {"op":name,"args":list(args)}
def pairs(fn, xs=range(5)): return [({"x":x},fn(x)) for x in xs]


def test_exact_fit_rejects_cheap_wrong_and_missing_variable():
    observations = [({"x":0},0),({"x":1},2)]
    wrong = Candidate(var(),0,1)
    missing = Candidate(var("absent"),0,0)
    correct = Candidate(op("MULTIPLY",const(2),var()),1,4)
    fits = fit_observations([wrong,missing,correct], observations)
    assert fits == [correct]
    assert fit_candidates([OldCandidate(var("missing"),0,1)],observations) == []


def test_empty_and_conflicting_data_never_become_supported_rule():
    assert discover([], ["x"])["best"] is None
    result = discover([({"x":1},2),({"x":1},3)], ["x"])
    assert result["best"] is None
    assert result["meta"]["reason"] == "contradictory_observations"


def test_affine_fit_retains_exact_rationals():
    mind = Mind()
    f = lambda x: Fraction(x,3)+Fraction(2,7)
    learned = mind.learn_from_pairs(pairs(f),["x"])
    assert mind.predict_value(learned["cognon_id"],{"x":17}) == f(17)
    assert learned["best"]["origin"] == "supplied_affine_solver"
    assert learned["meta"]["scope"] == "affine_family_only"


@pytest.mark.parametrize("value", ["1e100000000", "1e-100000000", "1e1_000_000", "1/0", "9"*4097])
def test_numeric_representation_rejects_expansion_before_allocation(value):
    started = time.perf_counter()
    with pytest.raises(ValueError):
        numeric(value)
    assert time.perf_counter()-started < .1
    assert discover([({"x":0},value),({"x":1},value)],["x"])["best"] is None


def test_archived_program_versions_preserve_old_prediction(tmp_path):
    conn = sqlite3.connect(tmp_path/"versions.sqlite",isolation_level=None)
    mind = Mind(conn)
    learned = mind.learn_from_pairs(pairs(lambda x:3*x+1),["x"],evidence_tag="old")
    cid = learned["cognon_id"]
    old = mind.cognons[cid].to_dict()
    mind.learn_from_pairs(pairs(lambda x:3*x+1,range(5,8)),["x"],evidence_tag="new")
    versions = {version:json.loads(payload) for version,payload in conn.execute(
        "SELECT version,payload FROM mind_cognon_versions WHERE id=?",(cid,))}
    assert versions[old["version"]]["supporting_evidence"] == ["old"]
    assert mind.cognons[cid].version > old["version"]
    assert versions[mind.cognons[cid].version]["supporting_evidence"] == ["old","new"]
    conn.close()


def test_tiny_exact_contradiction_cannot_underflow_to_success():
    mind = Mind()
    learned = mind.learn_from_pairs(pairs(lambda x:0),["x"])
    cid = learned["cognon_id"]
    record = mind.commit_prediction(cid,{"x":7})
    record.predicted = 999  # returned data cannot rewrite the saved prediction
    assert mind.predictions[record.prediction_id].predicted == 0
    result = mind.observe_outcome(record.prediction_id,Fraction(1,10**400))
    assert result["residual"] > 0
    assert mind.cognons[cid].status == "hypothesis"


def test_search_candidate_and_wall_time_budget_cover_scoring():
    data = pairs(lambda x:x**7+2*x,range(10))
    result = discover(data,["x"],allow_closed_form=False,max_candidates=53,max_seconds=1)
    assert result["candidates_evaluated"] <= 53
    assert result["meta"]["count"] <= 53
    assert result["meta"]["limit_reason"] == "candidate_budget"
    started = time.perf_counter()
    result = discover(data,["x"],allow_closed_form=False,max_candidates=100_000,max_seconds=.01)
    assert time.perf_counter()-started < .3
    assert result["meta"]["limit_reason"] == "time_budget"


def test_repeated_evidence_does_not_inflate_units_or_abstractions():
    mind = Mind()
    first = mind.learn_from_pairs(pairs(lambda x:3*x+1),["x"],evidence_tag="lesson1")
    for i in range(12):
        result = mind.learn_from_pairs(pairs(lambda x:3*x+1,range(5,10)),["x"],evidence_tag=f"later{i}")
        assert result["cognon_id"] == first["cognon_id"]
        assert result["created_new_unit"] is False
    assert len(mind.cognons) == 1
    assert len(mind.library) == 0
    assert len(mind.cognons[first["cognon_id"]].supporting_evidence) == 13


def test_distinct_semantic_domains_do_not_collapse():
    mind = Mind()
    a = mind.learn_from_pairs(pairs(lambda x:2*x),["x"],domain_id="price_usd")
    b = mind.learn_from_pairs(pairs(lambda x:2*x),["x"],domain_id="displacement_m")
    assert a["cognon_id"] != b["cognon_id"]
    assert len(mind.cognons) == 2


def test_generic_abstractions_are_stable_and_reconstruct_non_affine_programs():
    square = op("MULTIPLY",var(),var())
    fragment = op("ADD",square,op("MULTIPLY",const(7),var()))
    programs = [op("ADD",fragment,const(k)) for k in range(1,5)]
    one = extract_abstractions(programs,max_seconds=1)
    two = extract_abstractions(programs,max_seconds=1)
    assert one
    assert {p.entry.id for p in one} == {p.entry.id for p in two}
    assert extract_abstractions([programs[0]]*20,max_seconds=1) == []
    for proposal in one:
        assert proposal.benefit > 0
        assert len(proposal.supporting_asts) >= 2
        for ast in proposal.supporting_asts:
            rewritten = rewrite_with_abstraction(ast,proposal.entry)
            expanded = expand_library_calls(rewritten,{proposal.entry.id:proposal.entry})
            for x in [-3,0,8]:
                assert eval_ast(expanded,{"x":x}) == eval_ast(ast,{"x":x})


def test_repeated_parameter_constraints_are_preserved():
    template,params = anti_unify(op("MULTIPLY",var("x"),var("x")),op("MULTIPLY",var("y"),var("y")))
    assert len(params) == 1
    entry = LibraryEntry("square",params,template,1,3)
    assert rewrite_with_abstraction(op("MULTIPLY",var("a"),var("b")),entry) is None
    rewritten = rewrite_with_abstraction(op("MULTIPLY",var("a"),var("a")),entry)
    assert rewritten is not None
    assert eval_ast(expand_library_calls(rewritten,{"square":entry}),{"a":4}) == 16


@pytest.mark.parametrize("fn,target",[
    (lambda x:x*x,lambda x:(x+1)**2),
    (lambda x:x**3,lambda x:(x+1)**3),
    (lambda x:Fraction(1,x+2),lambda x:Fraction(3,x+2)),
])
def test_acquired_program_composes_on_unseen_task_with_intact_primitive_control(fn,target):
    prior = Mind()
    learned = prior.learn_from_pairs(pairs(fn),["x"],allow_closed_form=False,max_candidates=5000,max_seconds=2)
    assert learned.get("cognon_id")
    disabled = Mind()
    disabled.cognons = copy.deepcopy(prior.cognons)
    disabled.library = copy.deepcopy(prior.library)
    before = prior.state_digest()
    reused = prior.learn_from_pairs(pairs(target),["x"],allow_closed_form=False,max_candidates=1200,max_seconds=2)
    primitive = disabled.learn_from_pairs(pairs(target),["x"],allow_closed_form=False,
        allow_library=False,max_candidates=1200,max_seconds=2)
    assert reused.get("cognon_id")
    assert learned["cognon_id"] in reused["best"]["uses_library"]
    assert prior.state_digest() != before
    for x in [7,11,19]:
        assert prior.predict_value(reused["cognon_id"],{"x":x}) == target(x)
        # The ablation does not erase prior knowledge or break existing programs.
        assert disabled.predict_value(learned["cognon_id"],{"x":x}) == fn(x)
    assert primitive["candidates_evaluated"] > 0
    assert primitive["meta"]["allow_library"] is False
    # Validate the primitive solver remains capable; the test does not force UNKNOWN.
    basic = disabled.learn_from_pairs(pairs(lambda x:x*x),["x"],allow_closed_form=False,
        allow_library=False,max_candidates=1200,max_seconds=2)
    assert disabled.predict_value(basic["cognon_id"],{"x":9}) == 81


def test_saved_abstraction_can_be_inlined_without_changing_predictions():
    mind = Mind()
    a = mind.learn_from_pairs(pairs(lambda x:x*x),["x"],allow_closed_form=False,max_candidates=1200,max_seconds=1)
    b = mind.learn_from_pairs(pairs(lambda x:(x+1)**2),["x"],allow_closed_form=False,max_candidates=1200,max_seconds=1)
    original = mind.cognons[b["cognon_id"]]
    expanded = expand_library_calls(original.expression,mind.library_environment())
    for x in [-4,0,17]:
        assert eval_ast(expanded,{"x":x}) == mind.predict_value(original.id,{"x":x})


def test_ambiguous_hypotheses_remain_unknown_on_discriminating_input():
    mind = Mind()
    result = mind.learn_from_pairs([({"x":0},0),({"x":1},1)],["x"],
        allow_closed_form=False,max_candidates=1000,max_seconds=1)
    info = mind.prediction_details(result["cognon_id"],{"x":2})
    assert info["status"] == "ambiguous"
    assert info["value"] == UNKNOWN
    assert len(info["alternatives"]) > 1
    # A new observation can eliminate alternatives without duplicating the body.
    fixed = mind.learn_from_pairs([({"x":0},0),({"x":1},1),({"x":2},2)],["x"],max_seconds=1)
    assert fixed["cognon_id"] == result["cognon_id"]
    assert mind.predict_value(fixed["cognon_id"],{"x":7}) == 7


def test_predictions_survive_restart_and_reveal_is_atomic_once(tmp_path):
    path = tmp_path/"mind.sqlite"
    conn = sqlite3.connect(path,isolation_level=None)
    mind = Mind(conn)
    learned = mind.learn_from_pairs(pairs(lambda x:3*x+2),["x"])
    prediction = mind.commit_prediction(learned["cognon_id"],{"x":9})
    second_conn = sqlite3.connect(path,isolation_level=None)
    second = Mind(second_conn)
    assert second.predictions[prediction.prediction_id].outcome_ms is None
    assert second.predictions[prediction.prediction_id].predicted == 29
    assert mind.observe_outcome(prediction.prediction_id,29)["residual"] == 0
    with pytest.raises(ValueError,match="double reveal"):
        second.observe_outcome(prediction.prediction_id,30)
    reopened = Mind(second_conn)
    assert reopened.predictions[prediction.prediction_id].outcome == 29
    with pytest.raises(ValueError,match="double reveal"):
        reopened.observe_outcome(prediction.prediction_id,29)
    conn.close();second_conn.close()


def test_prediction_operations_do_not_commit_callers_transaction():
    conn = sqlite3.connect(":memory:")
    mind = Mind(conn)
    conn.execute("BEGIN")
    record = PredictionRecord("test",[],None,7,"engine",1)
    mind.persist_prediction(record)
    assert conn.in_transaction
    assert conn.execute("SELECT count(*) FROM mind_predictions").fetchone()[0] == 1
    conn.rollback()
    assert conn.execute("SELECT count(*) FROM mind_predictions").fetchone()[0] == 0


def test_actual_contradiction_invalidates_the_exact_program():
    mind = Mind()
    result = mind.learn_from_pairs(pairs(lambda x:2*x),["x"])
    pred = mind.commit_prediction(result["cognon_id"],{"x":10})
    delta = mind.observe_outcome(pred.prediction_id,21)
    assert delta["status"] == "hypothesis"
    assert mind.predict_value(result["cognon_id"],{"x":10}) == UNKNOWN


def test_queries_do_not_count_as_learning_and_input_types_are_checked():
    mind = Mind()
    result = mind.learn_from_pairs(pairs(lambda x:3*x),["x"])
    before = mind.state_digest()
    for _ in range(5): assert mind.predict_value(result["cognon_id"],{"x":9}) == 27
    assert mind.state_digest() == before
    assert mind.predict_value(result["cognon_id"],{"x":TypedValue("seq",[1,2])}) == UNKNOWN


def test_legacy_duplicate_library_definitions_load_once_without_breaking_calls(tmp_path):
    conn = sqlite3.connect(tmp_path/"legacy.sqlite",isolation_level=None)
    mind = Mind(conn)
    body = op("MULTIPLY",var(),const(3))
    for lid in ["old_one","old_two","old_three"]:
        conn.execute("INSERT INTO mind_library VALUES(?,?)",(lid,json.dumps({
            "id":lid,"params":["x"],"ast":body,"arity":1,"description_cost":5,"success":0,"fail":0})))
    c = make_cognon(expression={"op":"APPLY","fn":"old_three","args":[var()]},inputs=[("x","rational")])
    mind._persist_cognon(c)
    restored = Mind(conn)
    assert len(restored.library) == 1
    assert restored.predict_value(c.id,{"x":4}) == 12
    assert conn.execute("SELECT count(*) FROM mind_library").fetchone()[0] == 3  # history preserved
