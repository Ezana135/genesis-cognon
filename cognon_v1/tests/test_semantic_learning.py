"""Behavioral checks for acquired wording, relational evidence, and correction."""

from __future__ import annotations

import hashlib
from fractions import Fraction
from pathlib import Path

from cognon_v1.core.concepts import Relation
from cognon_v1.core.runtime import CognonRuntime


def say(rt, text, **kwargs):
    return rt.handle_interaction(text, **kwargs)["response"]


def teach_wording(rt, wording, meaning):
    return say(rt, f'Teach wording "{wording}" means "{meaning}"')


def test_acquired_argument_order_generalizes_and_persists(tmp_path):
    db = tmp_path / "learner.sqlite"
    rt = CognonRuntime(db)
    code = Path(__file__).parents[1] / "language" / "constructions.py"
    before = hashlib.sha256(code.read_bytes()).hexdigest()
    first = teach_wording(rt, "Mira shelters Pebble", "Pebble is inside Mira")
    second = teach_wording(rt, "Noor shelters Gem", "Gem is inside Noor")
    assert first["derivation"]["interpretation_learning"]["status"] == "example_recorded"
    assert second["derivation"]["interpretation_learning"]["status"] == "construction_acquired"
    novel = say(rt, "Harbor shelters Opal")
    assert novel["derivation"]["interpretation"]["origin"] == "acquired"
    assert novel["derivation"]["interpretation"]["meaning"]["subject"] == "Opal"
    assert novel["derivation"]["interpretation"]["meaning"]["obj"] == "Harbor"
    result = say(rt, "Is Opal inside Harbor?")
    assert result["derivation"]["status"] == "yes"
    assert novel["evidence_ids"][0] in result["evidence_ids"]
    # An intact supplied parser is still available in the grammar ablation.
    ablated = rt.interact.interpret("Clara shelters Onyx", use_acquired=False)
    assert all(c.get("relation") != "LOCATED_IN" for c in ablated)
    assert rt.interact.interpret("Is Opal inside Harbor?", use_acquired=False)[0]["kind"] == "query"
    rt.store.close()
    rt = CognonRuntime(db)
    assert say(rt, "Workshop shelters Ruby")["derivation"]["interpretation"]["origin"] == "acquired"
    assert say(rt, "Is Ruby inside Workshop?")["derivation"]["status"] == "yes"
    assert hashlib.sha256(code.read_bytes()).hexdigest() == before
    rt.store.close()


def test_one_example_does_not_generalize_unseen_roles(tmp_path):
    rt = CognonRuntime(tmp_path / "one.sqlite")
    teach_wording(rt, "Mira cradles Opal", "Opal is inside Mira")
    unknown = rt.interact.interpret("Noor cradles Gem")
    assert all(c.get("relation") != "LOCATED_IN" for c in unknown)
    assert not rt.interact.constructions.snapshot()["constructions"]
    rt.store.close()


def test_aliases_share_properties_but_explicit_denial_overrides_inheritance(tmp_path):
    rt = CognonRuntime(tmp_path / "aliases.sqlite")
    say(rt, "A velek is a tool.")
    say(rt, "A tool is blue.")
    say(rt, "Velek is the same as Cinder.")
    assert say(rt, "Is Cinder blue?")["derivation"]["status"] == "yes"
    say(rt, "Cinder is not blue.")
    assert say(rt, "Is Velek blue?")["derivation"]["status"] == "no"
    rt.store.close()


def test_reported_source_excerpt_is_not_a_world_property(tmp_path):
    rt = CognonRuntime(tmp_path / "source.sqlite")
    concept = rt.concepts.ensure_labeled_concept("Report", "source-evidence")
    rt.concepts.upsert_relation(Relation(
        relation_id="source-rel", type="HAS_PROPERTY", subject_id=concept.concept_id,
        object_value="accurate", object_is_concept=False,
        context="source_excerpt", evidence_ids=["source-evidence"],
        provenance={"excluded_from_world_inference": True},
        uncertainty="source_reported_claim",
    ))
    assert say(rt, "Is Report accurate?")["derivation"]["status"] == "unknown"
    rt.store.close()


def test_drawing_uses_requested_and_acquired_parameters(tmp_path):
    rt = CognonRuntime(tmp_path / "drawing.sqlite")
    direct = say(rt, "Draw three red circles")
    program = direct["proposed_actions"][0]["program"]
    assert len([p for p in program if p["op"] == "Circle"]) == 3
    assert program[0]["value"] == "#e44a4a"
    assert not say(rt, "Draw an unknown nebula")["proposed_actions"]
    say(rt, "Lumil is a triangle.")
    say(rt, "Lumil is blue.")
    learned = say(rt, "Draw Lumil")
    assert learned["derivation"]["parameter_origin"] == "acquired_relations"
    program = learned["proposed_actions"][0]["program"]
    assert len([p for p in program if p["op"] == "Line"]) == 3
    assert program[0]["value"] == "#4778d8"
    assert len(learned["evidence_ids"]) >= 3
    say(rt, "Actually, Lumil is red.")
    assert say(rt, "Draw Lumil")["proposed_actions"][0]["program"][0]["value"] == "#e44a4a"
    # Removing the acquired class removes the ability to render the unknown name.
    concept = rt.concepts.find_by_label("Lumil")[0]
    rt.concepts.deactivate_relations(subject_id=concept.concept_id, type="IS_A", evidence_id="ablation")
    assert not say(rt, "Draw Lumil")["proposed_actions"]
    rt.store.close()


def test_music_varies_real_output_and_preserves_unknown_theme(tmp_path):
    rt = CognonRuntime(tmp_path / "music.sqlite")
    music = say(rt, "Compose a melody with 6 notes at 120 bpm descending")["proposed_actions"][0]["sequence"]
    assert music["tempo"] == 120
    assert len(music["notes"]) == 6
    assert music["notes"][0]["pitch"] > music["notes"][-1]["pitch"]
    assert not say(rt, "Compose a melody for zephyr")["proposed_actions"]
    say(rt, "Zephyr is slow.")
    acquired = say(rt, "Compose a melody for Zephyr")
    assert acquired["derivation"]["parameter_origin"] == "acquired_relations"
    assert acquired["proposed_actions"][0]["sequence"]["tempo"] == 72
    say(rt, "Actually, Zephyr is fast.")
    assert say(rt, "Compose a melody for Zephyr")["proposed_actions"][0]["sequence"]["tempo"] == 128
    rt.store.close()


def test_ownership_corrections_are_source_scoped(tmp_path):
    rt = CognonRuntime(tmp_path / "owners.sqlite")
    say(rt, "I have a ferret named Rivulet.", source_id="speaker-one")
    say(rt, "Rivulet is my friend's ferret.", source_id="speaker-two")
    disputed = say(rt, "Whose ferret is Rivulet?")
    assert disputed["uncertainty"] == "conflict"
    # A correction by one speaker must not erase another speaker's evidence.
    say(rt, "Actually, Rivulet is my friend's ferret.", source_id="speaker-one")
    answer = say(rt, "Whose ferret is Rivulet?")
    assert "friend" in answer["text"]
    assert answer["uncertainty"] == ""
    assert len(answer["derivation"]["premises"]) == 2
    assert say(rt, "Is Rivulet a ferret?")["derivation"]["status"] == "yes"
    rt.store.close()


def test_constant_semantic_slot_is_not_unjustifiably_generalized(tmp_path):
    rt = CognonRuntime(tmp_path / "constant.sqlite")
    teach_wording(rt, "Mira glazes Opal", "Opal is inside Mira")
    teach_wording(rt, "Noor glazes Opal", "Opal is inside Noor")
    assert rt.interact.interpret("Fenn glazes Opal")[0]["relation"] == "LOCATED_IN"
    assert all(c.get("relation") != "LOCATED_IN"
               for c in rt.interact.interpret("Fenn glazes Pearl"))
    rt.store.close()


def test_conflicting_learned_parses_ask_without_asserting(tmp_path):
    rt = CognonRuntime(tmp_path / "ambiguity.sqlite")
    for wording, meaning in [
        ("Mira greets Noor", "Mira is inside Noor"),
        ("Fenn greets Lena", "Fenn is inside Lena"),
        ("Mira greets Noor", "Mira is part of Noor"),
        ("Fenn greets Lena", "Fenn is part of Lena"),
    ]:
        teach_wording(rt, wording, meaning)
    before = len(rt.concepts.active_relations())
    answer = say(rt, "Amir greets Rina")
    assert answer["uncertainty"] == "ambiguous_interpretation"
    assert len(rt.concepts.active_relations()) == before
    assert not rt.concepts.find_by_label("Amir")
    rt.store.close()


def test_multiclause_inference_correction_retention_and_real_premises(tmp_path):
    db = tmp_path / "relations.sqlite"
    rt = CognonRuntime(db)
    taught = say(rt, "A lumil is a tool. A tool is red. A tool is round.")
    answer = say(rt, "Is lumil red?")
    assert answer["derivation"]["status"] == "yes"
    premises = answer["derivation"]["premises"]
    assert {p["relation"] for p in premises} == {"IS_A", "HAS_PROPERTY"}
    assert set(answer["evidence_ids"]) <= set(taught["evidence_ids"])
    say(rt, "Actually, lumil is not red.")
    assert say(rt, "Is lumil red?")["derivation"]["status"] == "no"
    assert say(rt, "Is lumil round?")["derivation"]["status"] == "yes"
    unknown = say(rt, "Is lumil blue?")
    assert unknown["derivation"]["status"] == "unknown"
    assert not unknown["text"].startswith("No")
    rt.store.close()
    rt = CognonRuntime(db)
    assert say(rt, "Is lumil red?")["derivation"]["status"] == "no"
    assert say(rt, "Is lumil round?")["derivation"]["status"] == "yes"
    rt.store.close()


def test_containment_correction_removes_only_dependent_inference(tmp_path):
    rt = CognonRuntime(tmp_path / "containment.sqlite")
    say(rt, "Pebble is inside Bag. Bag is inside Room. Pebble is smooth.")
    before = say(rt, "Is Pebble inside Room?")
    assert before["derivation"]["status"] == "yes"
    say(rt, "Actually, Bag is inside Garden.")
    assert say(rt, "Is Pebble inside Room?")["derivation"]["status"] == "unknown"
    assert say(rt, "Is Pebble inside Garden?")["derivation"]["status"] == "yes"
    assert say(rt, "Is Pebble smooth?")["derivation"]["status"] == "yes"
    assert all(p["relation_id"] not in {
        q["relation_id"] for q in say(rt, "Is Pebble inside Garden?")["derivation"]["premises"]
    } for p in before["derivation"]["premises"] if
        rt.concepts.get_relation(p["relation_id"]).active is False)
    rt.store.close()


def test_membership_negation_is_not_nonidentity(tmp_path):
    rt = CognonRuntime(tmp_path / "negation.sqlite")
    say(rt, "Nori is a bird. Nori is different from bird.")
    assert say(rt, "Is Nori a bird?")["derivation"]["status"] == "yes"
    say(rt, "Actually, Nori is not a bird.")
    result = say(rt, "Is Nori a bird?")
    assert result["derivation"]["status"] == "no"
    assert any(p["relation"] == "IS_A" and p["negated"]
               for p in result["derivation"]["premises"])
    rt.store.close()


def test_disputed_premise_does_not_become_certain_downstream_fact(tmp_path):
    rt = CognonRuntime(tmp_path / "disputed-premise.sqlite")
    say(rt, "Tarin is a glider. A glider is an aircraft. A glider can fly.")
    say(rt, "Tarin is not a glider.", source_id="second-observer")
    inherited = say(rt, "Can Tarin fly?")
    assert inherited["derivation"]["status"] == "conflict"
    assert any(p["negated"] for p in inherited["derivation"]["premises"])
    assert say(rt, "Is Tarin an aircraft?")["derivation"]["status"] == "conflict"
    rt.store.close()


def test_correction_keeps_other_sources_and_exposes_conflict(tmp_path):
    rt = CognonRuntime(tmp_path / "sources.sqlite")
    say(rt, "Opal is red.", source_id="speaker-a")
    say(rt, "Opal is not red.", source_id="speaker-b")
    assert say(rt, "Is Opal red?")["derivation"]["status"] == "conflict"
    say(rt, "Actually, Opal is blue.", source_id="speaker-a")
    assert say(rt, "Is Opal red?")["derivation"]["status"] == "no"
    negative = [r for r in rt.concepts.active_relations(include_negated=True) if r.negated]
    assert negative[0].provenance["source_id"] == "speaker-b"
    rt.store.close()


def test_pronouns_do_not_cross_conversation_sessions(tmp_path):
    rt = CognonRuntime(tmp_path / "sessions.sqlite")
    say(rt, "Opal is green.", session_id="first")
    assert say(rt, "Is it green?", session_id="first")["derivation"]["status"] == "yes"
    assert say(rt, "It is red.", session_id="second")["uncertainty"] == "missing_interpretation"
    assert say(rt, "It is red.", session_id="first", source_id="unrelated-speaker")["uncertainty"] == "missing_interpretation"
    assert not rt.concepts.find_by_label("it")
    rt.store.close()


def test_numeric_direction_follows_learned_binding_not_letter_y(tmp_path):
    rt = CognonRuntime(tmp_path / "variable_names.sqlite")
    say(rt, "v = 2 * y + 1", session_id="reversed-names")
    assert "17" in say(rt, "What is v when y is 8?", session_id="reversed-names")["text"]
    inverse = say(rt, "What is y when v is 17?", session_id="reversed-names")
    assert Fraction(str(inverse["derivation"]["inversion"]["value"])) == 8
    say(rt, "q = 3 * p + 1", session_id="renamed")
    assert "25" in say(rt, "What is q when p is 8?", session_id="renamed")["text"]
    inverse = say(rt, "What is p when q is 25?", session_id="renamed")
    assert Fraction(str(inverse["derivation"]["inversion"]["value"])) == 8
    rt.store.close()


def test_http_numeric_language_preserves_large_integer_and_decimal_exactness(tmp_path):
    import http.client
    import json
    import threading
    from http.server import ThreadingHTTPServer
    from cognon_v1.app import AppState, make_handler

    state = AppState(tmp_path / "exact-http.sqlite")
    server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(state))
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def turn(text):
        conn = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=10)
        try:
            conn.request("POST", "/api/interact", json.dumps({"text": text, "session_id": "exact"}),
                         {"Content-Type": "application/json"})
            response = conn.getresponse()
            body = json.loads(response.read())
            assert response.status == 200, body
            return body["response"]
        finally:
            conn.close()

    try:
        turn("y = 1 * v + 0.1")
        result = turn("What is y when v is 9007199254740993?")
        expected = Fraction(9007199254740993) + Fraction(1, 10)
        assert result["derivation"]["bindings"]["v"] == "9007199254740993"
        assert str(expected) in result["text"]
        prediction_id = result["prediction_id"]
        assert state.runtime.mind.predictions[prediction_id].predicted == expected
        turn("When v is 9007199254740993, y is 9007199254740993.1")
        assert state.runtime.mind.predictions[prediction_id].outcome == expected
        assert state.runtime.mind.predictions[prediction_id].residual == 0
        stored = json.loads(state.runtime.store.conn.execute(
            "SELECT payload FROM language_numeric_examples"
        ).fetchone()[0])
        assert stored["x"] == "9007199254740993"
        assert stored["y"] == str(expected)

        decimal = "0.10000000000000000001"
        result = turn(f"What is y when v is {decimal}?")
        assert Fraction(result["derivation"]["bindings"]["v"]) == Fraction(decimal)
        assert state.runtime.mind.predictions[result["prediction_id"]].predicted == Fraction(decimal) + Fraction(1, 10)

        # Coefficients and constants must also reach the AST without a float.
        turn("y = 9007199254740993 * v + 0.00000000000000000001")
        result = turn("What is y when v is 2?")
        expected = 2 * Fraction(9007199254740993) + Fraction(1, 10**20)
        assert state.runtime.mind.predictions[result["prediction_id"]].predicted == expected
        assert str(expected) in result["text"]
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=3)
        state.runtime.store.close()


def test_same_node_is_not_its_own_container_or_predecessor(tmp_path):
    rt = CognonRuntime(tmp_path / "cycles.sqlite")
    say(rt, "Bag is a container. Dawn happens before Lunch.")
    assert say(rt, "Is Bag inside Bag?")["derivation"]["status"] != "yes"
    assert say(rt, "Is Dawn before Dawn?")["derivation"]["status"] != "yes"
    rt.store.close()


def test_numeric_task_binding_and_teaching_are_not_fake_predictions(tmp_path):
    db = tmp_path / "numeric.sqlite"
    rt = CognonRuntime(db)
    say(rt, "when v is 1, y is 3", session_id="growth")
    say(rt, "when v is 2, y is 6", session_id="growth")
    assert len(rt.mind.predictions) == 0
    say(rt, "y is twice v", session_id="distance")
    assert "51" in say(rt, "what is y when v is 17", session_id="growth")["text"]
    pending = list(rt.mind.predictions.values())[-1]
    assert pending.outcome_ms is None
    say(rt, "when v is 17, y is 51", session_id="growth")
    assert rt.mind.predictions[pending.prediction_id].outcome_ms is not None
    assert "34" in say(rt, "what is y when v is 17", session_id="distance")["text"]
    rt.store.close()
    rt = CognonRuntime(db)
    assert "51" in say(rt, "what is y when v is 17", session_id="growth")["text"]
    assert "34" in say(rt, "what is y when v is 17", session_id="distance")["text"]
    rt.store.close()


def test_conversational_prediction_closes_after_restart_with_real_outcome(tmp_path):
    import json

    db = tmp_path / "pending-restart.sqlite"
    rt = CognonRuntime(db)
    say(rt, "y = 1 * v + 0.1", session_id="retained-forecast")
    revision = rt.ops.learner_revision()
    forecast = say(rt, "What is y when v is 9007199254740993?", session_id="retained-forecast")
    prediction_id = forecast["prediction_id"]
    assert rt.ops.learner_revision() == revision  # pending bookkeeping is not learning
    assert rt.mind.predictions[prediction_id].outcome_ms is None
    rt.store.close()

    rt = CognonRuntime(db)
    raw = "When v is 9007199254740993, y is 9007199254740993.1"
    turn = rt.handle_interaction(raw, session_id="retained-forecast")
    assert turn["response"]["prediction_id"] == prediction_id
    observed = rt.mind.predictions[prediction_id]
    expected = Fraction("9007199254740993.1")
    assert observed.outcome_ms is not None
    assert observed.predicted == observed.outcome == expected
    assert observed.residual == 0
    outcome_evidence = turn["event"]["event_id"]
    assert outcome_evidence in turn["response"]["evidence_ids"]
    assert rt.store.get_evidence(outcome_evidence)["event"]["payload"]["text"] == raw
    saved = json.loads(rt.store.conn.execute(
        "SELECT payload FROM language_numeric_examples WHERE evidence_id=?", (outcome_evidence,)
    ).fetchone()[0])
    assert saved["y"] == str(expected)
    assert not rt.store.conn.execute("SELECT 1 FROM language_numeric_pending").fetchone()
    rt.store.close()

    rt = CognonRuntime(db)
    assert rt.mind.predictions[prediction_id].outcome_ms == observed.outcome_ms
    assert not rt.interact._numeric_pending
    rt.store.close()


def test_numeric_contradiction_keeps_evidence_until_explicit_correction(tmp_path):
    rt = CognonRuntime(tmp_path / "numeric-conflict.sqlite")
    say(rt, "when v is 1, y is 3")
    say(rt, "when v is 2, y is 6")
    conflict = say(rt, "when v is 2, y is 8")
    assert conflict["uncertainty"] == "conflicting_examples"
    assert len(conflict["evidence_ids"]) == 3
    assert say(rt, "what is y when v is 10")["uncertainty"]
    say(rt, "Actually, when v is 2, y is 8")
    assert not say(rt, "what is y when v is 10")["uncertainty"]
    rt.store.close()


def test_questions_do_not_manufacture_hypothesis_facts(tmp_path):
    rt = CognonRuntime(tmp_path / "questions.sqlite")
    say(rt, "Opal is a stone.")
    before = rt.concepts.snapshot()
    say(rt, "What evidence would distinguish the possible explanations?")
    assert rt.concepts.snapshot() == before
    rt.store.close()
