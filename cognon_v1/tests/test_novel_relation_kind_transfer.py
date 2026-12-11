"""Causal experiment: acquire a new relation KIND, then transfer its property.

Claim under test
----------------
Genesis can acquire a relation kind that is NOT in RELATION_TYPES, induce a
structural property (transitivity) from completed-chain experience, and use
that property on a materially different entity set.

Anti-false-green
----------------
1. The novel surface must not appear in RELATION_TYPES / TRANSITIVE.
2. Ablation with allow_induce=False must fail the transfer query.
3. A control predicate without completed-chain experience must not transfer.
4. Examiner keyword tricks are irrelevant — we assert derivation path + status.
"""

from __future__ import annotations

from cognon_v1.core.concepts import RELATION_TYPES
from cognon_v1.core.relations import TRANSITIVE
from cognon_v1.core.runtime import CognonRuntime
from cognon_v1.core.relation_kinds import kind_id_for_surface


NOVEL = "glorbles"
CONTROL = "zorps"


def say(rt, text):
    return rt.handle_interaction(text)["response"]


def _assert_not_preprogrammed(surface: str) -> None:
    assert surface.upper() not in RELATION_TYPES
    assert surface.upper() not in TRANSITIVE
    assert surface.casefold() not in {t.casefold() for t in RELATION_TYPES}
    assert surface.casefold() not in {t.casefold() for t in TRANSITIVE}


def _train_transitive_kind(rt, surface: str) -> dict:
    """Two completed chains → induce transitivity on an acquired kind."""
    # Chain 1: a→b, b→c, a→c
    r1 = say(rt, f"alpha {surface} beta")
    r2 = say(rt, f"beta {surface} gamma")
    r3 = say(rt, f"alpha {surface} gamma")
    # Chain 2: p→q, q→r, p→r
    r4 = say(rt, f"prism {surface} quartz")
    r5 = say(rt, f"quartz {surface} resin")
    r6 = say(rt, f"prism {surface} resin")
    return {
        "responses": [r1, r2, r3, r4, r5, r6],
        "kind_id": kind_id_for_surface(surface),
    }


def test_novel_surface_is_not_a_preprogrammed_relation_type():
    _assert_not_preprogrammed(NOVEL)
    _assert_not_preprogrammed(CONTROL)


def test_acquire_new_relation_kind_not_in_relation_types(tmp_path):
    rt = CognonRuntime(tmp_path / "kind.sqlite")
    _assert_not_preprogrammed(NOVEL)
    resp = say(rt, f"alpha {NOVEL} beta")
    assert resp["uncertainty"] == "acquired_relation_kind"
    kind = resp["derivation"]["kind"]
    assert kind["was_preprogrammed_type"] is False
    assert kind["kind_id"] == kind_id_for_surface(NOVEL)
    assert kind["kind_id"] not in RELATION_TYPES
    assert kind["surface"] == NOVEL
    assert rt.interact.kinds.get(kind["kind_id"]) is not None
    # Direct edge query works without transitivity.
    q = say(rt, f"does alpha {NOVEL} beta?")
    assert q["derivation"]["status"] == "yes"
    assert "acquired_relation_kind" in q["derivation"].get("rules", [])
    rt.store.close()


def test_induce_transitivity_and_transfer_to_new_entities(tmp_path):
    rt = CognonRuntime(tmp_path / "transfer.sqlite")
    trained = _train_transitive_kind(rt, NOVEL)
    kind = rt.interact.kinds.get(trained["kind_id"])
    assert kind is not None
    assert kind.transitive is True
    assert kind.supporting_chains >= 2
    assert NOVEL.upper() not in TRANSITIVE  # property was not pre-coded

    # Transfer: new entities, only two edges, ask the transitive hop.
    say(rt, f"xenon {NOVEL} yttrium")
    say(rt, f"yttrium {NOVEL} zinc")
    transferred = say(rt, f"does xenon {NOVEL} zinc?")
    assert transferred["derivation"]["status"] == "yes"
    rules = transferred["derivation"].get("rules") or []
    assert "acquired_transitivity" in rules
    assert "typed_relation_path" in rules
    rt.store.close()


def test_ablation_without_induction_blocks_transfer(tmp_path):
    """Negative control: same experience, induction disabled → transfer fails."""
    rt = CognonRuntime(tmp_path / "ablate.sqlite")
    # Rebuild interact with induction off (production-reachable ablation).
    from cognon_v1.core.interact import InteractionEngine

    rt.interact = InteractionEngine(
        rt.concepts, mind=rt.mind, allow_relation_kind_induce=False
    )
    rt.interact.ops = rt.ops
    _train_transitive_kind(rt, NOVEL)
    kind = rt.interact.kinds.get(kind_id_for_surface(NOVEL))
    assert kind is not None
    assert kind.transitive is False  # never induced

    say(rt, f"xenon {NOVEL} yttrium")
    say(rt, f"yttrium {NOVEL} zinc")
    transferred = say(rt, f"does xenon {NOVEL} zinc?")
    assert transferred["derivation"]["status"] == "unknown"
    rules = transferred["derivation"].get("rules") or []
    assert "acquired_transitivity" not in rules
    rt.store.close()


def test_control_predicate_without_chain_completions_does_not_transfer(tmp_path):
    """Different novel verb, only disconnected edges → no transitivity."""
    rt = CognonRuntime(tmp_path / "control.sqlite")
    _assert_not_preprogrammed(CONTROL)
    # Experience edges but NEVER complete a→c for any chain.
    say(rt, f"alpha {CONTROL} beta")
    say(rt, f"beta {CONTROL} gamma")
    say(rt, f"prism {CONTROL} quartz")
    say(rt, f"quartz {CONTROL} resin")
    kind = rt.interact.kinds.get(kind_id_for_surface(CONTROL))
    assert kind is not None
    assert kind.transitive is False
    assert kind.supporting_chains == 0

    say(rt, f"xenon {CONTROL} yttrium")
    say(rt, f"yttrium {CONTROL} zinc")
    transferred = say(rt, f"does xenon {CONTROL} zinc?")
    assert transferred["derivation"]["status"] == "unknown"
    rt.store.close()


def test_acquired_kind_persists_across_reopen(tmp_path):
    db = tmp_path / "persist.sqlite"
    rt = CognonRuntime(db)
    _train_transitive_kind(rt, NOVEL)
    kid = kind_id_for_surface(NOVEL)
    assert rt.interact.kinds.get(kid).transitive is True
    rt.store.close()

    rt2 = CognonRuntime(db)
    kind = rt2.interact.kinds.get(kid)
    assert kind is not None
    assert kind.transitive is True
    say(rt2, f"neon {NOVEL} oxygen")
    say(rt2, f"oxygen {NOVEL} phosphorus")
    transferred = say(rt2, f"does neon {NOVEL} phosphorus?")
    assert transferred["derivation"]["status"] == "yes"
    assert "acquired_transitivity" in (transferred["derivation"].get("rules") or [])
    rt2.store.close()
