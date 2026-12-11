"""Existential + world substrate — connected fabric, not a dictionary flood.

Seeds deep concepts so questions like "what is life" / philosophy / electricity
have structure to fire, and unknowns have neighbors to pursue. Idempotent.
"""

from __future__ import annotations

import uuid

from .concepts import ConceptStore, Relation
from .world_fabric import FABRIC

CORE = [
    ("life", "IS_A", "process"),
    ("life", "MEANS", "the condition of living organisms that grow, persist, and respond"),
    ("life", "REQUIRES", "energy"),
    ("life", "CAUSES", "growth"),
    ("death", "IS_A", "state"),
    ("death", "MEANS", "the end of life in an organism"),
    ("human", "IS_A", "organism"),
    ("human", "IS_A", "mammal"),
    ("human", "HAS_PROPERTY", "alive"),
    ("human", "CAN", "speak"),
    ("human", "REQUIRES", "food"),
    ("mind", "IS_A", "process"),
    ("mind", "MEANS", "the capacity to experience, learn, and act from what was acquired"),
    ("mind", "LOCATED_IN", "human"),
    ("experience", "CAUSES", "learning"),
    ("learning", "CAUSES", "knowledge"),
    ("knowledge", "ENABLES", "prediction"),
    ("prediction", "REQUIRES", "knowledge"),
    ("unknown", "IS_A", "gap"),
    ("gap", "MEANS", "missing structure the mind tries to close"),
    ("math", "IS_A", "language"),
    ("math", "MEANS", "the language of quantity, structure, and relation"),
    ("math", "USED_FOR", "describing patterns"),
    ("ai", "IS_A", "system"),
    ("ai", "MEANS", "artificial systems that learn or act from acquired structure"),
    ("ai", "SAME_AS", "artificial intelligence"),
    ("world", "IS_A", "environment"),
    ("world", "MEANS", "the shared environment of experience"),
    ("genesis", "IS_A", "mind"),
    ("organism", "REQUIRES", "energy"),
    ("organism", "HAS_PROPERTY", "alive"),
    ("energy", "ENABLES", "life"),
]


def _all_triples() -> list[tuple[str, str, str]]:
    seen: set[tuple[str, str, str]] = set()
    out: list[tuple[str, str, str]] = []
    for triple in list(CORE) + list(FABRIC):
        key = (triple[0].casefold(), triple[1], triple[2].casefold())
        if key in seen:
            continue
        seen.add(key)
        out.append(triple)
    return out


def ensure_core_substrate(store: ConceptStore, *, source: str = "core_substrate") -> int:
    if store.find_by_label("life") and store.find_by_label("mind") and store.find_by_label("math"):
        # Already present — still fill any missing edges below.
        pass
    added = 0
    evidence = "substrate_" + str(uuid.uuid4())[:8]
    concept_rels = {
        "IS_A", "REQUIRES", "ENABLES", "CAUSES", "LOCATED_IN", "SAME_AS",
        "USED_FOR", "PART_OF", "DIFFERENT_FROM", "CAN",
    }
    for subj, rel, obj in _all_triples():
        sc = store.ensure_labeled_concept(subj, evidence)
        if rel in concept_rels:
            oc = store.ensure_labeled_concept(obj, evidence)
            object_value, object_is_concept = oc.concept_id, True
        else:
            object_value, object_is_concept = obj, False
        exists = False
        for r in store.active_relations(subject_id=sc.concept_id, type=rel):
            if r.object_value == object_value and r.object_is_concept == object_is_concept:
                exists = True
                break
        if exists:
            continue
        store.upsert_relation(Relation(
            relation_id="rel_" + str(uuid.uuid4())[:8],
            type=rel,
            subject_id=sc.concept_id,
            object_value=object_value,
            object_is_concept=object_is_concept,
            context="core_substrate",
            evidence_ids=[evidence],
            provenance={"source": source, "epistemic": "seeded_substrate"},
            uncertainty="seeded",
        ))
        added += 1
    return added
