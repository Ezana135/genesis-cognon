"""Live capability examiner — YES/NO against CognonRuntime (not an LLM)."""

from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import tempfile
import json
import time

from cognon_v1.core.runtime import CognonRuntime
from cognon_v1.evaluation.overnight import measure_transfer, measure_entity_property
from cognon_v1.evaluation.experiments import run_section_13_visual


def _say(rt: CognonRuntime, text: str) -> str:
    return rt.handle_interaction(text)["response"]["text"]


def exam_language(rt: CognonRuntime) -> dict:
    a = _say(rt, "helllo")
    b = _say(rt, "A zindle is a container.")
    c = _say(rt, "What is a zindle?")
    d = _say(rt, "A zindle is used for storing seed.")
    e = _say(rt, "What is a zindle used for?")
    yes = (
        ("Hello" in a)
        and ("zindle" in c.lower() or "container" in c.lower() or "IS_A" in c)
        and ("seed" in e.lower() or "stor" in e.lower() or "USED_FOR" in e)
    )
    return {
        "capability": "language",
        "verdict": "YES" if yes else "NO",
        "samples": [a, b, c, d, e],
    }


def exam_learning(rt: CognonRuntime) -> dict:
    _say(rt, "I have a bird named Quor.")
    a = _say(rt, "What is my bird's name?")
    _say(rt, "Actually, Quor is my friend's bird.")
    b = _say(rt, "Whose bird is Quor?")
    # IS_A correction must retire the old parent so inherited uses follow the new premise
    _say(rt, "A zorvox is a catalyst.")
    _say(rt, "A catalyst is used for accelerating reactions.")
    _say(rt, "Actually, a zorvox is a inhibitor.")
    _say(rt, "A inhibitor is used for slowing reactions.")
    c = _say(rt, "What is a zorvox used for?")
    d = _say(rt, "Is zorvox a catalyst?")
    e = _say(rt, "please tell me what zorvox is used to do")
    yes = (
        ("Quor" in a)
        and ("friend" in b.lower())
        and ("slow" in c.lower())
        and ("accelerat" not in c.lower())
        and (not d.lower().startswith("yes"))
        and ("slow" in e.lower())
    )
    return {
        "capability": "learning_revise",
        "verdict": "YES" if yes else "NO",
        "samples": [a, b, c, d, e],
    }


def exam_reasoning(rt: CognonRuntime) -> dict:
    _say(rt, "P is inside Q.")
    _say(rt, "Q is inside R.")
    a = _say(rt, "Is P inside R?")
    _say(rt, "A warg is a mammal.")
    _say(rt, "A mammal is an animal.")
    b = _say(rt, "Is a warg an animal?")
    yes = a.lower().startswith("yes") and b.lower().startswith("yes")
    return {
        "capability": "reasoning_transitivity",
        "verdict": "YES" if yes else "NO",
        "samples": [a, b],
    }


def exam_abstraction_transfer() -> dict:
    t = measure_transfer(max_seconds=6.0)
    sig = t["transfer_signal"]
    yes = bool(sig.get("B_used_library")) and t["B_with_abstractions"]["holdout_accuracy"] >= 0.99
    c_uses = bool((t["C_abstractions_disabled"].get("uses_library") or []))
    yes = yes and (not c_uses)
    return {
        "capability": "abstraction_transfer",
        "verdict": "YES" if yes else "NO",
        "samples": [
            sig,
            t["B_with_abstractions"].get("expression"),
            t["C_abstractions_disabled"].get("expression"),
        ],
    }


def exam_numeric_conversation(rt: CognonRuntime) -> dict:
    _say(rt, "when v is 0, y is 1")
    _say(rt, "when v is 1, y is 4")
    _say(rt, "when v is 2, y is 7")
    a = _say(rt, "what is y when v is 10")
    # separate natural-language affine phrasing on fresh pairs window
    _say(rt, "y is twice v")
    b = _say(rt, "what is y when v is 10")
    # direct NL affine install (must not time out under large library)
    _say(rt, "y is 5 more than v")
    c = _say(rt, "what is y when v is 10")
    _say(rt, "y is 3 less than v")
    d = _say(rt, "what is y when v is 10")
    _say(rt, "y is 4 times v")
    e = _say(rt, "what is y when v is 10")
    _say(rt, "y is half of v")
    f = _say(rt, "what is y when v is 10")
    yes = (
        "31" in a.replace(" ", "")
        and "20" in b.replace(" ", "")
        and "15" in c.replace(" ", "")
        and "7" in d.replace(" ", "")
        and "40" in e.replace(" ", "")
        and "5" in f.replace(" ", "").split("(")[0]
    )
    return {
        "capability": "numeric_learn_and_predict",
        "verdict": "YES" if yes else "NO",
        "samples": [a, b, c, d, e, f],
    }


def exam_perception_to_creativity_compound() -> dict:
    """Object learned from frame becomes a concept that drives draw + describe."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "p2c.sqlite")

        def stamp(shape, origin):
            frame = [[0] * 16 for _ in range(16)]
            ox, oy = origin
            for dx, dy in shape:
                frame[oy + dy][ox + dx] = 1
            return frame

        L = ((0, 0), (0, 1), (1, 1))
        taught = rt.handle_vision_event(
            {"kind": "frame_objects", "frame": stamp(L, (2, 2)), "teach_label": "lorn"}
        )
        _say(rt, "A lorn is used for marking corners.")
        desc = _say(rt, "tell me about lorn")
        draw = _say(rt, "draw a lorn")
        hit = rt.recognize_object(stamp(L, (10, 6)))
        yes = (
            "lorn" in (taught["response"]["text"] or "").lower()
            and hit.get("label") == "lorn"
            and ("marking" in desc.lower() or "USED_FOR" in desc)
            and ("lorn" in draw.lower())
            and ("marking" in draw.lower() or "USED_FOR" in draw or "corners" in draw.lower())
        )
        samples = [taught["response"]["text"], desc, draw, hit]
        rt.store.close()
    return {
        "capability": "perception_to_creativity_compound",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_parts_of() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "parts.sqlite")
        _say(rt, "A wheel is part of a cart.")
        _say(rt, "An axle is part of a cart.")
        a = _say(rt, "parts of cart")
        b = _say(rt, "what has a wheel as a part")
        yes = ("wheel" in a.lower() and "axle" in a.lower()) and ("cart" in b.lower())
        samples = [a, b]
        rt.store.close()
    return {
        "capability": "parts_of_wholes",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_list_kinds() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "list.sqlite")
        _say(rt, "A dog is an animal.")
        _say(rt, "A cat is an animal.")
        _say(rt, "A mammal is an animal.")
        _say(rt, "A warg is a mammal.")
        a = _say(rt, "list kinds of animal")
        yes = all(x in a.lower() for x in ("dog", "cat", "mammal", "warg"))
        samples = [a]
        rt.store.close()
    return {
        "capability": "list_kinds_isa",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_same_as() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "same.sqlite")
        _say(rt, "A brin is a container.")
        _say(rt, "A brin is the same as a glorp.")
        a = _say(rt, "Is brin the same as glorp?")
        _say(rt, "A brin is different from a zindle.")
        b = _say(rt, "Is brin the same as zindle?")
        # synonym should surface IS_A via describe
        c = _say(rt, "tell me about glorp")
        yes = (
            a.lower().startswith("yes")
            and b.lower().startswith("no")
            and ("container" in c.lower() or "IS_A" in c)
        )
        samples = [a, b, c]
        rt.store.close()
    return {
        "capability": "same_as_different_from",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_music_and_part_of() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "mp.sqlite")
        _say(rt, "A wheel is part of a cart.")
        part = _say(rt, "What is a wheel part of?")
        _say(rt, "A march is fast.")
        music = rt.handle_interaction("compose a song for march")["response"]
        yes = (
            "cart" in part.lower()
            and any(a.get("kind") == "music" for a in (music.get("proposed_actions") or []))
            and "128" in (music.get("text") or "")
        )
        samples = [part, music.get("text"), music.get("proposed_actions")]
        rt.store.close()
    return {
        "capability": "music_and_part_of",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_open_multi_skill() -> dict:
    """Harder proxy toward general local cognition (still not ChatGPT-parity claim)."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "open.sqlite")
        checks = {}
        checks["greet"] = "Hello" in _say(rt, "helo")
        _say(rt, "Rain causes puddles.")
        checks["cause"] = "puddle" in _say(rt, "What does rain cause?").lower()
        checks["if_then"] = "puddle" in _say(rt, "If rain happens?").lower()
        checks["why"] = "rain" in _say(rt, "Why are puddles?").lower()
        _say(rt, "A kettle is a vessel.")
        _say(rt, "A vessel is used for holding liquid.")
        checks["inherit"] = "liquid" in _say(rt, "What is a kettle used for?").lower()
        _say(rt, "I have a fox named Nyx.")
        _say(rt, "Actually, Nyx is my friend's fox.")
        checks["revise"] = "friend" in _say(rt, "Whose fox is Nyx?").lower()
        _say(rt, "when v is 0, y is 0")
        _say(rt, "when v is 1, y is 2")
        _say(rt, "when v is 2, y is 4")
        checks["numeric"] = "20" in _say(rt, "what is y when v is 10").replace(" ", "")
        _say(rt, "y is twice v")
        checks["twice"] = "20" in _say(rt, "what is y when v is 10").replace(" ", "")
        _say(rt, "y is 5 more than v")
        checks["nl_affine"] = "15" in _say(rt, "what is y when v is 10").replace(" ", "")
        checks["inverse"] = "10" in _say(rt, "what is v when y is 15").replace(" ", "")
        _say(rt, "y is half of v")
        checks["half"] = "5" in _say(rt, "what is y when v is 10").replace(" ", "").split("(")[0]
        checks["research"] = "cognon" in _say(rt, "look up what is a cognon").lower()
        checks["unknown"] = (
            "do not" in _say(rt, "What is a zzzyx?").lower()
            or "not" in _say(rt, "What is a zzzyx?").lower()
        )
        _say(rt, "P is inside Q.")
        _say(rt, "Q is inside R.")
        checks["reason"] = _say(rt, "Is P inside R?").lower().startswith("yes")
        checks["compare"] = "shared=" in _say(rt, "compare kettle and vessel")
        _say(rt, "A brin is the same as a glorp.")
        checks["same"] = _say(rt, "Is brin the same as glorp?").lower().startswith("yes")
        checks["inventory"] = "concepts" in _say(rt, "how many concepts").lower()
        checks["please"] = "kettle" in _say(rt, "please tell me about kettle").lower()
        checks["science"] = "competing" in _say(rt, "Why does a flicker appear? How would we know?").lower()
        _say(rt, "A plum is purple.")
        _say(rt, "A plum is a fruit.")
        _say(rt, "A fruit is sweet.")
        checks["prop"] = _say(rt, "Is plum sweet?").lower().startswith("yes")
        _say(rt, "A fire requires oxygen.")
        checks["requires"] = "oxygen" in _say(rt, "What does fire require?").lower()
        yes = all(checks.values())
        samples = checks
        rt.store.close()
    return {
        "capability": "open_multi_skill_cognition",
        "verdict": "YES" if yes else "NO",
        "samples": [samples],
    }


def exam_compare_concepts() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "cmp.sqlite")
        _say(rt, "A brin is a container.")
        _say(rt, "A brin is used for holding tools.")
        _say(rt, "A glorp is a vessel.")
        _say(rt, "A glorp is used for carrying water.")
        a = _say(rt, "compare brin and glorp")
        yes = ("shared=" in a) and ("brin" in a.lower()) and ("glorp" in a.lower()) and (
            "USED_FOR" in a or "holding" in a.lower() or "carrying" in a.lower()
        )
        samples = [a]
        rt.store.close()
    return {
        "capability": "compare_concepts",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_causes_and_research() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "cause.sqlite")
        _say(rt, "Friction causes heat.")
        _say(rt, "Heat causes expansion.")
        a = _say(rt, "What does friction cause?")
        b = _say(rt, "What causes heat?")
        c = _say(rt, "look up what is a cognon")
        yes = (
            "heat" in a.lower()
            and "expansion" in a.lower()  # transitive
            and "friction" in b.lower()
            and ("cognon" in c.lower() and "predictive" in c.lower())
        )
        samples = [a, b, c]
        rt.store.close()
    return {
        "capability": "causes_and_research",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_general_dialogue() -> dict:
    """Multi-skill session: greet, teach, inherit, correct, numeric, unknown honesty, recall."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "gen.sqlite")
        g = _say(rt, "helllo")
        _say(rt, "A tool is used for fixing.")
        _say(rt, "A hammer is a tool.")
        inherit = _say(rt, "What is a hammer used for?")
        _say(rt, "I have a cat named Moro.")
        name = _say(rt, "What is my cat's name?")
        _say(rt, "Actually, Moro is my friend's cat.")
        owner = _say(rt, "Whose cat is Moro?")
        _say(rt, "when v is 0, y is 2")
        _say(rt, "when v is 1, y is 5")
        _say(rt, "when v is 2, y is 8")
        pred = _say(rt, "what is y when v is 10")
        unknown = _say(rt, "What is a quuxbaz?")
        recent = _say(rt, "what did I just teach you")
        yes = (
            "Hello" in g
            and ("fix" in inherit.lower())
            and ("Moro" in name)
            and ("friend" in owner.lower())
            and ("32" in pred.replace(" ", ""))
            and ("do not" in unknown.lower() or "missing" in unknown.lower() or "not" in unknown.lower())
            and ("—" in recent or "relation" in recent.lower() or "USED_FOR" in recent or "OWNED_BY" in recent or "IS_A" in recent)
        )
        samples = [g, inherit, name, owner, pred, unknown, recent]
        rt.store.close()
    return {
        "capability": "general_dialogue_session",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_object_frame_perception() -> dict:
    """Teach unfamiliar object from a numerical frame; recognize translation of same shape."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "obj.sqlite")

        def stamp(shape, origin, value=1):
            frame = [[0] * 16 for _ in range(16)]
            ox, oy = origin
            for dx, dy in shape:
                frame[oy + dy][ox + dx] = value
            return frame

        L = ((0, 0), (0, 1), (1, 1))
        other = ((0, 0), (1, 0), (2, 0))
        t1 = rt.teach_object("lorn", stamp(L, (2, 2)))
        t2 = rt.handle_vision_event(
            {"kind": "frame_objects", "frame": stamp(L, (2, 2)), "teach_label": "lorn"}
        )
        hit = rt.recognize_object(stamp(L, (9, 4)))  # translated
        miss = rt.recognize_object(stamp(other, (3, 3)))
        live = rt.handle_vision_event({"kind": "frame_objects", "frame": stamp(L, (5, 7))})
        yes = (
            t1.get("status") == "taught"
            and hit.get("label") == "lorn"
            and miss.get("label") is None
            and "lorn" in (t2["response"]["text"] or "").lower()
            and (
                live["event"]["payload"].get("label") == "lorn"
                or "lorn" in (live["response"]["text"] or "").lower()
            )
        )
        samples = [t1, hit, miss, t2["response"]["text"], live["response"]["text"]]
        rt.store.close()
    return {
        "capability": "perception_object_from_frame",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_entity_property_honesty() -> dict:
    e = measure_entity_property(seed=7)
    yes = bool(e.get("unresolved_when_unknown")) and (e.get("E3_charge_known") is False)
    return {
        "capability": "entity_property_no_invention",
        "verdict": "YES" if yes else "NO",
        "samples": [e.get("unresolved_when_unknown"), e.get("E3_charge_known"), e.get("E3_mass")],
    }


def exam_visual_occupancy() -> dict:
    r = run_section_13_visual()
    yes = bool(r.get("passed")) and float(r.get("pixel_occupancy_acc") or 0) >= 0.99
    return {
        "capability": "perception_visual_occupancy",
        "verdict": "YES" if yes else "NO",
        "samples": [r],
    }


def exam_gesture_perception() -> dict:
    """Teach an unfamiliar gesture from feature sequences; recognize + reject distractor."""

    def seq(amp: float) -> list:
        return [[amp * ((i % 4) - 1.5), 0.1 * i, 0.5] for i in range(12)]

    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "gesture.sqlite")
        distractor = [[0.0, 0.0, 0.5]] * 12
        rt.teach_gesture("zorble", seq(1.0), positive=True)
        rt.teach_gesture("zorble", seq(0.9), positive=True)
        rt.teach_gesture("zorble", distractor, positive=False)
        hit = rt.recognize_gesture(seq(1.05))
        miss = rt.recognize_gesture(distractor)
        taught = rt.handle_vision_event(
            {
                "kind": "gesture_features",
                "features": seq(1.1),
                "teach_label": "zorble",
                "positive": True,
            }
        )
        recog = rt.handle_vision_event({"kind": "gesture_features", "features": seq(1.02)})
        yes = (
            hit["recognition"]["status"] == "recognized"
            and hit["recognition"]["label"] == "zorble"
            and miss["recognition"].get("label") is None
            and "zorble" in (taught["response"]["text"] or "").lower()
            and (
                (recog["response"]["text"] or "").lower().find("zorble") >= 0
                or (recog["event"]["payload"].get("label") == "zorble")
                or (recog["event"]["payload"].get("recognition") or {}).get("label") == "zorble"
            )
        )
        path = rt.store.path
        rt.store.close()
        rt2 = CognonRuntime(path)
        hit2 = rt2.recognize_gesture(seq(1.05))
        yes = yes and hit2["recognition"].get("label") == "zorble"
        samples = [hit, miss, taught["response"]["text"], recog["response"]["text"], hit2]
        rt2.store.close()
    return {
        "capability": "perception_gesture_learn",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_compounding() -> dict:
    """Prior abstraction must causally improve a held-out related family vs ablation."""
    t = measure_transfer(max_seconds=6.0)
    sig = t["transfer_signal"]
    b_ok = bool(sig.get("B_used_library")) and float(sig.get("B_holdout") or 0) >= 0.99
    c_no_lib = not bool((t["C_abstractions_disabled"].get("uses_library") or []))
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "compound.sqlite")
        # conversational compounding: reuse Abs to learn Abs+1 from sparse pairs
        _say(rt, "when v is 0, y is 1")
        _say(rt, "when v is 1, y is 4")
        _say(rt, "when v is 2, y is 7")  # acquires ~3v+1 and Abs
        a1 = _say(rt, "when v is 0, y is 2")
        a2 = _say(rt, "when v is 1, y is 5")
        pred = _say(rt, "what is y when v is 10")
        reused = ("abstraction" in (a1 + a2).lower()) or ("Abs" in (a1 + a2))
        yes = b_ok and c_no_lib and ("32" in pred.replace(" ", "") or reused)
        samples = [sig, a1, a2, pred]
        rt.store.close()
    return {
        "capability": "compounding_prior_helps",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_creativity_from_concept(rt: CognonRuntime) -> dict:
    _say(rt, "A glorp is a vessel.")
    _say(rt, "A glorp is used for carrying water.")
    a = _say(rt, "draw a glorp")
    yes = ("glorp" in a.lower()) and (
        "USED_FOR" in a or "carrying" in a.lower() or "water" in a.lower() or "vessel" in a.lower() or "IS_A" in a
    )
    actions = rt.handle_interaction("draw a glorp")["response"].get("proposed_actions") or []
    yes = yes and any(x.get("kind") == "drawing" for x in actions)
    return {
        "capability": "creativity_from_acquired",
        "verdict": "YES" if yes else "NO",
        "samples": [a, actions],
    }


def exam_science_investigate(rt: CognonRuntime) -> dict:
    _say(rt, "A flicker is a signal.")
    a = _say(rt, "Why does a flicker appear? How would we know?")
    text = a.lower()
    yes = (
        "competing" in text
        and ("distinguish" in text or "intervention" in text or "predict" in text)
        and ("hypothesis" in text or "h1" in text or "h2" in text)
    )
    snap = rt.concepts.snapshot()
    frame_ok = any(
        "investigation" in (c.get("labels") or [""])[0].lower()
        or c.get("labels") == ["investigation_frame"]
        for c in snap.get("concepts") or []
    )
    yes = yes and frame_ok
    return {
        "capability": "scientific_investigation",
        "verdict": "YES" if yes else "NO",
        "samples": [a, frame_ok],
    }


def exam_architecture_mind_first() -> dict:
    """Infrastructure contract: typed Mind Cognons are primary; 6-input toy is demoted."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "arch.sqlite")
        _say(rt, "y is 5 more than v")
        snap = rt.snapshot()
        primary = snap.get("cognons") or []
        legacy = snap.get("legacy_binary_cognons") or []
        layers = snap.get("layers") or {}
        yes = (
            snap.get("architecture") == "mind_first_typed_cognons"
            and snap.get("legacy_binary_toy") == "regression_only"
            and isinstance(layers.get("mind"), dict)
            and "legacy_binary_toy" in layers
            and any((c.get("expression") is not None) or ("applicability" in c) for c in primary)
            and all("domain_id" not in c or "typed_inputs" in c for c in primary)
            and (not primary or primary[0].get("id", "").startswith("G") or "typed_inputs" in primary[0])
        )
        # After NL affine install, at least one mind Cognon must exist
        yes = yes and len(primary) >= 1
        samples = {
            "architecture": snap.get("architecture"),
            "primary_n": len(primary),
            "legacy_n": len(legacy),
            "layers_keys": list(layers.keys()),
            "first_id": (primary[0].get("id") if primary else None),
        }
        rt.store.close()
    return {
        "capability": "architecture_mind_first",
        "verdict": "YES" if yes else "NO",
        "samples": [samples],
    }


def exam_multi_hop_inherit_and_cause() -> dict:
    """Broader local cognition: inherit use + transitive cause in one session."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "hop.sqlite")
        _say(rt, "A stylus is a tool.")
        _say(rt, "A tool is used for marking.")
        a = _say(rt, "What is a stylus used for?")
        _say(rt, "Spark causes flame.")
        _say(rt, "Flame causes ash.")
        b = _say(rt, "What does spark cause?")
        c = _say(rt, "What causes ash?")
        yes = (
            "mark" in a.lower()
            and "flame" in b.lower()
            and "ash" in b.lower()
            and "flame" in c.lower()
        )
        samples = [a, b, c]
        rt.store.close()
    return {
        "capability": "multi_hop_inherit_and_cause",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_negation_is_not_a() -> dict:
    """Teach 'X is not a Y' and refuse false IS_A; keep positive IS_A intact."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "neg.sqlite")
        _say(rt, "A brin is a container.")
        _say(rt, "A brin is not a mammal.")
        a = _say(rt, "Is brin a mammal?")
        b = _say(rt, "Is brin a container?")
        yes = a.lower().startswith("no") and b.lower().startswith("yes")
        samples = [a, b]
        rt.store.close()
    return {
        "capability": "negation_is_not_a",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_property_query_and_inherit() -> dict:
    """Direct HAS_PROPERTY query plus inheritance along IS_A."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "prop.sqlite")
        _say(rt, "A plum is purple.")
        a = _say(rt, "Is plum purple?")
        _say(rt, "A plum is a fruit.")
        _say(rt, "A fruit is sweet.")
        b = _say(rt, "Is plum sweet?")
        c = _say(rt, "what is plum like")
        yes = (
            a.lower().startswith("yes")
            and b.lower().startswith("yes")
            and "purple" in c.lower()
            and "sweet" in c.lower()
        )
        samples = [a, b, c]
        rt.store.close()
    return {
        "capability": "property_query_and_inherit",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_numeric_half_and_inverse() -> dict:
    """Half-of affine plus inverse solve for input given output."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "half.sqlite")
        _say(rt, "y is half of v")
        a = _say(rt, "what is y when v is 10")
        _say(rt, "y is 5 more than v")
        b = _say(rt, "what is y when v is 10")
        c = _say(rt, "what is v when y is 15")
        d = _say(rt, "find v when y is 15")
        yes = (
            "5" in a.replace(" ", "").split("(")[0]
            and "15" in b.replace(" ", "")
            and "10" in c.replace(" ", "")
            and "10" in d.replace(" ", "")
        )
        samples = [a, b, c, d]
        rt.store.close()
    return {
        "capability": "numeric_half_and_inverse",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_requires_relation() -> dict:
    """REQUIRES teach/query with IS_A inheritance."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "req.sqlite")
        _say(rt, "A fire requires oxygen.")
        a = _say(rt, "What does fire require?")
        _say(rt, "A campfire is a fire.")
        b = _say(rt, "What does campfire require?")
        yes = "oxygen" in a.lower() and "oxygen" in b.lower()
        samples = [a, b]
        rt.store.close()
    return {
        "capability": "requires_relation",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_enables_and_before() -> dict:
    """ENABLES inheritance + transitive BEFORE ordering."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "enb.sqlite")
        _say(rt, "Practice enables skill.")
        a = _say(rt, "What does practice enable?")
        _say(rt, "Drill is a practice.")
        b = _say(rt, "What does drill enable?")
        _say(rt, "Dawn happens before noon.")
        _say(rt, "Noon happens before dusk.")
        c = _say(rt, "Does dawn happen before dusk?")
        d = _say(rt, "Does dusk happen before dawn?")
        yes = (
            "skill" in a.lower()
            and "skill" in b.lower()
            and c.lower().startswith("yes")
            and d.lower().startswith("no")
        )
        samples = [a, b, c, d]
        rt.store.close()
    return {
        "capability": "enables_and_before",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_ability_can_inherit() -> dict:
    """CAN abilities with IS_A inheritance."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "can.sqlite")
        _say(rt, "A bird can fly.")
        a = _say(rt, "Can a bird fly?")
        _say(rt, "A kestrel is a bird.")
        b = _say(rt, "Can a kestrel fly?")
        c = _say(rt, "What can kestrel do?")
        yes = (
            a.lower().startswith("yes")
            and b.lower().startswith("yes")
            and "fly" in c.lower()
        )
        samples = [a, b, c]
        rt.store.close()
    return {
        "capability": "ability_can_inherit",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_memory_persists_reopen() -> dict:
    """Teach on disk, close runtime, reopen same DB — knowledge must survive."""
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "persist.sqlite"
        rt = CognonRuntime(db)
        _say(rt, "A lantern is a lamp.")
        _say(rt, "A lamp is used for lighting.")
        _say(rt, "A lantern is bright.")
        rt.store.close()
        rt2 = CognonRuntime(db)
        a = _say(rt2, "What is a lantern used for?")
        b = _say(rt2, "Is lantern bright?")
        c = _say(rt2, "Is lantern a lamp?")
        yes = (
            "light" in a.lower()
            and b.lower().startswith("yes")
            and c.lower().startswith("yes")
        )
        samples = [a, b, c]
        rt2.store.close()
    return {
        "capability": "memory_persists_reopen",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def exam_percent_and_after() -> dict:
    """Percent-of affine + AFTER as inverse of BEFORE."""
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "pct.sqlite")
        _say(rt, "y is 25 percent of v")
        a = _say(rt, "what is y when v is 40")
        _say(rt, "Seed happens before sprout.")
        _say(rt, "Sprout happens before bloom.")
        b = _say(rt, "Does bloom happen after seed?")
        c = _say(rt, "Does seed happen after bloom?")
        yes = (
            "10" in a.replace(" ", "")
            and b.lower().startswith("yes")
            and c.lower().startswith("no")
        )
        samples = [a, b, c]
        rt.store.close()
    return {
        "capability": "percent_and_after",
        "verdict": "YES" if yes else "NO",
        "samples": samples,
    }


def run_exam() -> dict:
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "exam.sqlite")
        results = [
            exam_architecture_mind_first(),
            exam_language(rt),
            exam_learning(rt),
            exam_reasoning(rt),
            exam_numeric_conversation(rt),
            exam_abstraction_transfer(),
            exam_creativity_from_concept(rt),
            exam_science_investigate(rt),
            exam_compounding(),
            exam_gesture_perception(),
            exam_object_frame_perception(),
            exam_visual_occupancy(),
            exam_entity_property_honesty(),
            exam_general_dialogue(),
            exam_causes_and_research(),
            exam_compare_concepts(),
            exam_perception_to_creativity_compound(),
            exam_music_and_part_of(),
            exam_same_as(),
            exam_list_kinds(),
            exam_parts_of(),
            exam_multi_hop_inherit_and_cause(),
            exam_negation_is_not_a(),
            exam_property_query_and_inherit(),
            exam_numeric_half_and_inverse(),
            exam_requires_relation(),
            exam_enables_and_before(),
            exam_ability_can_inherit(),
            exam_memory_persists_reopen(),
            exam_percent_and_after(),
            exam_open_multi_skill(),
        ]
        rt.store.close()
    all_yes = all(r["verdict"] == "YES" for r in results)
    return {
        "all_yes": all_yes,
        "results": results,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "yes_count": sum(1 for r in results if r["verdict"] == "YES"),
        "no_count": sum(1 for r in results if r["verdict"] != "YES"),
    }


if __name__ == "__main__":
    print(json.dumps(run_exam(), indent=2, default=str))
