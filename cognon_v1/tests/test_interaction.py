"""Mission 3: ordinary teach / query / correct / restart journeys."""

from __future__ import annotations

import tempfile
from pathlib import Path

from cognon_v1.core.runtime import CognonRuntime


def test_teach_query_correct_restart_unfamiliar_names():
    """Equivalent to the Kito journey with held-out names."""
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "interact.sqlite"
        rt = CognonRuntime(db)

        t1 = rt.handle_interaction("I have a ferret named Zorpax.")
        assert "Zorpax" in t1["response"]["text"]
        assert t1["response"]["referenced_concepts"]

        t2 = rt.handle_interaction("What is my ferret's name?")
        assert "Zorpax" in t2["response"]["text"]

        t3 = rt.handle_interaction("Actually, Zorpax is my friend's ferret.")
        assert "friend" in t3["response"]["text"].lower()

        t4 = rt.handle_interaction("Whose ferret is Zorpax?")
        assert "friend" in t4["response"]["text"].lower()

        # Persist and reopen
        path = rt.store.path
        rt.store.close()
        rt2 = CognonRuntime(path)
        t5 = rt2.handle_interaction("Whose ferret is Zorpax?")
        assert "friend" in t5["response"]["text"].lower()
        snap = rt2.concepts.snapshot()
        assert any("Zorpax" in c["labels"] for c in snap["concepts"])
        owns = [r for r in snap["relations"] if r["type"] == "OWNED_BY" and r["active"]]
        assert any(r["object_value"] == "friend" for r in owns)
        rt2.store.close()


def test_used_for_flarn_style():
    with tempfile.TemporaryDirectory() as td:
        db = Path(td) / "flarn.sqlite"
        rt = CognonRuntime(db)
        rt.handle_interaction("This is called a flarn.")
        rt.handle_interaction("A flarn is used to draw.")
        ans = rt.handle_interaction("What is a flarn used for?")
        assert "draw" in ans["response"]["text"].lower()
        rt.store.close()


def test_containment_transitivity():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "box.sqlite")
        rt.handle_interaction("A is inside B.")
        rt.handle_interaction("B is inside C.")
        ans = rt.handle_interaction("Is A inside C?")
        assert "yes" in ans["response"]["text"].lower()
        rt.store.close()


def test_hello_and_memory_summary():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "hi.sqlite")
        hi = rt.handle_interaction("Hello")
        assert "consciousness" in hi["response"]["text"].lower() or "Hello" in hi["response"]["text"]
        rt.handle_interaction("I have a cat named Mib.")
        mem = rt.handle_interaction("What do you remember?")
        assert "concept" in mem["response"]["text"].lower()
        rt.store.close()


def test_helllo_typo_greeting():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "typo.sqlite")
        r = rt.handle_interaction("helllo")
        assert "Hello" in r["response"]["text"]
        assert r["response"].get("uncertainty") != "unparsed_statement"
        rt.store.close()


def test_is_a_and_what_is():
    with tempfile.TemporaryDirectory() as td:
        rt = CognonRuntime(Path(td) / "isa.sqlite")
        rt.handle_interaction("A glorp is a tool.")
        ans = rt.handle_interaction("What is a glorp?")
        assert "tool" in ans["response"]["text"].lower() or "IS_A" in ans["response"]["text"]
        rt.store.close()
