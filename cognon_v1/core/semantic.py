"""General subject–relation–object extraction for ordinary English.

Supplied parser infrastructure — not Genesis intelligence.
Stores into ConceptStore; Mind used when numeric structure is present.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from .expr_search import numeric


@dataclass
class SemanticOp:
    kind: str  # teach | query | correct | greet | meta | clarify
    relation: str | None = None
    subject: str | None = None
    obj: str | None = None
    extra: dict | None = None


def _clean(s: str) -> str:
    s = re.sub(r"\s+", " ", s.strip().rstrip(".!?"))
    s = re.sub(r"^(?:a|an|the)\s+", "", s, flags=re.I)
    return s


def _exact_number(value: Any) -> str:
    """Bound numeric input before storing an exact, JSON-safe representation."""
    return str(numeric(value))

def parse_semantic(text: str) -> SemanticOp:
    raw = text.strip()
    # polite / filler prefixes (do not change meaning)
    raw = re.sub(
        r"^(?:please\s+|can you\s+|could you\s+|would you\s+|hey[, ]+|ok[, ]+|okay[, ]+)",
        "",
        raw,
        flags=re.I,
    ).strip()
    lower = re.sub(r"\s+", " ", raw.lower())

    m = re.fullmatch(r"(?:read|research|look up)\s+(https?://\S+)", raw, re.I)
    if m:
        return SemanticOp("query", "RESEARCH", m.group(1), None)

    # greetings
    s = lower.rstrip("!.?")
    if s in {"hello", "hi", "hey", "howdy", "yo", "sup", "helo", "helllo"} or re.fullmatch(
        r"h+e+l+o+|hi+|hey+", s
    ) or re.match(r"^(hi|hey|hello|helo|helllo)\b", s):
        return SemanticOp("greet")

    if lower.startswith("actually") or lower.startswith("correction:"):
        return SemanticOp("correct", extra={"text": re.sub(r"^(actually[, ]+|correction:\s*)", "", raw, flags=re.I)})

    # Explicit right/wrong supervision — used after a prediction or answer.
    if re.fullmatch(
        r"(?:correct|right|yes(?: that's right)?|that's right|that is right|confirmed|good)",
        lower.rstrip(".!"),
    ):
        return SemanticOp("feedback", relation="CONFIRM")
    if re.fullmatch(
        r"(?:wrong|incorrect|nope|that's wrong|that is wrong|false|no that'?s? wrong|nope that'?s? wrong)",
        lower.rstrip(".!"),
    ):
        return SemanticOp("feedback", relation="REJECT")
    m = re.match(
        r"^(?:wrong|incorrect)\b[,:]?\s*(?:it's|it is|the (?:answer|value) is)?\s*(.+)$",
        raw,
        re.I,
    )
    if m:
        remnant = m.group(1).strip()
        if remnant and remnant.lower().rstrip(".!") not in {
            "that is wrong", "that's wrong", "it is wrong", "it's wrong",
        }:
            return SemanticOp("correct", extra={"text": remnant})

    # Typed, anchored question/negation productions run before permissive
    # assertion patterns. Negating membership is not asserting non-identity.
    for phrase, relation in (
        (r"(?:inside|within|in)", "LOCATED_IN"),
        (r"part of", "PART_OF"), (r"the same as", "SAME_AS"),
        (r"different from", "DIFFERENT_FROM"), (r"(?:a|an)", "IS_A"),
    ):
        m = re.fullmatch(r"is\s+(.+?)\s+" + phrase + r"\s+(.+?)[?.!]*", raw, re.I)
        if m:
            return SemanticOp("query", relation, _clean(m.group(1)), _clean(m.group(2)))
        m = re.fullmatch(r"(.+?)\s+is not\s+" + phrase + r"\s+(.+?)[.!]*", raw, re.I)
        if m:
            return SemanticOp("teach", relation, _clean(m.group(1)), _clean(m.group(2)),
                              {"negated": True})
    m = re.fullmatch(r"where\s+is\s+(.+?)[?.!]*", raw, re.I)
    if m:
        return SemanticOp("query", "LOCATED_IN", _clean(m.group(1)))
    m = re.fullmatch(r"(.+?)\s+(?:cannot|can't|can not)\s+(.+?)[.!]*", raw, re.I)
    if m:
        return SemanticOp("teach", "CAN", _clean(m.group(1)), _clean(m.group(2)),
                          {"negated": True})
    m = re.fullmatch(r"(.+?)\s+(?:does not have|doesn't have|is not)\s+(.+?)[.!]*", raw, re.I)
    if m:
        return SemanticOp("teach", "HAS_PROPERTY", _clean(m.group(1)), _clean(m.group(2)),
                          {"negated": True})

    # strip leading "remember that" before other parses
    m = re.match(r"^remember that\s+(.+)$", raw, re.I)
    if m:
        return parse_semantic(m.group(1).strip())

    if re.search(r"\bwhat do you (know|remember)\b", lower) or lower in {"status", "memory"}:
        return SemanticOp("meta", extra={"ask": "memory"})

    if re.search(r"\bwhat did (?:i|you) just (?:teach|say|learn|tell)\b", lower):
        return SemanticOp("meta", extra={"ask": "recent"})

    if re.search(r"\bhow many (?:concepts|relations|cognons)\b", lower) or re.search(
        r"\b(?:list|show)\s+(?:your )?(?:concepts|relations)\b", lower
    ):
        return SemanticOp("meta", extra={"ask": "inventory"})

    # Investigation stance is ONLY for questions — never hijack "X means …"
    # definitions that happen to contain "distinguish" / "investigation".
    if ("?" in raw or lower.startswith(("how ", "why ", "what evidence", "what experiment"))) and (
        re.search(
            r"\b(?:how (?:do|would|can) (?:we|you) know|what (?:evidence|experiment)|distinguish|investigation)\b",
            lower,
        )
        or re.search(r"\bwhy\b.+\bhow would we know\b", lower)
    ):
        return SemanticOp("query", "INVESTIGATE", None, None, {"text": raw})

    if re.search(r"\bwho are you\b|\bwhat are you\b", lower):
        return SemanticOp("meta", extra={"ask": "identity"})

    # Conversational takes — resolve to last focus / current topic, not "whats".
    if re.search(
        r"\b(?:what(?:'s|s)? your take|what do you think|your (?:take|opinion|view)|how do you (?:see|read) (?:it|that|this))\b",
        lower,
    ):
        return SemanticOp("meta", extra={"ask": "take", "raw": raw})

    # Open mind queries — fire activation, not teach/ask templates.
    # Leave specialized forms (color/used-for/part/when) to later parsers.
    m = re.fullmatch(r"(?:what(?:'s| is)|who's|who is)\s+(.+?)[.?!]*", raw, re.I)
    if m:
        focus_raw = m.group(1).strip()
        focus_l = focus_raw.lower()
        steal_block = (
            " when " in focus_l
            or focus_l.startswith(("color ", "colour ", "the color", "the colour"))
            or " used for" in focus_l
            or " part of" in focus_l
            or focus_l.startswith(("the colour", "the color"))
        )
        if focus_raw and not steal_block:
            focus = _clean(focus_raw)
            terms = [t for t in re.findall(r"[A-Za-z][A-Za-z0-9']{1,24}", focus.lower())
                     if t not in {"a", "an", "the", "of", "to", "for", "in", "on"}]
            # Prefer the full multi-word phrase as subject so "critical thinking"
            # / "free will" activate the acquired concept, not the first token.
            if focus and " " in focus:
                terms = [focus] + [t for t in terms if t.casefold() != focus.casefold()]
            return SemanticOp("think", subject=focus or (terms[0] if terms else focus),
                              extra={"terms": terms or ([focus] if focus else []), "raw": focus})

    # Bare concept token → think/activate
    if re.fullmatch(r"[A-Za-z][A-Za-z0-9']{1,32}", raw):
        w = _clean(raw)
        if w.lower() not in {"hello", "hi", "hey", "yes", "no", "ok", "okay", "correct", "status", "memory"}:
            return SemanticOp("think", subject=w, extra={"terms": [w], "raw": w})

    # Dictionary sense: "dog means a domesticated canine"
    m = re.match(
        r"^([A-Za-z][A-Za-z0-9_' -]{0,40})\s+means\s+(.+)$",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "MEANS", _clean(m.group(1)), m.group(2).strip().rstrip("."))

    m = re.search(
        r"\bwhat does\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9_' -]{0,40})\s+mean\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "MEANS", _clean(m.group(1)).rstrip("?"), None)

    if re.search(r"\bwho am i\b|\bwhat am i\b|\bwho is (?:the )?user\b|\bwho(?:'s| is) talking\b", lower):
        return SemanticOp("meta", extra={"ask": "user_identity"})

    # Speaker identity assertions from the human partner.
    _IDENTITY_KINDS = {
        "human", "person", "founder", "engineer", "teacher", "student",
        "doctor", "artist", "writer", "musician", "friend", "partner",
        "mind", "substrate", "assistant", "system",
    }
    m = re.fullmatch(r"i am\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9_' -]{0,40})", raw, re.I)
    if m:
        obj = _clean(m.group(1))
        if obj.casefold() in _IDENTITY_KINDS:
            return SemanticOp("teach", "IS_A", "user", obj)
        return SemanticOp("teach", "HAS_PROPERTY", "user", obj, {"facet": "name"})

    m = re.fullmatch(r"you are\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9_' -]{0,40})", raw, re.I)
    if m:
        obj = _clean(m.group(1))
        if obj.casefold() in _IDENTITY_KINDS:
            return SemanticOp("teach", "IS_A", "you", obj)
        return SemanticOp("teach", "HAS_PROPERTY", "you", obj, {"facet": "name"})

    # draw / create request
    m = re.search(r"\b(?:draw|sketch)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("teach", "CREATE_DRAW", _clean(m.group(1)), None)

    m = re.fullmatch(r"(?:compose|play|make)\s+(?:a |an |the )?(?:song|tune|melody)(?:\s+(?:for |about |called )?([A-Za-z0-9_' -]+))?[.!?]*", raw, re.I)
    if m:
        return SemanticOp("teach", "CREATE_MUSIC", _clean(m.group(1) or "simple melody"), None)

    m = re.search(r"\b(?:create|make)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "music" not in lower and "song" not in lower:
        return SemanticOp("teach", "CREATE_DRAW", _clean(m.group(1)), None)

    # part of
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+is part of\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "PART_OF", _clean(m.group(1)), _clean(m.group(2)))

    m = re.search(r"\b(?:what is|what's)\s+([A-Za-z0-9_' -]+)\s+part of\b", raw, re.I)
    if m:
        return SemanticOp("query", "PART_OF", _clean(m.group(1)).rstrip("?"), None)

    m = re.search(r"\bwhat (?:has|contains)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\s+as a part\b", raw, re.I)
    if m:
        return SemanticOp("query", "HAS_PART", _clean(m.group(1)).rstrip("?"), None)
    m = re.search(r"\b(?:what are the parts of|parts of)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("query", "PARTS_OF", _clean(m.group(1)).rstrip("?"), None)
    # ownership patterns
    m = re.search(
        r"\b(?:i have|i own)\s+(?:a|an|my)?\s*([a-z][a-z\s]{0,40}?)\s+named\s+([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("teach", "OWNED_BY", _clean(m.group(2)), "user", {"kind": _clean(m.group(1))})

    m = re.search(
        r"\bmy\s+([a-z][a-z\s]{0,40}?)\s+(?:is named|is called|'s name is)\s+([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("teach", "OWNED_BY", _clean(m.group(2)), "user", {"kind": _clean(m.group(1))})

    m = re.search(
        r"\b([A-Za-z0-9_' -]+)\s+is\s+my\s+(?:friend'?s|friends)\s+([a-z][a-z\s]{0,40})\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp(
            "teach",
            "OWNED_BY",
            _clean(m.group(1)),
            "friend",
            {"kind": _clean(m.group(2)), "replace": True},
        )

    m = re.search(r"\b(?:what is|what's)\s+my\s+([a-z][a-z\s]{0,40}?)(?:'s)?\s*name\b", raw, re.I)
    if m:
        return SemanticOp("query", "NAMED", None, None, {"kind": _clean(m.group(1)), "owner": "user"})

    m = re.search(r"\bwhose\s+([a-z]+)\s+is\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("query", "OWNED_BY", _clean(m.group(2)).rstrip("?"), None, {"kind": _clean(m.group(1))})

    # used for — queries before teaches so paraphrases are not stored as false teaches
    m = re.search(
        r"\b(?:what is|what's|tell me what|what)\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9_']{0,40})"
        r"(?:\s+is)?\s+(?:used for|used to do|used to)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "USED_FOR", _clean(m.group(1)).rstrip("?"), None)
    m = re.search(r"\bwhat is (?:a |an )?([A-Za-z0-9_' -]+) used for\b", raw, re.I)
    if m:
        return SemanticOp("query", "USED_FOR", _clean(m.group(1)).rstrip("?"), None)

    m = re.search(
        r"\b(?:a |an )?([A-Za-z][A-Za-z0-9_' -]{0,40})\s+is used (?:to|for)\s+([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        sub = _clean(m.group(1))
        if sub.lower().split()[0] not in {"what", "which", "tell", "please", "how"}:
            return SemanticOp("teach", "USED_FOR", sub, _clean(m.group(2)))

    # requires / needs
    m = re.search(
        r"\b(?:a |an |the )?([A-Za-z0-9_' -]+)\s+(?:requires|needs)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "REQUIRES", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(
        r"\bwhat (?:does|do)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\s+(?:require|need)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "REQUIRES", _clean(m.group(1)).rstrip("?"), None)

    # enables
    m = re.search(
        r"\b(?:a |an |the )?([A-Za-z0-9_' -]+)\s+enables\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "ENABLES", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(
        r"\bwhat (?:does|do)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\s+enable\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "ENABLES", _clean(m.group(1)).rstrip("?"), None)

    # temporal BEFORE: X happens before Y / X before Y
    m = re.search(
        r"\b([A-Za-z][A-Za-z0-9_']{0,40})\s+(?:happens|comes)\s+before\s+([A-Za-z][A-Za-z0-9_']{0,40})\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "BEFORE", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(
        r"\b([A-Za-z][A-Za-z0-9_']{0,40})\s+before\s+([A-Za-z][A-Za-z0-9_']{0,40})\b",
        raw,
        re.I,
    )
    if m and "?" not in raw and m.group(1).lower() not in {"is", "does", "do", "what", "which"}:
        return SemanticOp("teach", "BEFORE", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(
        r"\b(?:does|do)\s+([A-Za-z][A-Za-z0-9_']{0,40})\s+(?:happen|come)\s+before\s+([A-Za-z][A-Za-z0-9_']{0,40})\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp(
            "query",
            "BEFORE",
            _clean(m.group(1)).rstrip("?"),
            _clean(m.group(2)).rstrip("?"),
        )
    m = re.search(
        r"\bis\s+([A-Za-z][A-Za-z0-9_']{0,40})\s+before\s+([A-Za-z][A-Za-z0-9_']{0,40})\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp(
            "query",
            "BEFORE",
            _clean(m.group(1)).rstrip("?"),
            _clean(m.group(2)).rstrip("?"),
        )
    # AFTER as inverse BEFORE query
    m = re.search(
        r"\b(?:does|do)\s+([A-Za-z][A-Za-z0-9_']{0,40})\s+(?:happen|come)\s+after\s+([A-Za-z][A-Za-z0-9_']{0,40})\b",
        raw,
        re.I,
    )
    if m:
        # A after B ⇔ B before A
        return SemanticOp(
            "query",
            "BEFORE",
            _clean(m.group(2)).rstrip("?"),
            _clean(m.group(1)).rstrip("?"),
        )
    m = re.search(
        r"\b([A-Za-z][A-Za-z0-9_']{0,40})\s+(?:happens|comes)\s+after\s+([A-Za-z][A-Za-z0-9_']{0,40})\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "BEFORE", _clean(m.group(2)), _clean(m.group(1)))

    # causes (+ produces synonym)
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+(?:causes|produces)\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "CAUSES", _clean(m.group(1)), _clean(m.group(2)))

    m = re.search(r"\bwhat (?:does|do)\s+([A-Za-z0-9_' -]+)\s+cause\b", raw, re.I)
    if m:
        return SemanticOp("query", "CAUSES", _clean(m.group(1)).rstrip("?"), None)

    m = re.search(r"\bwhat causes\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("query", "CAUSED_BY", _clean(m.group(1)).rstrip("?"), None)

    m = re.search(r"\bwhy (?:is|are|does|do)\s+(?:there\s+)?(?:a |an |the )?([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "how would we know" not in lower and "investigate" not in lower:
        return SemanticOp("query", "CAUSED_BY", _clean(m.group(1)).rstrip("?"), None)

    # if X happens / if X then what
    m = re.search(
        r"\bif\s+(?:there is |we (?:get|have) )?(?:a |an |the )?([A-Za-z][A-Za-z0-9_]{0,40})"
        r"(?:\s+(?:happens|occurs))?(?:\s*,?\s*(?:then\s+)?what(?:\s+(?:happens|follows))?)?\??\s*$",
        raw,
        re.I,
    )
    if m and lower.startswith("if "):
        return SemanticOp("query", "CAUSES", _clean(m.group(1)), None)

    # research / look up
    m = re.search(r"\b(?:look up|research|find out about|search for)\s+(.+)$", raw, re.I)
    if m:
        return SemanticOp("query", "RESEARCH", _clean(m.group(1)).rstrip("?."), None)

    # called / named label
    m = re.search(
        r"\b(?:this|that|it|the object)?\s*(?:is called|is named|called)\s+(?:a |an )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m and ("called" in lower or "named" in lower):
        return SemanticOp("teach", "HAS_LABEL", _clean(m.group(1)), _clean(m.group(1)))

    # same as / different from / means
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+is the same as\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "SAME_AS", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+means\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "SAME_AS", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+is different from\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "DIFFERENT_FROM", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+differs from\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "DIFFERENT_FROM", _clean(m.group(1)), _clean(m.group(2)))
    m = re.search(r"\bis\s+([A-Za-z0-9_' -]+)\s+the same as\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("query", "SAME_AS", _clean(m.group(1)).rstrip("?"), _clean(m.group(2)).rstrip("?"))
    # negation: X is not a Y  (before positive IS_A)
    m = re.search(
        r"\b([A-Za-z][A-Za-z0-9_' -]{0,40})\s+is not\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_' -]{0,40})\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "IS_A", _clean(m.group(1)), _clean(m.group(2)),
                          {"negated": True})
    # IS_A: X is a Y / X is an Y
    m = re.search(r"\b([A-Za-z][A-Za-z0-9_' -]{0,40})\s+is\s+(?:a|an)\s+([A-Za-z][A-Za-z0-9_' -]{0,40})\b", raw, re.I)
    if m and "?" not in raw:
        sub, obj = _clean(m.group(1)), _clean(m.group(2))
        if sub.lower() not in {"what", "who", "which", "where"} and obj.lower() not in {"friend", "friends"}:
            return SemanticOp("teach", "IS_A", sub, obj)

    # ability: teach assertions first, then question forms
    # Full ability phrases: "belief can be revised by evidence"
    m = re.search(
        r"\b(?:a |an |the )?([A-Za-z][A-Za-z0-9_' -]{0,40})\s+can\s+(.+?)\s*[.!]?\s*$",
        raw,
        re.I,
    )
    if m and "?" not in raw and not re.match(r"^(?:can|what|who|how)\b", raw, re.I):
        ability = _clean(m.group(2))
        if ability.lower() not in {"do", "be", "have"} and not ability.lower().startswith(("you ", "i ", "we ")):
            return SemanticOp("teach", "CAN", _clean(m.group(1)), ability)
    m = re.search(
        r"\bwhat can\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9_' -]{0,40})\s+do\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "LIST_CAN", _clean(m.group(1)).rstrip("?"), None)
    # Question form only: "can a bird fly?"
    m = re.search(
        r"^\s*can\s+(?:a |an |the )?([A-Za-z][A-Za-z0-9_' -]{0,40})\s+([a-z][a-z0-9_' -]{0,40})\b",
        raw,
        re.I,
    )
    if m:
        ability = _clean(m.group(2)).rstrip("?")
        if ability.lower() not in {"do", "be", "have"}:
            return SemanticOp(
                "query",
                "CAN",
                _clean(m.group(1)).rstrip("?"),
                ability,
            )
    # Explicit "X is/has Y" property teach (engineer phrasing)
    m = re.search(
        r"\b([A-Za-z][A-Za-z0-9_' -]{0,40})\s+is/has\s+([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "HAS_PROPERTY", _clean(m.group(1)), _clean(m.group(2)))

    # Questions about identity / colour / properties MUST run before
    # "X is Y" property teaching — otherwise "what is a ball" becomes
    # teach(what, ball) after article-stripping.
    _QUESTION_SUBJ = {
        "what", "whats", "who", "whose", "where", "which", "how", "why",
        "when", "whom", "tell", "please", "can", "could", "would", "do",
        "does", "did", "is", "are", "was", "were",
    }

    m = re.search(
        r"\b(?:what colour|what color|which colour|which color)\s+is\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "COLOR_OF", _clean(m.group(1)).rstrip("?"), None)

    m = re.search(
        r"\b(?:the )?(?:colour|color)\s+of\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\s+is\s+([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        return SemanticOp("teach", "HAS_PROPERTY", _clean(m.group(1)), _clean(m.group(2)),
                          {"facet": "color"})

    # Numeric teach/predict MUST beat "what is …" describe — otherwise
    # "what is y when v is 6" becomes DESCRIBE('y when v is 6').
    m = re.search(
        r"\bwhen\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\s*,?\s*([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_PAIR",
            m.group(1),
            m.group(3),
            {"x": _exact_number(m.group(2)), "y": _exact_number(m.group(4)),
             "xname": m.group(1), "yname": m.group(3)},
        )
    m = re.search(
        r"\bwhat is\s+([a-z])\s+when\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        ask_var, known_var, known_val = m.group(1), m.group(2), _exact_number(m.group(3))
        return SemanticOp(
            "query",
            "NUMERIC_PRED",
            known_var,
            ask_var,
            {"x": known_val, "xname": known_var, "yname": ask_var},
        )
    m = re.search(
        r"\b(?:if|when)\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\s*,?\s*what(?:'s| is)\s+([a-z])\b",
        lower,
    )
    if m:
        return SemanticOp(
            "query",
            "NUMERIC_PRED",
            m.group(1),
            m.group(3),
            {"x": _exact_number(m.group(2)), "xname": m.group(1), "yname": m.group(3)},
        )
    m = re.search(
        r"\b(?:predict|find)\s+([a-z])\s+(?:for|when|given)\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        return SemanticOp(
            "query",
            "NUMERIC_PRED",
            m.group(2),
            m.group(1),
            {"x": _exact_number(m.group(3)), "xname": m.group(2), "yname": m.group(1)},
        )
    m = re.search(
        r"\b([a-z])\s+when\s+([a-z])\s*=\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m and "?" in raw:
        return SemanticOp(
            "query",
            "NUMERIC_PRED",
            m.group(2),
            m.group(1),
            {"x": _exact_number(m.group(3)), "xname": m.group(2), "yname": m.group(1)},
        )

    m = re.search(
        r"\b(?:tell me about|describe|explain|summarize(?: what you know about)?)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m and " when " not in m.group(1).lower():
        return SemanticOp("query", "DESCRIBE", _clean(m.group(1)).rstrip("?"), None)

    m = re.search(r"\bwhat is (?:a |an |the )?([A-Za-z0-9_' -]+)\??\s*$", raw, re.I)
    if m and " when " not in m.group(1).lower():
        return SemanticOp("query", "DESCRIBE", _clean(m.group(1)).rstrip("?"), None)
    m = re.search(r"\bwhat's (?:a |an |the )?([A-Za-z0-9_' -]+)\??\s*$", raw, re.I)
    if m and " when " not in m.group(1).lower():
        return SemanticOp("query", "DESCRIBE", _clean(m.group(1)).rstrip("?"), None)

    _COLOR_WORDS = {
        "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
        "black", "white", "grey", "gray", "cyan", "magenta", "gold", "silver",
        "violet", "indigo", "teal", "maroon", "beige", "tan", "navy", "crimson",
        "scarlet", "azure", "turquoise", "lavender", "olive", "coral", "ivory",
    }

    # HAS_PROPERTY: X is ADJ / X has Y  (assertions only; never question words)
    m = re.search(r"\b([A-Za-z][A-Za-z0-9_' -]{0,40})\s+has\s+(?:a |an )?([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        sub = _clean(m.group(1))
        obj = _clean(m.group(2))
        if sub.casefold().split()[0] not in _QUESTION_SUBJ:
            extra = {"facet": "color"} if obj.casefold() in _COLOR_WORDS else {}
            return SemanticOp("teach", "HAS_PROPERTY", sub, obj, extra)

    m = re.search(
        r"\b([A-Za-z][A-Za-z0-9_' -]{0,40})\s+is\s+([a-z][a-z0-9_' -]{0,40})\b",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        # Use raw groups for the space check so "what is a ball" cannot
        # become teach(what, ball) after _clean strips the article.
        raw_sub, raw_obj = m.group(1).strip(), m.group(2).strip()
        sub, obj = _clean(raw_sub), _clean(raw_obj)
        skip = {"my", "the", "a", "an", "called", "named", "used", "inside", "in"}
        if (
            sub.casefold().split()[0] not in _QUESTION_SUBJ
            and sub.lower() not in skip
            and obj.lower() not in skip
            and " " not in raw_obj
            and " " not in obj
        ):
            extra = {"facet": "color"} if obj.casefold() in _COLOR_WORDS else {}
            return SemanticOp("teach", "HAS_PROPERTY", sub, obj, extra)

    # containment
    m = re.search(r"\b([A-Za-z0-9_' -]+)\s+is\s+(?:inside|in|within)\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" not in raw:
        return SemanticOp("teach", "LOCATED_IN", _clean(m.group(1)), _clean(m.group(2)))

    m = re.search(r"\bis\s+([A-Za-z0-9_' -]+)\s+(?:inside|in|within)\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("query", "LOCATED_IN", _clean(m.group(1)).rstrip("?"), _clean(m.group(2)).rstrip("?"))

    # IS_A query: Is X a Y?
    m = re.search(r"\bis\s+([A-Za-z0-9_' -]+)\s+(?:a|an)\s+([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m and "?" in raw:
        return SemanticOp(
            "query",
            "IS_A",
            _clean(m.group(1)).rstrip("?"),
            _clean(m.group(2)).rstrip("?"),
        )

    # HAS_PROPERTY query: Is X purple? / does X have Y?
    m = re.search(
        r"\bis\s+([A-Za-z0-9_' -]+)\s+([a-z][a-z0-9_' -]{0,40})\b",
        raw,
        re.I,
    )
    if m and "?" in raw:
        sub, prop = _clean(m.group(1)).rstrip("?"), _clean(m.group(2)).rstrip("?")
        skip = {"a", "an", "the", "my", "used", "inside", "in", "within", "called", "named", "part"}
        if sub.lower() not in skip and prop.lower() not in skip and " " not in prop:
            return SemanticOp("query", "HAS_PROPERTY", sub, prop)
    m = re.search(
        r"\bdoes\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\s+have\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp(
            "query",
            "HAS_PROPERTY",
            _clean(m.group(1)).rstrip("?"),
            _clean(m.group(2)).rstrip("?"),
        )
    m = re.search(
        r"\b(?:what properties (?:does|do)|what is|what's)\s+(?:a |an |the )?([A-Za-z0-9_' -]+)"
        r"(?:\s+like|\s+have)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "LIST_PROPERTIES", _clean(m.group(1)).rstrip("?"), None)
    m = re.search(
        r"\b(?:properties|traits|attributes)\s+of\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "LIST_PROPERTIES", _clean(m.group(1)).rstrip("?"), None)

    # list kinds: what kinds of Y / what are the Xs that are Y
    m = re.search(
        r"\b(?:what|which)\s+(?:kinds? of |examples of )?(?:a |an |the )?([A-Za-z0-9_' -]+)\s+(?:do you know|are there)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp("query", "LIST_IS_A", None, _clean(m.group(1)).rstrip("?"))
    m = re.search(r"\blist\s+(?:all )?(?:kinds of )?([A-Za-z0-9_' -]+)\b", raw, re.I)
    if m:
        return SemanticOp("query", "LIST_IS_A", None, _clean(m.group(1)).rstrip("?"))

    # simple arithmetic teach: y is N more/less than x / twice / N times / half
    m = re.search(
        r"\b([a-z])\s+is\s+(\d+(?:\.\d+)?)\s*(?:more than|plus)\s+([a-z])\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(3),
            m.group(1),
            {"a": "1", "b": _exact_number(m.group(2)), "xname": m.group(3), "yname": m.group(1)},
        )
    m = re.search(
        r"\b([a-z])\s+is\s+(\d+(?:\.\d+)?)\s*(?:less than|minus)\s+([a-z])\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(3),
            m.group(1),
            {"a": "1", "b": _exact_number(-numeric(m.group(2))), "xname": m.group(3), "yname": m.group(1)},
        )
    m = re.search(
        r"\b([a-z])\s+is\s+(\d+(?:\.\d+)?)\s*times\s+([a-z])\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(3),
            m.group(1),
            {"a": _exact_number(m.group(2)), "b": "0", "xname": m.group(3), "yname": m.group(1)},
        )
    m = re.search(r"\b([a-z])\s+is\s+(?:twice|double)\s+([a-z])\b", lower)
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(2),
            m.group(1),
            {"a": "2", "b": "0", "xname": m.group(2), "yname": m.group(1)},
        )
    m = re.search(r"\b([a-z])\s+is\s+(?:half|one half)\s+(?:of\s+)?([a-z])\b", lower)
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(2),
            m.group(1),
            {"a": "1/2", "b": "0", "xname": m.group(2), "yname": m.group(1)},
        )
    m = re.search(r"\b([a-z])\s+is\s+(?:a |one )?third\s+(?:of\s+)?([a-z])\b", lower)
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(2),
            m.group(1),
            {"a": "1/3", "b": "0", "xname": m.group(2), "yname": m.group(1)},
        )
    m = re.search(
        r"\b([a-z])\s+is\s+(\d+(?:\.\d+)?)\s*(?:percent|%)\s+(?:of\s+)?([a-z])\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(3),
            m.group(1),
            {"a": _exact_number(numeric(m.group(2)) / 100), "b": "0", "xname": m.group(3), "yname": m.group(1)},
        )

    # numeric teach / predict BEFORE generic "what is X"
    m = re.search(
        r"\bwhen\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\s*,?\s*([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_PAIR",
            m.group(1),
            m.group(3),
            {"x": _exact_number(m.group(2)), "y": _exact_number(m.group(4)), "xname": m.group(1), "yname": m.group(3)},
        )

    m = re.search(
        r"\b([a-z])\s*=\s*(-?\d+(?:\.\d+)?)\s*\*\s*([a-z])\s*\+\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        return SemanticOp(
            "teach",
            "NUMERIC_AFFINE",
            m.group(3),
            m.group(1),
            {"a": _exact_number(m.group(2)), "b": _exact_number(m.group(4)), "xname": m.group(3), "yname": m.group(1)},
        )

    m = re.search(
        r"\bwhat is\s+([a-z])\s+when\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        ask_var, known_var, known_val = m.group(1), m.group(2), _exact_number(m.group(3))
        # Direction is resolved from the acquired variable binding. The letter
        # y is not intrinsically an output, nor is x intrinsically an input.
        return SemanticOp(
            "query",
            "NUMERIC_PRED",
            known_var,
            ask_var,
            {"x": known_val, "xname": known_var, "yname": ask_var},
        )

    # inverse phrasing: what v gives y = 15 / find v when y is 15
    m = re.search(
        r"\bwhat\s+([a-z])\s+(?:gives|yields|produces)\s+([a-z])\s*(?:=|is)?\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        return SemanticOp(
            "query",
            "NUMERIC_INVERSE",
            m.group(1),
            m.group(2),
            {"y": _exact_number(m.group(3)), "xname": m.group(1), "yname": m.group(2)},
        )
    m = re.search(
        r"\b(?:find|solve for)\s+([a-z])\s+(?:when|given)\s+([a-z])\s*(?:=|is)\s*(-?\d+(?:\.\d+)?)\b",
        lower,
    )
    if m:
        return SemanticOp(
            "query",
            "NUMERIC_INVERSE",
            m.group(1),
            m.group(2),
            {"y": _exact_number(m.group(3)), "xname": m.group(1), "yname": m.group(2)},
        )

    # compare X and Y
    m = re.search(
        r"\bcompare\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\s+and\s+(?:a |an |the )?([A-Za-z0-9_' -]+)\b",
        raw,
        re.I,
    )
    if m:
        return SemanticOp(
            "query",
            "COMPARE",
            _clean(m.group(1)),
            _clean(m.group(2)),
        )

    # Novel relation kind experience: "A glorbles B" / "does A glorbles B?"
    # The verb must NOT be a preprogrammed relation cue — that is the point.
    _RESERVED_VERBS = {
        "is", "are", "was", "were", "be", "been", "am", "has", "have", "had",
        "can", "could", "would", "should", "will", "do", "does", "did",
        "means", "mean", "causes", "cause", "requires", "require", "enables",
        "enable", "owns", "own", "used", "located", "contains", "contain",
        "includes", "include", "equals", "equal", "likes", "like", "needs",
        "need", "makes", "make", "gets", "get", "sees", "see", "knows", "know",
        "thinks", "think", "says", "say", "tells", "tell", "asks", "ask",
        "teaches", "teach", "learns", "learn", "remembers", "remember",
        "inside", "within", "before", "after", "part", "same", "different",
    }
    m = re.fullmatch(
        r"does\s+([A-Za-z][A-Za-z0-9_' -]{0,40})\s+([a-z][a-z]{2,24})\s+([A-Za-z][A-Za-z0-9_' -]{0,40})\s*\??",
        raw,
        re.I,
    )
    if m:
        verb = m.group(2).casefold()
        if verb not in _RESERVED_VERBS:
            return SemanticOp(
                "query",
                "ACQUIRED_REL",
                _clean(m.group(1)),
                _clean(m.group(3)),
                {"surface": verb},
            )
    m = re.fullmatch(
        r"([A-Za-z][A-Za-z0-9_']{0,40})\s+([a-z][a-z]{2,24})\s+([A-Za-z][A-Za-z0-9_']{0,40})\s*[.!]?",
        raw,
        re.I,
    )
    if m and "?" not in raw:
        verb = m.group(2).casefold()
        sub, obj = _clean(m.group(1)), _clean(m.group(3))
        if (
            verb not in _RESERVED_VERBS
            and sub.casefold().split()[0] not in _QUESTION_SUBJ
            and " " not in sub
            and " " not in obj
        ):
            return SemanticOp(
                "teach",
                "ACQUIRED_REL",
                sub,
                obj,
                {"surface": verb},
            )

    if "?" in raw or lower.startswith(("what", "who", "whose", "where", "how", "why", "is ", "are ", "can ")):
        return SemanticOp("clarify", extra={"text": raw})

    # bare assertion fallback: record as STATEMENT property on utterance concept
    if len(raw.split()) >= 2:
        return SemanticOp("teach", "STATEMENT", "utterance", _clean(raw)[:200])

    return SemanticOp("clarify", extra={"text": raw})
