"""WordNet-scale dictionary ingest into Cognon on :8767.

Engineer one-shot teacher — not overnight/self-teach LaunchAgent.
  NLTK_DATA=~/.grok/cache/nltk_data \\
  python3 -m cognon_v1.evaluation.dictionary_flood --port 8767

Teaches each WordNet lemma:
  - kind from lexname (dog is an animal)
  - hypernym for nouns (dog is a canine) when available
  - gloss via MEANS (dog means …)
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path


LEX_KIND = {
    "noun.animal": "animal",
    "noun.person": "person",
    "noun.plant": "plant",
    "noun.artifact": "object",
    "noun.food": "food",
    "noun.location": "place",
    "noun.substance": "substance",
    "noun.body": "body part",
    "noun.feeling": "emotion",
    "noun.cognition": "idea",
    "noun.communication": "communication",
    "noun.act": "action",
    "noun.event": "event",
    "noun.group": "group",
    "noun.time": "time",
    "noun.attribute": "attribute",
    "noun.state": "state",
    "noun.process": "process",
    "noun.phenomenon": "phenomenon",
    "noun.quantity": "quantity",
    "noun.shape": "shape",
    "noun.relation": "relation",
    "noun.motive": "motive",
    "noun.possession": "possession",
    "noun.object": "object",
    "noun.Tops": "thing",
    "verb.body": "action",
    "verb.change": "action",
    "verb.cognition": "action",
    "verb.communication": "action",
    "verb.competition": "action",
    "verb.consumption": "action",
    "verb.contact": "action",
    "verb.creation": "action",
    "verb.emotion": "action",
    "verb.motion": "action",
    "verb.perception": "action",
    "verb.possession": "action",
    "verb.social": "action",
    "verb.stative": "action",
    "verb.weather": "action",
    "adj.all": "property",
    "adj.pert": "property",
    "adv.all": "adverb",
}


def _clean_word(name: str) -> str | None:
    w = name.replace("_", " ").strip().lower()
    if not w or not w.isascii():
        return None
    if " " in w or "'" in w or "-" in w:
        # Single plain tokens only — Cognon parsers are brittle on compounds.
        if not re.fullmatch(r"[a-z]{2,24}", w):
            return None
        return w
    if not re.fullmatch(r"[a-z]{2,24}", w):
        return None
    return w


def _gloss(text: str, limit: int = 120) -> str:
    g = re.sub(r"\s+", " ", (text or "").strip())
    g = g.split(";")[0].strip()
    if len(g) > limit:
        g = g[: limit - 1].rsplit(" ", 1)[0] + "…"
    return g


def build_curriculum(limit: int | None = None, with_means: bool = True, with_hypernym: bool = True):
    os.environ.setdefault("NLTK_DATA", str(Path.home() / ".grok" / "cache" / "nltk_data"))
    from nltk.corpus import wordnet as wn  # type: ignore

    # Prefer noun senses; keep one primary synset per word.
    best: dict[str, object] = {}
    pos_rank = {"n": 0, "v": 1, "a": 2, "s": 3, "r": 4}
    for syn in wn.all_synsets():
        for lem in syn.lemmas():
            w = _clean_word(lem.name())
            if not w:
                continue
            prev = best.get(w)
            if prev is None or pos_rank.get(syn.pos(), 9) < pos_rank.get(prev.pos(), 9):  # type: ignore
                best[w] = syn

    words = sorted(best.keys())
    if limit:
        words = words[:limit]

    turns: list[dict] = []
    for w in words:
        syn = best[w]
        kind = LEX_KIND.get(syn.lexname(), None)  # type: ignore
        if kind:
            article = "an" if kind[0] in "aeiou" else "a"
            turns.append({"text": f"{w} is {article} {kind}", "tag": "kind"})
        if with_hypernym and syn.pos() == "n":  # type: ignore
            hyps = syn.hypernyms()  # type: ignore
            if hyps:
                parent = _clean_word(hyps[0].lemmas()[0].name())
                if parent and parent != w:
                    article = "an" if parent[0] in "aeiou" else "a"
                    turns.append({"text": f"{w} is {article} {parent}", "tag": "hypernym"})
        if with_means:
            gloss = _gloss(syn.definition())  # type: ignore
            if gloss and len(gloss) >= 8:
                turns.append({"text": f"{w} means {gloss}", "tag": "means"})
        # sparse ask probes (~2%)
        if hash(w) % 50 == 0 and kind:
            turns.append({"text": f"what is a {w}?", "tag": "ask", "expect": kind})
        if hash(w) % 70 == 0 and with_means:
            turns.append({"text": f"what does {w} mean?", "tag": "ask_means"})
    return turns


def post_interact(base: str, text: str, session_id: str, timeout: float = 60.0) -> dict:
    payload = json.dumps({
        "text": text,
        "session_id": session_id,
        "modality": "TEXT",
        "source_id": "dictionary_flood",
    }).encode()
    last = None
    for attempt in range(5):
        try:
            req = urllib.request.Request(
                f"{base}/api/interact",
                data=payload,
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001
            last = exc
            time.sleep(0.35 * (attempt + 1))
    raise RuntimeError(str(last))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--limit", type=int, default=0, help="0 = all WordNet lemmas")
    ap.add_argument("--no-means", action="store_true")
    ap.add_argument("--no-hypernym", action="store_true")
    ap.add_argument("--session-id", default="dictionary_flood")
    ap.add_argument("--out", default="")
    ap.add_argument("--resume-from", type=int, default=0)
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    out = Path(args.out) if args.out else Path(
        "/Users/ezanakavuma/Desktop/Lab/project-genesis-review/research/"
        "genesis_v2_development/runs/dictionary_flood"
    )
    out.mkdir(parents=True, exist_ok=True)

    print("building WordNet curriculum…", flush=True)
    turns = build_curriculum(
        limit=args.limit or None,
        with_means=not args.no_means,
        with_hypernym=not args.no_hypernym,
    )
    meta = {
        "started_at": time.time(),
        "turns": len(turns),
        "port": args.port,
        "limit": args.limit,
        "resume_from": args.resume_from,
        "session_id": args.session_id,
        "source": "nltk_wordnet",
    }
    (out / "RUN_META.json").write_text(json.dumps(meta, indent=2))
    print(f"turns={len(turns)} starting ingest", flush=True)

    journal = out / "journal.jsonl"
    mode = "a" if args.resume_from else "w"
    teaches = asks = hits = errors = 0
    t0 = time.time()
    with journal.open(mode) as jf:
        for i, step in enumerate(turns, 1):
            if i <= args.resume_from:
                continue
            try:
                payload = post_interact(base, step["text"], args.session_id)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                jf.write(json.dumps({"i": i, "error": str(exc), "text": step["text"]}) + "\n")
                jf.flush()
                if errors > 50 and errors / max(i - args.resume_from, 1) > 0.2:
                    print("FAILED: error rate too high", flush=True)
                    break
                continue
            resp = payload.get("response") or {}
            text = str(resp.get("text") or "")
            unc = str(resp.get("uncertainty") or "")
            if step.get("tag", "").startswith("ask"):
                asks += 1
                expect = step.get("expect")
                if expect and expect.lower() in text.lower():
                    hits += 1
                elif not expect and unc not in {"missing", "missing_interpretation", "unparsed"}:
                    hits += 1
            else:
                teaches += 1
            if i % 200 == 0 or i == len(turns):
                rate = (i - args.resume_from) / max(time.time() - t0, 1e-6)
                print(
                    f"[{i}/{len(turns)}] teaches={teaches} asks={asks} hits={hits} "
                    f"errors={errors} rate={rate:.1f}/s elapsed={time.time()-t0:.0f}s",
                    flush=True,
                )
                (out / "HEARTBEAT.json").write_text(json.dumps({
                    "i": i, "turns": len(turns), "teaches": teaches, "asks": asks,
                    "hits": hits, "errors": errors, "rate": rate, "t": time.time(),
                }))
            jf.write(json.dumps({
                "i": i, "tag": step.get("tag"), "text": step["text"],
                "reply": text[:180], "uncertainty": unc,
            }) + "\n")

    final = {
        "finished_at": time.time(),
        "elapsed_s": time.time() - t0,
        "turns": len(turns),
        "teaches": teaches,
        "asks": asks,
        "hits": hits,
        "ask_hit_rate": (hits / asks) if asks else 0.0,
        "errors": errors,
    }
    (out / "RUN_FINAL.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2), flush=True)
    print("DONE: dictionary flood complete", flush=True)


if __name__ == "__main__":
    main()
