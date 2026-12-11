"""One-shot experience flood against the review Cognon on :8767.

Not overnight/self-teach. Not a LaunchAgent. Run explicitly once:
  python3 -m cognon_v1.evaluation.experience_flood --port 8767 --target 4000
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


COLORS = [
    "red", "blue", "green", "yellow", "orange", "purple", "pink", "brown",
    "black", "white", "grey", "gold", "silver", "teal", "navy", "crimson",
    "violet", "indigo", "beige", "coral", "maroon", "turquoise", "olive",
]

COLOR_THINGS = [
    "apple", "sky", "grass", "sun", "carrot", "grape", "rose", "soil",
    "coal", "snow", "cloud", "coin", "sword", "ocean", "uniform", "blood",
    "orchid", "ink", "sand", "reef", "wine", "lagoon", "leaf", "banana",
    "berry", "firetruck", "blueberry", "lemon", "pumpkin", "lavender",
    "chalk", "charcoal", "pearl", "emerald", "sapphire", "ruby", "topaz",
    "jade", "amber", "ivory", "bronze", "copper", "steel", "wood", "clay",
]

KINDS = [
    ("dog", "animal"), ("cat", "animal"), ("bird", "animal"), ("fish", "animal"),
    ("horse", "animal"), ("cow", "animal"), ("sheep", "animal"), ("wolf", "animal"),
    ("eagle", "bird"), ("sparrow", "bird"), ("kestrel", "bird"), ("robin", "bird"),
    ("salmon", "fish"), ("trout", "fish"), ("shark", "fish"), ("tuna", "fish"),
    ("hammer", "tool"), ("screwdriver", "tool"), ("wrench", "tool"), ("saw", "tool"),
    ("knife", "tool"), ("pliers", "tool"), ("drill", "tool"), ("chisel", "tool"),
    ("apple", "fruit"), ("banana", "fruit"), ("orange", "fruit"), ("plum", "fruit"),
    ("grape", "fruit"), ("mango", "fruit"), ("peach", "fruit"), ("lemon", "fruit"),
    ("carrot", "vegetable"), ("potato", "vegetable"), ("onion", "vegetable"),
    ("oak", "tree"), ("pine", "tree"), ("maple", "tree"), ("birch", "tree"),
    ("rose", "flower"), ("tulip", "flower"), ("daisy", "flower"), ("lily", "flower"),
    ("car", "vehicle"), ("bus", "vehicle"), ("truck", "vehicle"), ("bike", "vehicle"),
    ("chair", "furniture"), ("table", "furniture"), ("sofa", "furniture"),
    ("cup", "container"), ("bowl", "container"), ("box", "container"), ("bag", "container"),
    ("doctor", "person"), ("teacher", "person"), ("farmer", "person"), ("pilot", "person"),
    ("water", "liquid"), ("milk", "liquid"), ("oil", "liquid"), ("juice", "liquid"),
    ("iron", "metal"), ("gold", "metal"), ("silver", "metal"), ("copper", "metal"),
    ("brick", "material"), ("glass", "material"), ("wood", "material"), ("stone", "material"),
    ("monday", "day"), ("tuesday", "day"), ("friday", "day"), ("sunday", "day"),
    ("january", "month"), ("july", "month"), ("december", "month"),
    ("flute", "instrument"), ("drum", "instrument"), ("violin", "instrument"),
    ("python", "language"), ("english", "language"), ("swahili", "language"),
]

USES = [
    ("hammer", "pounding"), ("screwdriver", "turning"), ("knife", "cutting"),
    ("saw", "sawing"), ("brush", "painting"), ("pen", "writing"),
    ("cup", "drinking"), ("bowl", "holding"), ("bag", "carrying"),
    ("car", "transport"), ("bike", "transport"), ("boat", "sailing"),
    ("bed", "sleeping"), ("chair", "sitting"), ("stove", "cooking"),
    ("lamp", "lighting"), ("phone", "calling"), ("book", "reading"),
    ("soap", "cleaning"), ("key", "opening"), ("lock", "securing"),
    ("compass", "navigating"), ("thermometer", "measuring"), ("ruler", "measuring"),
]

PARTS = [
    ("wheel", "car"), ("engine", "car"), ("door", "car"), ("window", "car"),
    ("petal", "flower"), ("stem", "flower"), ("leaf", "tree"), ("root", "tree"),
    ("wing", "bird"), ("beak", "bird"), ("fin", "fish"), ("tail", "fish"),
    ("handle", "hammer"), ("blade", "knife"), ("page", "book"), ("cover", "book"),
    ("keyboard", "piano"), ("string", "violin"), ("screen", "phone"), ("battery", "phone"),
    ("leg", "table"), ("seat", "chair"), ("lid", "box"), ("strap", "bag"),
]

LOCATIONS = [
    ("fish", "ocean"), ("bird", "sky"), ("tree", "forest"), ("cactus", "desert"),
    ("penguin", "antarctica"), ("camel", "desert"), ("whale", "ocean"),
    ("book", "library"), ("doctor", "hospital"), ("teacher", "school"),
    ("farmer", "farm"), ("pilot", "airport"), ("lion", "savanna"),
    ("frog", "pond"), ("bee", "hive"), ("ant", "colony"), ("star", "sky"),
]

CAUSES = [
    ("rain", "puddles"), ("friction", "heat"), ("heat", "expansion"),
    ("fire", "smoke"), ("wind", "waves"), ("seed", "plant"),
    ("practice", "skill"), ("exercise", "strength"), ("sleep", "rest"),
    ("sunlight", "growth"), ("cold", "ice"), ("pressure", "stress"),
    ("spark", "flame"), ("flame", "ash"), ("infection", "fever"),
]

ABILITIES = [
    ("bird", "fly"), ("fish", "swim"), ("dog", "bark"), ("cat", "pounce"),
    ("human", "speak"), ("horse", "gallop"), ("bee", "pollinate"),
    ("doctor", "heal"), ("teacher", "teach"), ("pilot", "fly"),
    ("singer", "sing"), ("writer", "write"), ("runner", "run"),
]

REQUIRES = [
    ("fire", "oxygen"), ("plant", "water"), ("car", "fuel"), ("bird", "air"),
    ("fish", "water"), ("human", "food"), ("engine", "fuel"), ("lamp", "power"),
]

PROPERTIES = [
    ("ice", "cold"), ("fire", "hot"), ("sugar", "sweet"), ("lemon", "sour"),
    ("rock", "hard"), ("pillow", "soft"), ("glass", "fragile"), ("steel", "strong"),
    ("honey", "sticky"), ("oil", "slippery"), ("wool", "warm"), ("metal", "conductive"),
    ("sponge", "absorbent"), ("mirror", "reflective"), ("diamond", "hard"),
    ("feather", "light"), ("lead", "heavy"), ("silk", "smooth"), ("sandpaper", "rough"),
]

BEFORE = [
    ("dawn", "noon"), ("noon", "dusk"), ("seed", "sprout"), ("sprout", "bloom"),
    ("childhood", "adulthood"), ("spring", "summer"), ("summer", "autumn"),
    ("autumn", "winter"), ("prep", "cook"), ("cook", "serve"),
]

# Affine families: (a, b) meaning y = a*v + b
AFFINES = [
    (2, 0), (3, 1), (3, 2), (4, 0), (5, 1), (1, 7), (2, 5), (7, 0),
    (1, -2), (5, -3), (10, 0), (0.5, 0), (0.5, 1), (1.5, 2), (8, 1),
]


def _build_experiences(rng: random.Random, target: int) -> list[dict]:
    """Build teach→ask units, shuffle units (not individual turns), flatten."""
    units: list[list[dict]] = []

    def unit(steps: list[dict]) -> None:
        units.append(steps)

    def T(text: str, tag: str) -> dict:
        return {"kind": "teach", "text": text, "tag": tag}

    def A(text: str, tag: str, expect: str | None = None) -> dict:
        return {"kind": "ask", "text": text, "tag": tag, "expect": expect}

    for i, thing in enumerate(COLOR_THINGS):
        color = COLORS[i % len(COLORS)]
        unit([
            T(f"{thing} is {color}", "color"),
            T(f"the color of the {thing} is {color}", "color"),
            A(f"what color is {thing}?", "color_q", color),
            A(f"what is a {thing}?", "describe_q", color),
        ])

    for child, parent in KINDS:
        article = "an" if parent[:1].lower() in "aeiou" else "a"
        unit([
            T(f"{child} is a {parent}", "isa"),
            A(f"is a {child} {article} {parent}?", "isa_q", "Yes"),
            A(f"what is a {child}?", "describe_q", parent),
        ])

    for subject, use in USES:
        unit([
            T(f"{subject} is used for {use}", "use"),
            A(f"what is {subject} used for?", "use_q", use),
        ])

    for part, whole in PARTS:
        unit([
            T(f"{part} is part of a {whole}", "part"),
            A(f"what is {part} part of?", "part_q", whole),
        ])

    for subject, place in LOCATIONS:
        unit([
            T(f"{subject} is in the {place}", "loc"),
            A(f"where is {subject}?", "loc_q", place),
        ])

    for cause, effect in CAUSES:
        unit([
            T(f"{cause} causes {effect}", "cause"),
            A(f"what does {cause} cause?", "cause_q", effect),
        ])

    for subject, ability in ABILITIES:
        unit([
            T(f"{subject} can {ability}", "can"),
            A(f"can {subject} {ability}?", "can_q", "Yes"),
        ])

    for subject, need in REQUIRES:
        unit([
            T(f"{subject} requires {need}", "req"),
            A(f"what does {subject} require?", "req_q", need),
        ])

    for subject, prop in PROPERTIES:
        unit([
            T(f"{subject} is {prop}", "prop"),
            A(f"is {subject} {prop}?", "prop_q", "Yes"),
        ])

    for earlier, later in BEFORE:
        unit([
            T(f"{earlier} happens before {later}", "before"),
            A(f"does {earlier} happen before {later}?", "before_q", "Yes"),
        ])

    # Distinct variable letters per family so laws do not clobber one binding.
    var_pairs = [(chr(ord("a") + i), chr(ord("n") + i)) for i in range(len(AFFINES))]
    for ai, (a, b) in enumerate(AFFINES):
        xname, yname = var_pairs[ai]
        xs = [1, 2, 3, 4, 5, 8, 10]
        rng.shuffle(xs)
        train, hold = xs[:3], xs[3:]
        steps: list[dict] = []
        for x in train:
            y = a * x + b
            if float(y).is_integer():
                y = int(y)
            steps.append(T(f"when {xname} is {x}, {yname} is {y}", f"num_{ai}"))
        for x in hold[:2]:
            y = a * x + b
            if float(y).is_integer():
                y = int(y)
            steps.append(A(f"what is {yname} when {xname} is {x}", f"num_q_{ai}", str(y)))
        unit(steps)

    named = [
        ("v", "y", 2, 0, "y is twice v"),
        ("p", "q", 3, 1, "q = 3 * p + 1"),
        ("r", "s", 5, 0, "s is 5 times r"),
        ("t", "u", 1, 4, "u is 4 more than t"),
    ]
    for xname, yname, a, b, teach_line in named:
        expect_y = a * 12 + b
        if float(expect_y).is_integer():
            expect_y = int(expect_y)
        unit([
            T(teach_line, "affine"),
            A(f"what is {yname} when {xname} is 12", "affine_q", str(expect_y)),
        ])

    animals = [c for c, p in KINDS if p in {"animal", "bird", "fish"}]
    tools = [c for c, p in KINDS if p == "tool"]
    fruits = [c for c, p in KINDS if p == "fruit"]
    extras = 0
    while sum(len(u) for u in units) < target:
        extras += 1
        pick = extras % 6
        if pick == 0 and animals:
            a = animals[extras % len(animals)]
            unit([T(f"{a} is alive", "extra_prop"), A(f"is {a} alive?", "extra_q", "Yes")])
        elif pick == 1 and tools:
            t = tools[extras % len(tools)]
            unit([T(f"{t} is useful", "extra_prop"), A(f"is {t} useful?", "extra_q", "Yes")])
        elif pick == 2:
            color = COLORS[extras % len(COLORS)]
            bead = f"bead{extras}"
            unit([
                T(f"{bead} is {color}", "extra_color"),
                A(f"what color is {bead}?", "extra_color_q", color),
            ])
        elif pick == 3:
            n = extras
            unit([
                T(f"item{n} is a gadget", "extra_isa"),
                A(f"is item{n} a gadget?", "extra_isa_q", "Yes"),
            ])
        elif pick == 4:
            # Fresh variable pair per synthetic law family
            xname = f"m{(extras % 12)}"
            # single-letter only for parser — map to letter cycle
            letters = "abcdefghjk"
            xname = letters[extras % len(letters)]
            yname = letters[(extras + 5) % len(letters)]
            if xname == yname:
                yname = letters[(extras + 6) % len(letters)]
            a = 2 + (extras % 5)
            b = extras % 4
            x = 1 + (extras % 9)
            unit([
                T(f"when {xname} is {x}, {yname} is {a * x + b}", "extra_num"),
                T(f"when {xname} is {x + 1}, {yname} is {a * (x + 1) + b}", "extra_num"),
                A(
                    f"what is {yname} when {xname} is {x + 2}",
                    "extra_num_q",
                    str(a * (x + 2) + b),
                ),
            ])
        else:
            places = ["city", "village", "harbor", "mountain", "valley", "island"]
            things = ["market", "tower", "bridge", "garden", "museum", "school"]
            place = places[extras % len(places)]
            thing = f"{things[extras % len(things)]}{extras}"
            unit([
                T(f"{thing} is in the {place}", "extra_loc"),
                A(f"where is {thing}?", "extra_loc_q", place),
            ])

    rng.shuffle(units)
    flat: list[dict] = []
    for u in units:
        flat.extend(u)
        if len(flat) >= target:
            break
    return flat[:target]


def post_interact(base: str, text: str, session_id: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        f"{base}/api/interact",
        data=json.dumps({
            "text": text,
            "session_id": session_id,
            "modality": "TEXT",
            "source_id": "experience_flood",
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


def get_status(base: str) -> dict:
    with urllib.request.urlopen(f"{base}/api/status", timeout=20) as resp:
        return json.load(resp)


def reset_resources(base: str) -> None:
    try:
        req = urllib.request.Request(
            f"{base}/api/resources/reset_session",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        urllib.request.urlopen(req, timeout=10).read()
    except Exception:
        pass


def response_text(payload: dict) -> str:
    if isinstance(payload.get("text"), str):
        return payload["text"]
    resp = payload.get("response") or {}
    return str(resp.get("text") or "")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--target", type=int, default=4000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--session-id", default="experience_flood")
    ap.add_argument(
        "--out",
        default="",
        help="Progress/result directory",
    )
    args = ap.parse_args()
    base = f"http://{args.host}:{args.port}"
    out = Path(args.out) if args.out else Path(
        "/Users/ezanakavuma/Desktop/Lab/project-genesis-review/research/"
        "genesis_v2_development/runs/experience_flood"
    )
    out.mkdir(parents=True, exist_ok=True)
    progress_path = out / "PROGRESS.json"
    journal_path = out / "journal.jsonl"
    final_path = out / "FINAL.json"

    rng = random.Random(args.seed)
    turns = _build_experiences(rng, args.target)
    started = time.time()
    taught = asked = ask_hit = ask_miss = errors = 0
    recent_fails: list[dict] = []

    reset_resources(base)
    with journal_path.open("w", encoding="utf-8") as journal:
        for i, turn in enumerate(turns, 1):
            if i % 200 == 1:
                reset_resources(base)
            try:
                payload = post_interact(base, turn["text"], args.session_id)
                text = response_text(payload)
                err = None
            except Exception as exc:  # noqa: BLE001 — flood must continue
                text, err = "", f"{type(exc).__name__}: {exc}"
                errors += 1
                # brief backoff on transport failure
                time.sleep(0.4)
                try:
                    urllib.request.urlopen(f"{base}/", timeout=3)
                except Exception:
                    time.sleep(1.5)

            if turn["kind"] == "teach":
                taught += 1
            else:
                asked += 1
                expect = turn.get("expect")
                hit = bool(expect) and expect.lower() in text.lower()
                if hit:
                    ask_hit += 1
                else:
                    ask_miss += 1
                    if len(recent_fails) < 40:
                        recent_fails.append({
                            "i": i, "text": turn["text"], "expect": expect,
                            "got": text[:180], "err": err,
                        })

            journal.write(json.dumps({
                "i": i, "kind": turn["kind"], "tag": turn.get("tag"),
                "in": turn["text"], "out": text[:300], "err": err,
            }, ensure_ascii=False) + "\n")

            if i % 25 == 0 or i == len(turns):
                try:
                    status = get_status(base)
                    briefing = status.get("briefing") or {}
                    counts = briefing.get("counts") or {}
                except Exception as exc:  # noqa: BLE001
                    briefing, counts = {}, {}
                    err_status = f"{type(exc).__name__}: {exc}"
                else:
                    err_status = None
                progress = {
                    "t_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                    "i": i,
                    "total": len(turns),
                    "taught": taught,
                    "asked": asked,
                    "ask_hit": ask_hit,
                    "ask_miss": ask_miss,
                    "errors": errors,
                    "elapsed_s": round(time.time() - started, 1),
                    "counts": counts,
                    "summary": briefing.get("summary"),
                    "knowing_sample": (briefing.get("knowing") or [])[:8],
                    "laws": (briefing.get("recent_laws") or [])[:6],
                    "status_error": err_status,
                    "recent_fails": recent_fails[-8:],
                }
                progress_path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(
                    f"[{i}/{len(turns)}] taught={taught} ask={ask_hit}/{asked} "
                    f"err={errors} concepts={counts.get('concepts')} "
                    f"rels={counts.get('relations')} cognons={counts.get('cognons')}",
                    flush=True,
                )

    # Final probe battery
    probes = [
        "what color is apple?",
        "what is a dog?",
        "what is a hammer used for?",
        "what does rain cause?",
        "can a bird fly?",
        "what does fire require?",
        "is ice cold?",
        "what is y when v is 10",
        "how many concepts",
        "what do you know",
    ]
    probe_results = []
    for p in probes:
        try:
            out_text = response_text(post_interact(base, p, args.session_id + "_final"))
        except Exception as exc:  # noqa: BLE001
            out_text = f"ERROR {exc}"
        probe_results.append({"q": p, "a": out_text[:400]})

    try:
        final_status = get_status(base)
    except Exception as exc:  # noqa: BLE001
        final_status = {"error": str(exc)}

    final = {
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.time() - started, 1),
        "target": args.target,
        "taught": taught,
        "asked": asked,
        "ask_hit": ask_hit,
        "ask_miss": ask_miss,
        "ask_hit_rate": round(ask_hit / asked, 4) if asked else None,
        "errors": errors,
        "probes": probe_results,
        "briefing": (final_status.get("briefing") if isinstance(final_status, dict) else None),
        "recent_fails": recent_fails[-20:],
    }
    final_path.write_text(json.dumps(final, indent=2), encoding="utf-8")
    print("DONE", json.dumps({
        "taught": taught, "ask_hit_rate": final["ask_hit_rate"],
        "counts": (final.get("briefing") or {}).get("counts"),
        "out": str(out),
    }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
