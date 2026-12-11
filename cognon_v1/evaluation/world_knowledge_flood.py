"""One-shot real-world knowledge flood against Cognon on :8767.

Not overnight/self-teach. Not a LaunchAgent.
  python3 -m cognon_v1.evaluation.world_knowledge_flood --port 8767
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.error
import urllib.request
from pathlib import Path


IDENTITY = [
    "ezana is a human",
    "ezana is a founder",
    "user is ezana",
    "you are ezana",
    "you are a human",
    "you are a founder",
    "genesis is a mind",
    "genesis is a substrate",
    "i am ezana",
    "i am a human",
    "i am a founder",
]

KINDS = [
    ("dog", "animal"), ("cat", "animal"), ("bird", "animal"), ("fish", "animal"),
    ("horse", "animal"), ("cow", "animal"), ("sheep", "animal"), ("wolf", "animal"),
    ("lion", "animal"), ("tiger", "animal"), ("bear", "animal"), ("deer", "animal"),
    ("rabbit", "animal"), ("mouse", "animal"), ("elephant", "animal"), ("giraffe", "animal"),
    ("monkey", "animal"), ("snake", "animal"), ("frog", "animal"), ("turtle", "animal"),
    ("eagle", "bird"), ("sparrow", "bird"), ("robin", "bird"), ("owl", "bird"),
    ("penguin", "bird"), ("duck", "bird"), ("goose", "bird"), ("hawk", "bird"),
    ("salmon", "fish"), ("trout", "fish"), ("shark", "fish"), ("tuna", "fish"),
    ("whale", "mammal"), ("dolphin", "mammal"), ("human", "mammal"), ("dog", "mammal"),
    ("cat", "mammal"), ("bat", "mammal"), ("cow", "mammal"), ("horse", "mammal"),
    ("hammer", "tool"), ("screwdriver", "tool"), ("wrench", "tool"), ("saw", "tool"),
    ("knife", "tool"), ("pliers", "tool"), ("drill", "tool"), ("chisel", "tool"),
    ("axe", "tool"), ("shovel", "tool"), ("rake", "tool"), ("scissors", "tool"),
    ("apple", "fruit"), ("banana", "fruit"), ("orange", "fruit"), ("grape", "fruit"),
    ("mango", "fruit"), ("peach", "fruit"), ("lemon", "fruit"), ("lime", "fruit"),
    ("strawberry", "fruit"), ("blueberry", "fruit"), ("watermelon", "fruit"), ("pear", "fruit"),
    ("carrot", "vegetable"), ("potato", "vegetable"), ("onion", "vegetable"), ("lettuce", "vegetable"),
    ("tomato", "vegetable"), ("broccoli", "vegetable"), ("spinach", "vegetable"), ("corn", "vegetable"),
    ("oak", "tree"), ("pine", "tree"), ("maple", "tree"), ("birch", "tree"),
    ("willow", "tree"), ("cedar", "tree"), ("palm", "tree"), ("redwood", "tree"),
    ("rose", "flower"), ("tulip", "flower"), ("daisy", "flower"), ("lily", "flower"),
    ("sunflower", "flower"), ("orchid", "flower"), ("violet", "flower"), ("lavender", "flower"),
    ("car", "vehicle"), ("bus", "vehicle"), ("truck", "vehicle"), ("bike", "vehicle"),
    ("train", "vehicle"), ("plane", "vehicle"), ("boat", "vehicle"), ("ship", "vehicle"),
    ("motorcycle", "vehicle"), ("scooter", "vehicle"), ("helicopter", "vehicle"), ("subway", "vehicle"),
    ("chair", "furniture"), ("table", "furniture"), ("sofa", "furniture"), ("bed", "furniture"),
    ("desk", "furniture"), ("shelf", "furniture"), ("cabinet", "furniture"), ("lamp", "furniture"),
    ("cup", "container"), ("bowl", "container"), ("box", "container"), ("bag", "container"),
    ("bottle", "container"), ("jar", "container"), ("bucket", "container"), ("basket", "container"),
    ("doctor", "person"), ("teacher", "person"), ("farmer", "person"), ("pilot", "person"),
    ("nurse", "person"), ("chef", "person"), ("engineer", "person"), ("artist", "person"),
    ("scientist", "person"), ("writer", "person"), ("musician", "person"), ("athlete", "person"),
    ("water", "liquid"), ("milk", "liquid"), ("oil", "liquid"), ("juice", "liquid"),
    ("tea", "liquid"), ("coffee", "liquid"), ("wine", "liquid"), ("blood", "liquid"),
    ("iron", "metal"), ("gold", "metal"), ("silver", "metal"), ("copper", "metal"),
    ("steel", "metal"), ("aluminum", "metal"), ("bronze", "metal"), ("tin", "metal"),
    ("brick", "material"), ("glass", "material"), ("wood", "material"), ("stone", "material"),
    ("plastic", "material"), ("paper", "material"), ("cloth", "material"), ("rubber", "material"),
    ("monday", "day"), ("tuesday", "day"), ("wednesday", "day"), ("thursday", "day"),
    ("friday", "day"), ("saturday", "day"), ("sunday", "day"),
    ("january", "month"), ("february", "month"), ("march", "month"), ("april", "month"),
    ("may", "month"), ("june", "month"), ("july", "month"), ("august", "month"),
    ("september", "month"), ("october", "month"), ("november", "month"), ("december", "month"),
    ("flute", "instrument"), ("drum", "instrument"), ("violin", "instrument"), ("piano", "instrument"),
    ("guitar", "instrument"), ("trumpet", "instrument"), ("harp", "instrument"), ("clarinet", "instrument"),
    ("english", "language"), ("swahili", "language"), ("spanish", "language"), ("french", "language"),
    ("amharic", "language"), ("arabic", "language"), ("chinese", "language"), ("japanese", "language"),
    ("python", "language"), ("javascript", "language"), ("rust", "language"), ("sql", "language"),
    ("earth", "planet"), ("mars", "planet"), ("venus", "planet"), ("jupiter", "planet"),
    ("sun", "star"), ("moon", "satellite"), ("comet", "object"), ("asteroid", "object"),
    ("africa", "continent"), ("asia", "continent"), ("europe", "continent"), ("america", "continent"),
    ("australia", "continent"), ("antarctica", "continent"),
    ("ocean", "body of water"), ("river", "body of water"), ("lake", "body of water"), ("sea", "body of water"),
    ("mountain", "landform"), ("valley", "landform"), ("desert", "landform"), ("island", "landform"),
    ("heart", "organ"), ("brain", "organ"), ("lung", "organ"), ("liver", "organ"),
    ("eye", "organ"), ("ear", "organ"), ("skin", "organ"), ("stomach", "organ"),
    ("hand", "body part"), ("foot", "body part"), ("arm", "body part"), ("leg", "body part"),
    ("head", "body part"), ("finger", "body part"), ("tooth", "body part"), ("hair", "body part"),
    ("bread", "food"), ("rice", "food"), ("cheese", "food"), ("egg", "food"),
    ("soup", "food"), ("salad", "food"), ("pasta", "food"), ("meat", "food"),
    ("house", "building"), ("school", "building"), ("hospital", "building"), ("library", "building"),
    ("museum", "building"), ("church", "building"), ("factory", "building"), ("stadium", "building"),
    ("book", "object"), ("phone", "object"), ("computer", "object"), ("key", "object"),
    ("clock", "object"), ("mirror", "object"), ("window", "object"), ("door", "object"),
    ("red", "color"), ("blue", "color"), ("green", "color"), ("yellow", "color"),
    ("orange", "color"), ("purple", "color"), ("black", "color"), ("white", "color"),
    ("violet", "color"), ("pink", "color"), ("brown", "color"), ("grey", "color"),
    ("one", "number"), ("two", "number"), ("three", "number"), ("four", "number"),
    ("five", "number"), ("ten", "number"), ("hundred", "number"), ("thousand", "number"),
    ("hot", "temperature"), ("cold", "temperature"), ("warm", "temperature"), ("cool", "temperature"),
    ("happy", "emotion"), ("sad", "emotion"), ("angry", "emotion"), ("afraid", "emotion"),
    ("love", "emotion"), ("joy", "emotion"), ("fear", "emotion"), ("hope", "emotion"),
]

COLORS = [
    ("sky", "blue"), ("grass", "green"), ("sun", "yellow"), ("coal", "black"),
    ("snow", "white"), ("blood", "red"), ("carrot", "orange"), ("grape", "purple"),
    ("lemon", "yellow"), ("ocean", "blue"), ("leaf", "green"), ("rose", "red"),
    ("banana", "yellow"), ("ember", "orange"), ("night", "black"), ("cloud", "white"),
    ("gold", "gold"), ("silver", "silver"), ("dirt", "brown"), ("lavender", "purple"),
    ("quorra", "violet"), ("firetruck", "red"), ("emerald", "green"), ("sapphire", "blue"),
    ("ruby", "red"), ("chalk", "white"), ("charcoal", "black"), ("pumpkin", "orange"),
    ("blueberry", "blue"), ("strawberry", "red"), ("milk", "white"), ("chocolate", "brown"),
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
    ("scissors", "cutting"), ("needle", "sewing"), ("broom", "sweeping"),
    ("fork", "eating"), ("spoon", "eating"), ("plate", "serving"),
    ("umbrella", "shelter"), ("coat", "warming"), ("hat", "covering"),
    ("camera", "photographing"), ("microphone", "recording"), ("speaker", "playing sound"),
    ("map", "navigating"), ("calendar", "scheduling"), ("clock", "telling time"),
]

PARTS = [
    ("wheel", "car"), ("engine", "car"), ("door", "car"), ("window", "car"),
    ("petal", "flower"), ("stem", "flower"), ("leaf", "tree"), ("root", "tree"),
    ("wing", "bird"), ("beak", "bird"), ("fin", "fish"), ("tail", "fish"),
    ("handle", "hammer"), ("blade", "knife"), ("page", "book"), ("cover", "book"),
    ("keyboard", "piano"), ("string", "violin"), ("screen", "phone"), ("battery", "phone"),
    ("leg", "table"), ("seat", "chair"), ("lid", "box"), ("strap", "bag"),
    ("roof", "house"), ("wall", "house"), ("floor", "house"), ("chimney", "house"),
    ("finger", "hand"), ("toe", "foot"), ("pupil", "eye"), ("tooth", "mouth"),
    ("nucleus", "cell"), ("cpu", "computer"), ("wing", "plane"), ("sail", "boat"),
]

LOCATIONS = [
    ("fish", "ocean"), ("bird", "sky"), ("tree", "forest"), ("cactus", "desert"),
    ("penguin", "antarctica"), ("camel", "desert"), ("whale", "ocean"),
    ("book", "library"), ("doctor", "hospital"), ("teacher", "school"),
    ("farmer", "farm"), ("pilot", "airport"), ("lion", "savanna"),
    ("frog", "pond"), ("bee", "hive"), ("ant", "colony"), ("star", "sky"),
    ("fish", "water"), ("cloud", "sky"), ("boat", "harbor"), ("train", "station"),
    ("nurse", "hospital"), ("chef", "kitchen"), ("student", "school"),
    ("shark", "ocean"), ("eagle", "mountain"), ("cactus", "desert"),
]

CAUSES = [
    ("rain", "puddles"), ("friction", "heat"), ("heat", "expansion"),
    ("fire", "smoke"), ("wind", "waves"), ("seed", "plant"),
    ("practice", "skill"), ("exercise", "strength"), ("sleep", "rest"),
    ("sunlight", "growth"), ("cold", "ice"), ("pressure", "stress"),
    ("spark", "flame"), ("flame", "ash"), ("infection", "fever"),
    ("gravity", "falling"), ("evaporation", "clouds"), ("clouds", "rain"),
    ("hunger", "eating"), ("thirst", "drinking"), ("fear", "caution"),
    ("learning", "knowledge"), ("work", "pay"), ("saving", "wealth"),
]

ABILITIES = [
    ("bird", "fly"), ("fish", "swim"), ("dog", "bark"), ("cat", "pounce"),
    ("human", "speak"), ("horse", "gallop"), ("bee", "pollinate"),
    ("doctor", "heal"), ("teacher", "teach"), ("pilot", "fly"),
    ("singer", "sing"), ("writer", "write"), ("runner", "run"),
    ("chef", "cook"), ("musician", "play"), ("artist", "draw"),
    ("engineer", "build"), ("scientist", "experiment"), ("athlete", "compete"),
    ("whale", "swim"), ("eagle", "soar"), ("snake", "slither"),
]

REQUIRES = [
    ("fire", "oxygen"), ("plant", "water"), ("car", "fuel"), ("bird", "air"),
    ("fish", "water"), ("human", "food"), ("engine", "fuel"), ("lamp", "power"),
    ("plant", "sunlight"), ("human", "water"), ("human", "air"), ("computer", "power"),
    ("boat", "water"), ("plane", "air"), ("seed", "soil"), ("bread", "flour"),
]

PROPERTIES = [
    ("ice", "cold"), ("fire", "hot"), ("sugar", "sweet"), ("lemon", "sour"),
    ("rock", "hard"), ("pillow", "soft"), ("glass", "fragile"), ("steel", "strong"),
    ("honey", "sticky"), ("oil", "slippery"), ("wool", "warm"), ("metal", "conductive"),
    ("sponge", "absorbent"), ("mirror", "reflective"), ("diamond", "hard"),
    ("feather", "light"), ("lead", "heavy"), ("silk", "smooth"), ("sandpaper", "rough"),
    ("water", "wet"), ("desert", "dry"), ("night", "dark"), ("day", "bright"),
    ("whisper", "quiet"), ("thunder", "loud"), ("needle", "sharp"), ("ball", "round"),
]

BEFORE = [
    ("dawn", "noon"), ("noon", "dusk"), ("seed", "sprout"), ("sprout", "bloom"),
    ("childhood", "adulthood"), ("spring", "summer"), ("summer", "autumn"),
    ("autumn", "winter"), ("prep", "cook"), ("cook", "serve"),
    ("question", "answer"), ("plan", "build"), ("build", "test"),
    ("birth", "growth"), ("learning", "mastery"), ("morning", "afternoon"),
]

ENABLES = [
    ("key", "opening"), ("fuel", "driving"), ("education", "opportunity"),
    ("practice", "mastery"), ("oxygen", "burning"), ("water", "life"),
    ("light", "seeing"), ("air", "breathing"), ("money", "buying"),
    ("map", "travel"), ("language", "communication"), ("tools", "building"),
]

FACTS = [
    "earth orbits the sun",
    "moon orbits the earth",
    "water freezes at zero",
    "water boils at one hundred",
    "humans need oxygen",
    "plants make oxygen",
    "the sun is a star",
    "africa is a continent",
    "the pacific is an ocean",
    "a year has twelve months",
    "a week has seven days",
    "a day has twenty four hours",
    "an hour has sixty minutes",
    "a minute has sixty seconds",
    "dogs are mammals",
    "birds have feathers",
    "fish have gills",
    "trees have roots",
    "computers process information",
    "books store knowledge",
    "music is sound",
    "math describes quantity",
    "science seeks truth",
    "art expresses meaning",
    "language carries meaning",
    "memory stores experience",
    "learning changes knowledge",
    "gravity pulls objects",
    "light travels fast",
    "sound needs a medium",
    "electricity powers devices",
    "heat flows from hot to cold",
    "ice is frozen water",
    "steam is water vapor",
    "blood carries oxygen",
    "the heart pumps blood",
    "the brain thinks",
    "eyes detect light",
    "ears detect sound",
    "skin senses touch",
    "food provides energy",
    "sleep restores the body",
    "exercise builds strength",
    "friendship is a relationship",
    "family is a relationship",
    "work produces value",
    "trade exchanges value",
    "laws guide society",
    "cities concentrate people",
    "farms grow food",
    "hospitals treat illness",
    "schools teach people",
    "libraries hold books",
    "museums hold artifacts",
    "roads connect places",
    "bridges cross gaps",
    "ships travel water",
    "planes travel air",
    "cars travel roads",
    "trains travel rails",
]


def _build(rng: random.Random) -> list[dict]:
    units: list[list[dict]] = []

    def unit(steps: list[dict]) -> None:
        units.append(steps)

    def T(text: str, tag: str = "world") -> dict:
        return {"kind": "teach", "text": text, "tag": tag}

    def A(text: str, tag: str = "world_q", expect: str | None = None) -> dict:
        return {"kind": "ask", "text": text, "tag": tag, "expect": expect}

    for line in IDENTITY:
        unit([T(line, "identity"), A("who am i?", "identity_q"), A("what are you?", "identity_q")])

    for child, parent in KINDS:
        article = "an" if parent[:1].lower() in "aeiou" else "a"
        unit([
            T(f"{child} is a {parent}", "isa"),
            A(f"is a {child} {article} {parent}?", "isa_q", "Yes"),
            A(f"what is a {child}?", "describe_q", parent),
        ])

    for thing, color in COLORS:
        unit([
            T(f"{thing} is {color}", "color"),
            T(f"the color of {thing} is {color}", "color"),
            A(f"what color is {thing}?", "color_q", color),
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

    for subject, effect in ENABLES:
        unit([
            T(f"{subject} enables {effect}", "enable"),
            A(f"what does {subject} enable?", "enable_q", effect),
        ])

    for fact in FACTS:
        # Prefer IS_A / property shaped facts when possible; otherwise STATEMENT note.
        unit([T(fact, "fact"), A(f"what is {fact.split()[0]}?", "fact_q")])

    # Dense compounding: parent abilities/properties inherited questions
    for child, parent in KINDS:
        if parent in {"animal", "bird", "fish", "mammal", "tool", "vehicle", "fruit", "person"}:
            unit([
                T(f"{child} is a {parent}", "compound"),
                A(f"what is a {child}?", "compound_q", parent),
            ])

    rng.shuffle(units)
    flat: list[dict] = []
    for u in units:
        flat.extend(u)
    return flat


def post_interact(base: str, text: str, session_id: str, timeout: float = 30.0) -> dict:
    req = urllib.request.Request(
        f"{base}/api/interact",
        data=json.dumps({
            "text": text,
            "session_id": session_id,
            "modality": "TEXT",
            "source_id": "world_knowledge_flood",
        }).encode(),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.load(resp)
        except Exception as exc:  # noqa: BLE001 — flood must continue through transient locks
            if attempt == 3:
                raise
            time.sleep(0.4 * (attempt + 1))
            req = urllib.request.Request(
                f"{base}/api/interact",
                data=json.dumps({
                    "text": text,
                    "session_id": session_id,
                    "modality": "TEXT",
                    "source_id": "world_knowledge_flood",
                }).encode(),
                headers={"Content-Type": "application/json"},
                method="POST",
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8767)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--session-id", default="world_knowledge_flood")
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    rng = random.Random(args.seed)
    turns = _build(rng)

    out_dir = Path(args.out) if args.out else Path(
        "/Users/ezanakavuma/Desktop/Lab/project-genesis-review/research/"
        "genesis_v2_development/runs/world_knowledge_flood"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    journal = out_dir / "journal.jsonl"
    meta = {
        "started_at": time.time(),
        "turns": len(turns),
        "port": args.port,
        "seed": args.seed,
        "session_id": args.session_id,
    }
    (out_dir / "RUN_META.json").write_text(json.dumps(meta, indent=2))

    asks = 0
    hits = 0
    teaches = 0
    errors = 0
    t0 = time.time()
    with journal.open("w") as jf:
        for i, step in enumerate(turns, 1):
            try:
                payload = post_interact(base, step["text"], args.session_id)
            except Exception as exc:  # noqa: BLE001
                errors += 1
                row = {"i": i, "error": str(exc), "text": step["text"], "tag": step.get("tag")}
                jf.write(json.dumps(row) + "\n")
                continue
            resp = payload.get("response") or {}
            text = str(resp.get("text") or "")
            unc = str(resp.get("uncertainty") or "")
            if step["kind"] == "teach":
                teaches += 1
            else:
                asks += 1
                expect = step.get("expect")
                if expect and expect.lower() in text.lower():
                    hits += 1
                elif not expect and unc not in {"missing", "missing_interpretation", "unparsed", "unknown"}:
                    hits += 1
            if i % 100 == 0 or i == len(turns):
                print(
                    f"[{i}/{len(turns)}] teaches={teaches} asks={asks} hits={hits} "
                    f"errors={errors} elapsed={time.time()-t0:.1f}s",
                    flush=True,
                )
            jf.write(json.dumps({
                "i": i, "kind": step["kind"], "tag": step.get("tag"),
                "text": step["text"], "reply": text[:240], "uncertainty": unc,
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
    (out_dir / "RUN_FINAL.json").write_text(json.dumps(final, indent=2))
    print(json.dumps(final, indent=2))


if __name__ == "__main__":
    main()
