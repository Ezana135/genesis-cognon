# Genesis Cognon — typed Cognon-unit mind

**Public research code** for the Cognon Genesis candidate: every durable map unit is a typed **Cognon** (an acquired predictive / relational program), not a spike cell. You teach relations; the mind mints Cognons; asks fire the Cognons that answer.

Sibling project (different architecture): [`genesis-snn`](https://github.com/Ezana135/genesis-snn) — sparse-spike developmental sheet + firing map.

---

## What this is

Cognon is a **teach → acquire → fire** mind substrate:

| Piece | Role |
|--------|------|
| **Cognon** | Typed unit: inputs/outputs, expression, evidence, uncertainty, applicability |
| **Concept store** | Labels + relations (`MEANS`, `IS_A`, `CAUSES`, `USED_FOR`, …) |
| **Relation Cognons** | Edge + kind Cognons minted from experience (incl. transitive kinds) |
| **Activation / gaps** | Ask “what is life?” → related structure lights; unknown → hypothesis + pursuit |
| **Research broker** | Explicit public URL / fixture reads (evidence, not “the model knows”) |
| **Talk + Cognon map** | Conversation UI with 3D Cognon-unit graph |

There is **no hidden LLM** answering chat. The parser is a supplied grammar; intelligence is claimed only as **acquired structure**.

### Cognon-as-unit mode

Run with `--cognon-units` so the map shows **only Cognons** (edge / kind / hypothesis). Fire = use/predict. This is the anti-larp path relative to painting concepts onto an unrelated SNN sphere.

---

## How it differs from SNN Genesis

| | **genesis-cognon** (this repo) | **genesis-snn** |
|--|-------------------------------|-----------------|
| Unit of mind | Typed **Cognon** | Spike cell / synapse sheet |
| Learning | Teach facts/relations → mint & revise Cognons | STDP-like adaptation + turnover in a fixed sheet |
| Asking | Activation + Cognon path / IS_A chains | Encounter/templates + spike dynamics |
| Default demo port | `:8768` | `:8765` |
| Persistence | SQLite | `state.npz` |

Use Cognon when you care about **inspectable acquired programs** and relation transfer. Use SNN when you care about a **living spike fabric** and developmental map.

---

## Quick start

Requires **Python 3.11+** (3.12 recommended) and NumPy.

```bash
git clone https://github.com/Ezana135/genesis-cognon.git
cd genesis-cognon
python3.12 -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install .

mkdir -p cognon_v1/data
python -u -m cognon_v1.app --host 127.0.0.1 --port 8768 \
  --db cognon_v1/data/cognon_mind.sqlite \
  --cognon-units
```

Open **http://127.0.0.1:8768/mind** (full URL with port).

Fresh clones start an empty SQLite mind — no personal teaching logs ship in this repo.

### Example interaction

```text
you:  A cat is a mammal.
mind: Got it — cat is a mammal.

you:  what is a cat?
mind: cat is a mammal.

you:  look up https://plato.stanford.edu/entries/epistemology/
mind: saves a source excerpt as evidence (not verified truth)
```

Optional engineer seed (bulk fabric teach, not overnight self-teach):

```bash
python -u cognon_v1/scripts/engineer_seed_smart.py http://127.0.0.1:8768
```

---

## Layout

```
cognon_v1/
  app.py              # HTTP app
  core/               # interact, cognon_units, substrate, world_fabric, research_broker, …
  static/             # Talk + Cognon map UI
  scripts/            # engineer seed helpers
  evaluation/         # examiners / teachers (lab)
  tests/
  data/               # local SQLite (gitignored) + research fixtures
```

---

## Honesty / non-claims

- **Not** ChatGPT-level conversation  
- **Not** general scene understanding by default  
- **Not** autonomous AGI or subjective experience  
- Network research is **opt-in per request** (public URL), fixture-first by default  
- Do not commit personal `*.sqlite` mind DBs  

---

## What is *not* in this repo

- No live personal mind state (`state.npz` / SQLite brains)
- No API keys, tokens, or `.env` files
- No local absolute paths from a private lab machine
- Copyright name is the public author only

Anyone cloning gets a fresh local mind on first run.

## License

MIT — see [LICENSE](LICENSE).
