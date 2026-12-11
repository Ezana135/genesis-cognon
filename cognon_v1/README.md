# Genesis Cognon application

Genesis is a local experimental learning system. Its acquired state contains
executable numeric programs, wording constructions, concepts, relations, and
visual examples. The source supplies the grammar, inference rules, search
procedure, feature extraction, and renderers. There is no hidden LLM or external
model answering conversations.

This version repairs the learning and interaction paths. It does **not** claim
ChatGPT-level capability, unrestricted language, general scene understanding,
autonomous scientific discovery, or subjective experience.

## Install and open

From the repository root, using Python 3.11 or newer:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python -m pytest -q
.venv/bin/python -m cognon_v1.app --port 8766 --backup-existing
```

Open <http://127.0.0.1:8766/>. Conversation is the main page; `/inspect` shows the
actual acquired programs, dependencies, premises, and resource measurements.
Static assets are local; the page no longer downloads a 3D graph library.

The default database remains `experiments/cognon_v1/data/cognon_v1.sqlite`.
`--backup-existing` creates a consistent SQLite backup **before** opening or
upgrading it. Backups are under that database's sibling `backups/` directory.
The sparse-spike Genesis SNN candidate is a separate repository (`genesis-snn`) with its own local state.
Do not merge its NPZ checkpoint into this database.

For an isolated review without touching an existing mind:

```bash
.venv/bin/python -m cognon_v1.app --port 8767 --db experiments/cognon_v1/data/review.sqlite
```

Use a different port if another app is already listening. Do not run two versions
against the same database at once. Stop the old foreground app before reusing its
port or state. No launcher, keepalive, scheduled task, overnight worker, or
recurring workflow is installed, started, or changed by these commands.

## Try an actual learning conversation

Enter these as separate messages. They are examples of supported behavior, not
answers hardcoded for these particular names.

### Facts, inference, and correction

```text
A lumil is a tool. A tool is red. A tool is round.
Is lumil red?
Actually, lumil is not red.
Is lumil red?
Is lumil round?
Is lumil blue?
```

The first question is supported by the acquired taxonomy and property. The
correction provides an explicit exception. Round stays supported. Blue remains
unknown. Each answer's Evidence disclosure identifies the premises it used.
Conflicting claims from different sources stay visible rather than silently
replacing each other.

### Teach unfamiliar wording

```text
Teach wording "Mira shelters Pebble" means "Pebble is inside Mira"
Teach wording "Noor shelters Gem" means "Gem is inside Noor"
Harbor shelters Opal
Is Opal inside Harbor?
```

The new construction learns the argument order from confirmed pairs. One example
is retained as an example; varying evidence is needed before a reusable pattern
is promoted. If acquired patterns disagree, Genesis asks for clarification.
The UI's **More → Teach a phrase** form supplies the same structured meaning.
This is bounded construction learning, not general English understanding.

### Learn a numeric relationship

```text
when v is 1, y is 3
when v is 2, y is 6
what is y when v is 17
when v is 17, y is 51
```

The queried prediction is committed before the later outcome. Teaching the first
examples is recorded as already supplied evidence, not mislabeled as a future
prediction. Conversations have their own numeric bindings. The structured solve
API asks for a rule/domain when multiple numeric tasks could apply; it never
silently uses the most recently learned formula.

Program search has a supplied finite grammar and bounded candidate/time budget.
An exact fit is conditional on that scope. New examples can contradict it.
Repeated equivalent programs extend evidence and versions without adding more
units. Structural abstractions can reuse acquired executable subprograms for a
later task.

### Images and expression

Use **Image** to provide PNG, JPEG, or WebP bytes. Add a label to teach an example;
leave it blank to compare with prior labeled examples. The image channel uses
supplied RGB/spatial descriptors and learned exemplars. A match means visual
similarity; it does not establish object identity or scene comprehension.
Ambiguous and unfamiliar images remain unresolved. A label is shared with concept
memory, so you can also teach it properties in conversation.

Camera captures one reviewed snapshot only after permission. It is not an
implemented live wave recognizer. Raw submitted image bytes are retained locally
beside the database in `<database-stem>_assets/`; base64 is not copied into chat
history. Both SQLite and default image evidence directories are ignored by git.

```text
A dax is a square. A dax is red.
draw dax
Actually, dax is blue.
draw dax
compose a melody with 6 notes at 120 bpm descending
```

Drawing parameters come from the request or acquired relations. Unsupported
objects ask for missing shape/colour information. Music uses a supplied bounded
note generator with actual tempo, direction, and note-count control; it is not a
learned general composer. Playback starts only when you press Play.

Dictation is offered only where an available **local** browser speech engine is
reported. Local speech synthesis is optional. Hardware permissions and actual
voice/camera operation must be checked on the target Mac; the repository tests do
not certify those devices or browsers.

### Read a source

Use **More → Read a source URL**, or explicitly ask `read https://...` in chat.
The reader fetches one public HTTP(S) URL, extracts text, and saves the source,
retrieval time, content hash, and excerpt as a source-reported claim. It does not
execute webpage instructions, treat an excerpt as verified truth, or crawl
additional pages. There is no configured general search engine.

Network reads require the explicit request path. Fixtures remain labeled
`fixture`; live transport uses `public_url`. Private addresses, mixed
public/private DNS answers, credential URLs, unsafe redirects, oversized
responses, and time/byte budget overruns are rejected. Transport connects to the
validated address with original-host TLS verification. Failures are shown.

## Evidence and recovery

- Interaction evidence, acquired updates, traces, and saved turns use one
  transaction; failures restore in-memory state as well as SQLite.
- History, learned constructions, numeric bindings, and pending predictions
  survive process restart.
- `E:...` hashes the actual engine source, Python version, and relevant installed
  dependencies. `L:...` hashes acquired contents. Asking a question is not itself
  evidence of learning.
- `GET /api/evidence/<id>` returns an actual event. Historical imported turns
  whose old engine/revision was never recorded say `unrecorded_legacy`.
- Existing historical `DIFFERENT_FROM` claims are not automatically rewritten
  into negative membership. The earlier parser could confuse those meanings;
  inspect/correct such claims from their original evidence.
- The code does not erase an old mind to make tests pass. Existing duplicate
  legacy units are not claimed to have been removed from an unavailable live DB;
  new equivalent learning is consolidated and abstraction aliases are retained.

To roll back, stop the foreground app, check out the previous source revision,
and open a copy of the pre-open backup with `--db`. Keep the current DB and image
asset directory for review; do not overwrite the only copy of either.

## Verification and performance scope

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m cognon_v1.evaluation.program_reuse
```

The program-reuse evaluation is a manual, bounded, fixed-source comparison. It
reports experienced, fresh, acquired-operator-disabled, and exact-input-memory
conditions; failures remain in the denominator. The three hand-designed numeric
cases are a development cohort, not an independent general-intelligence test.
Previous training cost is disclosed separately. Ordinary passing tests mean the
implemented contracts hold on the tested cases, not that Genesis is a human-level
partner.

Requests have an 8 MiB body limit; image inputs a 5 MiB / 16-million-pixel limit;
public responses a 5 MiB limit and at most a ten-second deadline. Numeric search
shares one candidate/time budget and rejects unbounded numeric representations
before allocation. The existing resource supervisor reports process peak RSS and
session/byte limits. These are bounded-work safeguards, not a measured guarantee
of aggregate Mac CPU, temperature, battery, or total machine memory usage.

See [the change and verification report](../../research/genesis_v2_development/LEARNING_INTEGRATION_REPORT.md)
for observed results, source revisions, and what could not be verified in the
build environment.
