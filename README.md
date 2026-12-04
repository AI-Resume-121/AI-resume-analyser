# AI Resume Analyzer and Job Matching Platform

Extracts structured data from resumes and job descriptions with a fine-tuned
small language model, then scores candidate–vacancy fit deterministically and
explains the gap.

Two-student B.Tech CSE final-year project. The research question is narrow and
measurable: **does fine-tuning a 0.5B–1.5B model beat prompting it for
structured extraction, and how much of that gain survives on text its teacher
did not write?**

---

## What works now

The Streamlit app accepts pasted text or PDF/DOCX/TXT, extracts skills, shows
matched and missing evidence, and offers suggestions. The full app combines
weighted skill coverage and optional MiniLM similarity (0.7 / 0.3 by default);
required and preferred skills weigh 1.0 and 0.5. These weights are design
choices, not a validated hiring score. See [D27](docs/decisions.md#d27-app-scoring-and-weighting-defaults-are-untuned-design-choices).

The extractor comparison and tagger-v2 validation are recorded separately
from serving. D26 is the frozen test protocol; D28 is a validation-only
tagger variant, outside that rule. This README does not claim a held-out
test result or a public deployment.

### Run the local demo (PowerShell)

From a full checkout, with Python 3.11 installed:

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements/demo.txt
$env:APP_OFFLINE_DEMO = "true"
.venv\Scripts\python.exe -m streamlit run app/ui/streamlit_app.py --server.address 127.0.0.1
```

The initial package install needs internet access. After that, the demo uses
the checked-in rule taxonomy and conditional suggestion templates. It does
not need a gateway key, checkpoint, training corpus, or MiniLM download.
Keep `data/taxonomy/dev_seed_skills.csv` and `data/taxonomy/aliases.yaml` in
the checkout. The rule vocabulary is limited; this is not an evaluation run.

Select **Paste text**. Try a résumé containing `Skills: Python, SQL, Docker`
and a job description with separate lines for `Required: Python, SQL, Kafka`
and `Nice to have: Docker`. Tick local processing consent and choose
**Analyse**. On the checked-in seed vocabulary, Kafka is missing and the
weighted coverage is 2.5 / 3.5 (about 71%). The score is explicitly labelled
as skill coverage only; semantic similarity displays “n/a”.

To return to the full app, stop Streamlit, remove the flag with
`Remove-Item Env:APP_OFFLINE_DEMO`, and restart from the full serving setup.

---

## Why the data work is most of the project

Training data is generated rather than scraped, which creates the project's
central methodological risk: **a model graded by its own teacher measures
agreement, not correctness.** The defences are built into the generators, and
they are the part of this repository worth reading.

- **Labels by construction, not interpretation.** The templated generator
  records each skill's character offset *as it writes it*. The label is a
  by-product of generation.
- **The model is never asked to count characters.** It quotes evidence
  verbatim; offsets are found locally by search. A quote absent from the
  document rejects the example outright.
- **The test set is paired across two model families.** A *blueprint* fixes the
  facts (skills, role, dates, derived `experience_years`); two different models
  each write a document expressing exactly those facts. Same gold labels,
  different prose, so the per-blueprint F1 difference isolates author style
  from task difficulty.
- **Held-out vocabulary is never trained on.** Companies, roles, headings and
  bullet wording are partitioned into disjoint pools; the split script raises
  rather than leak them.
- **Splits freeze once.** Re-splitting after results exist would silently
  invalidate them, so the script refuses to overwrite a manifest.
- **The real-CV column is the honest check.** 25 hand-labelled Djinni CVs are
  the only non-LLM-authored text in the evaluation, labelled unanchored (no
  extractor pre-fill) so they do not bias the comparison they exist to make.

Most of these started as a bug or a near-miss. `docs/decisions.md` records 18
of them with the alternative that was rejected and why.

---

## Dataset

| Source | Count | Label source |
|---|---|---|
| Templated synthetic | 450 | `by_construction` |
| Free-written synthetic (train/val) | 160 | `model_prefilled` → needs human review |
| Free-written synthetic (test, 15 paired blueprints × 2 models) | 30 | `by_construction` → needs human review |
| Djinni real — job descriptions | 141,897 rows | not needed yet |
| Djinni real — CVs | 25 sampled | awaiting hand labels |

This table describes the early dataset plan. See D26 in [decisions](docs/decisions.md) for the frozen evaluation protocol and pinned artifacts.
Every record carries a `provenance` block naming its generation method, its
label source, and whether a human has verified it. Nothing is implicitly
trusted. Full detail in [`data/DATASET.md`](data/DATASET.md).

Public resume datasets on Hugging Face were mostly rejected: a permissive
licence tag states what an uploader *claimed*, not what they had the right to
grant, and most are re-uploads of scraped real resumes. The Djinni corpus was
accepted on provenance — supplied by the platform that holds it, anonymised
before release, described in a peer-reviewed paper (UNLP @ LREC-COLING 2024).
That anonymisation was then verified by measurement rather than trusted, and
every Djinni document is scrubbed regardless.

---

## Setup

Requires **Python 3.11** — the ML stack publishes wheels for older interpreters
first, and newer ones fall back to compiling from source.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
python -m spacy download en_core_web_sm

git config core.hooksPath .githooks     # activates the privacy guard - do this
Copy-Item .env.example .env             # then fill in
```

`core.hooksPath` matters: hooks are not cloned, so the pre-commit guard is
inert until you enable it per clone.

Dependencies are split by environment because the needs are incompatible:
`requirements/base.txt` (shared, no torch), `dev.txt`, `eval.txt`, and
`serve.txt` (CPU tagger and MiniLM), and `demo.txt` (rule-only Streamlit).
GPU training dependencies live in `training/requirements.txt`.

### Tests

```powershell
python -m pytest
```

Markers gate anything needing external resources: `slow`, `needs_esco`,
`needs_djinni`, `needs_gateway`.

---

## Layout

```
app/
  core/        settings (validated: alpha + beta must equal 1.0), logging
  parsing/     PDF/DOCX/TXT extraction, normalisation, PII scrubbing, segmentation
  skills/      taxonomy, alias map, concept resolver, evidence matching
  ui/          Streamlit interface
  service.py  extraction orchestration, scoring and suggestions
  llm/         extraction schema - the contract between both students' tracks
data/
  gen/         generators (templated, free-form, paired), splits, spend ledger
  instruct/    generated examples and review checklist
  taxonomy/    curated IT seed list and aliases
docs/
  decisions.md       design decisions and experiment protocols
  viva/              examiner Q&A per phase
training/            tagger training and evaluation code
scripts/             repo audit, PII scan, label review tool, spend planning
tests/               unit and integration tests
```

---

## Privacy and cost guards

Real resumes and credentials never enter the repository, and this is enforced
in code rather than by convention:

- **`.githooks/pre-commit`** blocks `.env*` (except the example), anything
  under `data/private/`, `data/external/` or `data/taxonomy/esco/`, model
  weights, any `.pdf`/`.docx`, files over 5 MB, and added lines matching secret
  shapes. It reports hits as `path:line` and never echoes the matched text, so
  a blocked secret does not land in terminal scrollback or a screen share.
- **`scripts/audit_repo.py`** is the slower companion: emails, phone numbers,
  identity terms and verbatim overlap with the private corpus, across the
  worktree or all of history.
- **Generation is restricted to `deepseek/*` in code.** The gateway also routes
  Anthropic and OpenAI models, whose terms forbid training on outputs;
  DeepSeek's §4.2(3) explicitly permits it. A convention is too easy to forget
  while swapping models.
- **Spend is capped on a cumulative, append-only ledger in INR**, priced
  pessimistically and rounded up, so re-running a script after a crash cannot
  restart the count from zero. Ceiling: INR 50 for the whole project.

During this demo nothing is sent to a model API. In full-app mode a separate
consent control governs sending scrubbed inputs to the API.

### In the running app

- **Consent first.** Nothing is analysed until the user ticks the consent box.
  A second, separate box allows the LLM backend. Without it no LLM call is
  made, and extraction uses the local tagger or rule matcher.
- **Only a scrubbed copy is sent.** Emails, phone numbers, URLs and similar
  details are removed before any API call. Suggestions send only the gap
  skills, the JD lines asking for them and the matched skills' resume quotes,
  all scrubbed.
- **Nothing is stored.** Uploads are parsed in memory and dropped. The one
  log line per analysis carries a request id, counts and timings.
- **Input limits:** 5 MB, 10 PDF pages, 40,000 resume characters and 20,000
  JD characters. A PDF with no text layer gets a clear error asking for a
  text-based file.
- **Spend caps** (all `APP_*` environment variables, `app/llm/guard.py`):
  - a daily INR cap per UTC day (`APP_DAILY_CAP_INR`, default 5);
  - a per-session cap on LLM calls (`APP_SESSION_CALL_CAP`, default 8);
  - a cap on concurrent calls (`APP_LLM_CONCURRENCY`, default 2), above which
    calls are refused rather than queued.

  When a cap is reached the app falls back to the local extractor and
  template suggestions, and says so.

  **A restart can reset the ledger.** The daily spend is written to a
  ledger file per UTC day under `APP_LEDGER_DIR`. On a host whose disk does
  not survive restarts (a Hugging Face Space without persistent storage, for
  example), a restart starts that file again from zero. So the cap is also
  enforced in memory, and a call must fit under both counts. The memory count
  holds the cap if the ledger is lost while the process runs. The ledger holds
  it across restarts when the disk survives.

  Neither survives a restart on an ephemeral disk. A restart can therefore
  allow up to one more day's cap. The provider-side spending limit on the API
  key remains the hard backstop.

---

## Third-party data attribution

### ESCO

Skill concepts come from the **European Skills, Competences, Qualifications and
Occupations (ESCO)** classification, version 1.2.1, English, published by the
European Commission: <https://esco.ec.europa.eu/>

ESCO is used under the European Commission's terms for ESCO re-use. The
classification is the Commission's work, not this project's; no endorsement by
the European Commission of this project is implied, and any errors in how the
concepts are applied here are ours.

`skills_en.csv` is **not redistributed in this repository**. Accepting the
licence is part of the download, so the file must be obtained from the link
above and placed at `data/taxonomy/esco/skills_en.csv`, which is gitignored and
dockerignored. 13,960 released concepts carrying 100,650 labels are loaded.

Labels are passed through this project's text normaliser on load, so 50 labels
containing a curly apostrophe, superscript digit or U+2010 hyphen are stored in
normalised form. The concepts and their identifiers are otherwise unaltered.

ESCO alone does not cover the concrete tool names resumes are full of - it has
no label for Jira, Django, Docker, Kubernetes or scikit-learn - so it is
combined with a small hand-written seed vocabulary. **Only ESCO-backed concepts
are marked reportable**, and any figure described as ESCO-based is computed over
those concepts only (`Skill.is_reportable`). The seed concepts are ours and are
not attributable to ESCO.

### Other sources

The resume corpus and job-posting data used for evaluation are recorded with
their own licences and provenance in [`data/DATASET.md`](data/DATASET.md).

## Licence

**Not yet decided — all rights reserved.** No permission is granted to copy,
modify or redistribute this code until a licence is added to
[`LICENSE`](LICENSE).

AI assistance is recorded phase by phase in
[`AI_DISCLOSURE.md`](AI_DISCLOSURE.md); assisted commits carry a
`Co-Authored-By` trailer. Using an assistant does not transfer responsibility
for the result.

## Contributing

Module ownership, the two parallel tracks and commit conventions are in
[`CONTRIBUTIONS.md`](CONTRIBUTIONS.md). Each student commits their own work
from their own clone, so the history reflects who did what.
