# AI Resume Analyzer and Job Matching Platform

Extracts structured data from resumes and job descriptions with a fine-tuned
small language model, then scores candidate–vacancy fit deterministically and
explains the gap.

Two-student B.Tech CSE final-year project. The research question is narrow and
measurable: **does fine-tuning a 0.5B–1.5B model beat prompting it for
structured extraction, and how much of that gain survives on text its teacher
did not write?**

---

## Status

**Phase 1 of 10 — data foundation.** Work happens on `phase-1-data`; `main`
holds merged phases.

| Phase | Scope | State |
|---|---|---|
| 0 | Environment, model/dataset licence recon | ✅ merged |
| 1 | Parsing, taxonomy, schema, dataset generation | 🔄 in progress |
| 2 | Evaluation harness | ⬜ |
| 3 | Rule and prompting baselines | ⬜ |
| 4 | QLoRA fine-tuning, size ablation | ⬜ |
| 5–6 | Matching, gap analysis, suggestions | ⬜ |
| 7–9 | API, frontend, deployment | ⬜ |
| 10 | Write-up and final AI disclosure | ⬜ |

**Implemented today:** document parsing with PII scrubbing, the skill taxonomy
and alias resolver, the extraction schema, and the dataset generators.
349 tests pass.

**Not built yet:** the model itself, the evaluation harness, matching, the API
and the frontend. `app/api/`, `app/db/`, `app/matching/`, `app/gap/`,
`app/suggestions/` and `eval/` are empty placeholders. No scores are reported
anywhere in this repository yet, by design — the splits are not frozen.

---

## How it is meant to work

```
resume / JD  →  parse + scrub PII  →  segment sections
                                            ↓
                              fine-tuned LLM → strict JSON
                                            ↓
                      skills resolved against the taxonomy
                                            ↓
              match score = 0.6 · weighted skill overlap
                          + 0.4 · section-embedding cosine
                                            ↓
                              gap analysis + suggestions
```

Two properties are deliberate:

- **The score never depends on an LLM.** Extraction is learned; scoring is
  arithmetic over resolved skill IDs and embeddings. A model outage degrades
  extraction quality, not the score's existence. LLM extraction is opt-in and
  off by default (`APP_LLM_ENABLED=false`).
- **Must-have and nice-to-have skills are weighted differently** (1.0 vs 0.4),
  because missing a required skill is not the same as missing a bonus one.

Target models are Qwen2.5-0.5B and 1.5B — Apache-2.0, unlike the 3B in the same
family — trained with 4-bit QLoRA on a free Colab/Kaggle GPU and quantised to
GGUF so they can be served on a free CPU host. Embeddings use
`all-MiniLM-L6-v2`, chunked by section because its 256-token limit silently
truncates a whole resume.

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

Splits are **not yet frozen**; hand verification of the test half comes first.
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
`serve.txt` (Linux/Docker, `llama-cpp-python`). GPU training dependencies live
in `training/requirements.txt` and are never installed locally.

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
  llm/         extraction schema - the contract between both students' tracks
data/
  gen/         generators (templated, free-form, paired), splits, spend ledger
  instruct/    generated examples and review checklist
  taxonomy/    curated IT seed list and aliases
docs/
  decisions.md       18 design decisions, each with the rejected alternative
  viva/              examiner Q&A per phase
scripts/             repo audit, PII scan, label review tool, spend planning
tests/               349 tests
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

In development, only synthetic text is ever sent to an API, and no real
resume leaves the machine.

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
