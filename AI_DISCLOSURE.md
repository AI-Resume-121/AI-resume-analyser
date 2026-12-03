# AI disclosure

A record of where AI systems contributed to this project. Kept current phase by
phase; the template sections at the end are completed in Phase 10.

## 1. AI-generated content inside the product

DeepSeek's terms (§8.1, as applied upstream) require telling end users that
AI-generated output may contain errors. The Streamlit UI shows a notice on every
page where model-generated text (suggestion rewrites) appears. The **match score
is deterministic and contains no AI-generated component**.

## 2. Synthetic training data

| Batch | Produced by | Gateway | Model string returned by API | Date | Status |
|---|---|---|---|---|---|
| Templated, 450 examples | Deterministic Python generator (`data/gen/generate_templated.py`), no model | — | — | 2026-11-18 | generated |
| Free-written, ~150 examples | LLM via gateway (`data/gen/generate_freeform.py`) | AICredits | **not run** — recorded per example from the API response | **not run** | pending credentials |

Every free-written example records the gateway, the model it requested, the
model string the API actually reported, the UTC date and the temperature
(`provenance.generator` in each record). Raw responses are cached and the cache
manifest (`data/gen/cache/MANIFEST.jsonl`) is committed.

**Output rights.** The gateway's Terms of Service do not address training on
outputs; the upstream model's terms (DeepSeek §4.2(3)) explicitly permit it.
Generation is restricted in code to `deepseek/*` models. The gap is documented
in `docs/aicredits_rights_query.md`.

**Labels.** Free-written labels are model-proposed (`model_prefilled`) and are
not ground truth until hand-corrected. Only the hand-verified test split backs
a reported number.

## 3. AI coding assistance

The codebase, tests, data templates, the development seed skill list, the alias
map, and the documentation were drafted with Claude Code (Anthropic), under the
project owner's direction, with each phase reviewed and approved before the next
began. Where the assistant produced something that turned out wrong, the
correction is recorded in `docs/decisions.md` rather than silently fixed.

## 4. Things AI was NOT used for

- Hand-verification of test labels (project owner only).
- Labelling the 25 real Djinni CVs (project owner only).
- Any reported metric: every number in `eval/results.md` is produced by a
  committed script from committed or reproducible data.
- Processing real resumes through any external API: none is ever sent.

## 5. Third-party classifications used as ground truth

Skill concepts are not invented by this project or by a model. They come from
the **ESCO** classification v1.2.1 (English), published by the European
Commission at <https://esco.ec.europa.eu/>, used under the Commission's terms
for ESCO re-use, with no endorsement by the Commission implied.

This matters for a disclosure document because it bounds what the system can
be said to know. The taxonomy is a human-curated classification, so a skill the
system reports is a skill ESCO (or our small seed vocabulary) already contains:
the system recognises concepts, it does not discover them. Where it reports a
concept the classification lacks, that concept comes from our hand-written seed
list and is marked **not reportable**, so it can never be presented as an
ESCO-grounded result.

`skills_en.csv` is not redistributed here; it is downloaded under its own
licence to a gitignored path. ESCO labels are stored in normalised form (50 of
100,650 contain characters our normaliser rewrites); identifiers and concepts
are otherwise unaltered.

## 6. To complete in Phase 10

- [ ] Final model strings and dates for the free-written batch
- [ ] Fine-tuning: base model, adapter, training platform
- [ ] Any LLM-generated suggestion text and how it is grounded
- [ ] Student declaration of own contribution (see `CONTRIBUTIONS.md`)
