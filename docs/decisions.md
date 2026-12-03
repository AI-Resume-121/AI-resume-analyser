# Design decisions

Short records of choices that a reviewer might reasonably question. Each states
the decision, the alternative rejected, and why.

## D1. Generation is restricted to `deepseek/*` models

The LLM gateway routes to many providers. Only DeepSeek's terms explicitly
permit training other models on outputs; Anthropic's and OpenAI's prohibit it.
Enforced in code (`GatewaySettings.assert_generation_allowed`), not by
convention. See `docs/aicredits_rights_query.md` for the gateway-level gap.

## D2. The model never computes character offsets

Language models cannot count characters reliably. The generator asks for a
verbatim evidence *quote*, and offsets are computed locally by search
(`data/gen/spans.py`). A quote that is not found rejects the example. Asking
the model for offsets would produce confidently wrong numbers that look valid.

## D3. Humans edit evidence text, not offsets

The review tool (`scripts/review_labels.py`) exposes quotes and recomputes
offsets on apply. Hand-maintained offsets would be the likeliest source of
silent label errors.

## D4. Generation vocabulary is the curated IT list, not ESCO

ESCO has ~13,900 skills across all occupations ("manage livestock", "sew
garments"). Sampling it at random would produce absurd IT resumes. The
templated generator draws from the hand-curated IT seed list plus the alias
map. This is a choice of *document vocabulary* only: no reported number comes
from the seed taxonomy. The rule baseline uses ESCO, and evaluation matches on
alias-resolved canonical names, so a seed skill ESCO lacks counts honestly as
an ESCO coverage miss.

## D5. Gold `canonical_id` is re-resolved, never trusted

Taxonomy IDs change when ESCO replaces the seed (`seed:python` becomes an ESCO
URI). Stored labels keep the skill *name* and evidence as the stable truth;
IDs are re-resolved against the active taxonomy on review and at evaluation
time. For the same reason, fine-tuning targets will strip `canonical_id`
(Phase 4): the LLM emits names, and IDs are resolved deterministically after
generation. The model should not memorise URIs.

## D6. Test split by quota, held-out never trained on

Test = 30 free-written + 30 held-out-template examples, so each results column
rests on ~30 documents. Held-out templates use vocabulary withheld from
training; any not used in test go to validation, never to training. Enforced
in `data/gen/make_splits.py` and tested.

## D7. Splits are frozen once

`make_splits` refuses to overwrite an existing manifest without `--force`.
Re-splitting after results exist would silently invalidate them. Content
hashes cover document text only, so label review cannot change them.

## D8. Phone detection requires a positive signal

A permissive "digits-separator-digits" phone pattern also matched date ranges
like `2022-2024`. Scrubbing those would destroy the evidence
`experience_years` is derived from. The pattern now requires a country code, a
parenthesised area code, or 10–12 unbroken digits.

## D9. Photo detection requires context

Found by the Djinni PII scan: bare "photo" matched skill phrases on design CVs
("photo editing"). All 19 hits in a 2,000-CV sample were false positives; the
rule now requires "attached", "passport-size", "headshot" or similar.

## D10. Real CVs are labelled unanchored

The ~25 Djinni CVs start with empty skill lists. Pre-filling from any extractor
would anchor the labeller toward that extractor and bias the comparison these
labels exist to make.

## D11. Constrained JSON decoding: not used (future work)

Grammar-constrained decoding (e.g. `outlines`, `lm-format-enforcer`) would push
JSON validity toward 100% for every system. JSON validity is one of the
comparison metrics between prompting and fine-tuning, so constraining decoding
would erase a difference the project is trying to measure. Measured raw
validity is reported instead; constrained decoding is recorded as future work
for production hardening.

## D12. A pre-commit hook enforces the privacy rules

`.gitignore` protects against accident, not against `git add -f` or a path no
rule anticipated. `.githooks/pre-commit` is a second, independent check that
runs on the staged set and blocks:

- any `.env*` file except `.env.example`;
- anything under `data/private/`, `data/external/` or `data/taxonomy/esco/`;
- model weights (`.gguf`, `.safetensors`, `.bin`, `.pt`, `.pth`, `.ckpt`, `.onnx`);
- `.pdf` / `.docx` / `.doc` anywhere in the tree;
- files over 5 MB;
- added lines matching secret shapes (`sk-…`, `hf_…`, `ghp_…`, AWS keys,
  `Bearer …`, PEM private keys, or an assignment to a known key variable).

It is activated per clone — hooks are not cloned — with:

    git config core.hooksPath .githooks

Two deliberate properties. It reports secret hits as `path:line` and never
echoes the matched text, so a blocked secret does not end up in terminal
scrollback or a screen share. And it scans only *added* lines, so it stays
fast on large commits and does not re-flag pre-existing content.

Verified by running each rule against a throwaway repository: all eight
forbidden cases were blocked and three legitimate ones (`.env.example` with
placeholders, the gateway client, the hook's own source) committed cleanly.

`scripts/audit_repo.py` is the broader, slower companion: it also scans for
emails, phone numbers, identity terms and verbatim overlap with the private
resumes, in either the worktree or the whole of history. Real names live in a
mapping file outside the repository and are reported redacted.

## D13. Model weights are never committed

Adapters and GGUF files are published to the Hugging Face Hub or a GitHub
Release and referenced from the README by link. Git stores every version of a
binary forever, so a few hundred megabytes of checkpoints would make the
repository permanently slow to clone. Enforced by `.gitignore` and the hook.

## D14. The free-form test half is paired blueprint renderings

If one model writes the training data, the free-form test documents, and serves
as evaluation row (e), then row (e) is scored on prose in its own style and the
retention ratio F1(d)/F1(e) is inflated.

Generating the test documents with a second model family alone would not fix
it: the test set would then differ from training in author *and* in style at
once, so a score drop could not distinguish "did not generalise beyond the
teacher's style" from "did not generalise to harder text".

So the facts and the prose are separated. A *blueprint*
(`data/gen/blueprints.py`) fixes the skills, role, employment dates, education
and derived `experience_years`. Two models each write a document expressing
exactly those facts. Both renderings carry the same gold skill set and differ
only in wording, so the per-blueprint F1 difference isolates author style.

Consequences enforced in code:

- A rendering that omits any blueprint skill is **rejected**, not relabelled;
  relabelling would make the halves of a pair unequal. If one half is rejected,
  its partner is dropped too, because an unpaired document cannot enter a
  paired analysis.
- Both renderings of a blueprint must land in the same split. One rendering in
  training with its twin in test is near-duplicate contamination that the
  content hash cannot detect, because the wording differs.
- `SPLIT_MANIFEST.json` records `by_renderer` and `blueprint_pairs` per split.

Reported as a **descriptive** gap over ~15 pairs with a paired bootstrap on the
per-blueprint difference — not as a significance claim. n=15 is too small for
one.

Residual bias, stated rather than solved: both renderers are instruction-tuned
LLMs, so neither produces genuinely human-written prose. The real-CV column
(25 hand-labelled Djinni CVs) is the only non-LLM-authored text in the
evaluation, and is the check on that.

## D15. Generation spending is capped in the script

`data/gen/generate_paired.py` tracks token usage reported by the API after
every call and stops as soon as one more average call would breach
`--max-spend-usd`. The cap applies one price to both input and output tokens,
which overestimates - the safe direction for a cap. The default price is
deliberately pessimistic, because a cap computed from a too-low price does not
cap. A pricing mistake therefore costs one call, not the budget.

## D16. Spend is capped on a cumulative ledger, in INR

The API balance is a small prepaid amount (INR 132.85), with a self-imposed
ceiling of INR 50 for the whole project. A per-run cap would not enforce that:
re-running a script after a crash, or running it twice with different
arguments, would each start counting from zero.

So every call is appended to `data/private/spend_ledger.json` (gitignored) and
the limit is checked against the running total. Five choices, all biased toward
underspending:

- **Decimal, rounded up.** Costs are never floats and always round up, so the
  ledger can only overstate what was spent.
- **Worst case before, actual after.** The stop rule prices the next call at
  its maximum possible size (prompt plus the entire output budget), because the
  real size is unknown until the response arrives. An average-sized projection
  can be beaten by one verbose response on the final call.
- **A deliberately high exchange rate.** USD prices convert at 100 INR/USD.
  A *higher* assumed rate yields a *lower* USD allowance, so a rate error
  cannot overspend. The real market rate is lower.
- **Unknown overheads are charged anyway.** INR 0.02 per call covers any
  gateway minimum or markup we cannot see. Defaulting to zero would be the one
  assumption capable of breaching the cap.
- **Corruption raises, never resets.** An unreadable ledger aborts the run.
  Treating it as empty would restart the cumulative count.

Missing usage data is charged at the full output budget: a gateway that reports
no token counts is not assumed to be free. Cached responses are not charged,
because they cost nothing.

`scripts/spend_plan.py` costs the whole plan before any call, under both the
pessimistic default and any gateway-reported price, and proposes a reduced
training count if the plan does not fit.

## D17. If the budget binds, training examples shrink and the paired test set does not

At the pessimistic price the full plan (10 dry-run + 30 paired + 150 training
calls) costs ~INR 78, above the INR 50 cap. The reduction comes entirely from
the training examples: 80 instead of 150 brings it to ~INR 46.

Training data degrades a fine-tune *gradually* - fewer examples means a weaker
adapter, which is a measurable result and an honest one. Cutting the paired test
renderings instead would damage the evaluation itself: 15 pairs is already the
minimum for a paired comparison, and below that the teacher-style gap could not
be estimated at all. A weaker model that is measured correctly is worth more
than a stronger model measured badly.

## D18. Prices are calibrated against the dashboard, not assumed

The pessimistic INR 200/Mtok placeholder was right while nothing was known, and
wrong once something was. After 58 calls the dashboard balance fell from INR
132.85 to INR 132.57: INR 0.28 for 4,583 prompt and 5,268 completion tokens, a
blended INR 28.4/Mtok. The ledger had recorded INR 3.13 for the same calls -
an 11x overstatement, enough to halt generation at a ninth of real capacity.

Planning now uses INR 15 in / 60 out per Mtok: DeepSeek's published flash
rates at the conservative 100 INR/USD. Checked against the bill, these predict
INR 0.385 where INR 0.28 was charged, so they still overestimate by ~37% - the
safe direction, but no longer by an order of magnitude. A test asserts the
calibrated price predicts more than the measured bill.

The 36 entitlement refusals appear unbilled: the total matches token-only
pricing. One observation cannot prove it, so a token per-call overhead of
INR 0.001 is kept as a hedge (1,000 calls add INR 1).

The INR 3.13 already on the ledger is left as recorded rather than rewritten -
an append-only spend record that edits its own history is not a record. It now
acts as a fixed INR 2.85 conservative buffer.

`spend_plan.py` decides on the measured basis when one is supplied and shows
the pessimistic column for reference only.


## D19. C0ldSmi1e/resume-dataset is used local-only, on instructor authorisation

Phase 0 rejected `ahmedheakl/resume-atlas` for a permissive licence tag over
unstated provenance containing real resumes. `C0ldSmi1e/resume-dataset` has the
same shape - `apache-2.0` declared, origin and anonymisation unstated - and is
accepted only because the project owner's instructor authorised it.

Authorisation details are to be recorded verbatim in `data/DATASET.md` once the
project owner supplies the wording; the entry is a placeholder until then,
because words should not be attributed to a third party on inference.

What the authorisation does and does not settle is stated explicitly: it
permits use for the coursework; it does not establish the uploader's right to
grant the licence, and it is not consent from the people in the data.

A 600-document scan measured 1.00% emails, 3.50% phone numbers, 2.17% street
addresses and 1.50% dates of birth - roughly 70x the Djinni phone rate. So the
corpus is treated as containing real personal information:

- it stays under `data/external/` (gitignored, dockerignored), never committed;
- every sampled example carries `provenance.local_only`;
- `app.llm.guards.assert_no_local_only` raises on any attempt to send one to a
  hosted model, because row (e) sends test documents over an API and a
  documented rule would not have stopped it;
- the guard raises instead of filtering, since dropping examples silently would
  move a reported metric's denominator without saying so.

It is reported as its own evaluation column and never merged into the frozen
60-example test split.


## D20. Surrogate substitution, with skills and durations protected

`[REDACTED]` placeholders destroy a resume's shape, so the real corpus is
de-identified by substitution instead: identifiers become consistent invented
values (`app/parsing/surrogate.py`).

The protections exist because the obvious implementation broke things. spaCy
NER tags `Java`, `Spark`, `Jira` and `Django` as PERSON and `Oracle` as NORP,
so substituting whatever NER returns destroys the skill vocabulary the project
measures. It also returned `Engineer, Adobe` as one span and `B.Tech` as an
ORG, so degrees, role words and section headings are protected as well - and an
NER span overlapping protected text is trimmed rather than skipped, since
skipping left the employer name in place.

Dates shift by one whole-year offset per document, never individually:
that is what keeps every interval, and therefore `experience_years`, exactly
unchanged. Surrogates are consistent inside a document and deliberately
inconsistent across documents, because a shared surrogate would relink the two
people it was meant to separate.

Faker was considered and not added. spaCy was already a dependency and
provides the NER; consistent surrogates need a deterministic mapping from a
seed rather than a library RNG, so the dependency would have bought variety at
the cost of reproducibility.

Measured on 20 documents: 88% of detectable identifiers removed, **and at least
one residual in every document**. The figure is an upper bound, because the
second pass uses the same detector families as the first. So substitution does
not change the data's status: it stays `local_only`, and
`provenance.human_cleared` - set only by a person who has read the document -
is what the send guard requires. A test asserts that substitution alone does
not make a document sendable.

## D21. Token classification for extraction, and what it costs

Skill extraction is done by a DistilBERT token classifier over BIO labels
(`training/train_bio.py`), not by prompting a generative model. Each prediction
carries the character span it came from, and the output cannot be malformed.

The cost is explicit: a BIO tagger cannot emit invalid JSON and cannot name a
skill absent from the document, so **JSON-validity rate and hallucinated-skill
rate are trivially perfect for this model and will not be reported for it**.
Both stay meaningful for the prompt-only and few-shot baselines and will be
reported there. This also means the planned "fine-tuned LLM" framing no longer
describes the extractor; that is flagged for the course category requirement
and is not a decision taken here.

Measured: RTX 3050 Laptop, 4 GB. fp16, batch 16, no gradient accumulation
needed (peak 1.50 GiB). 0.274 s/step. Validation exact-span F1 across seeds
11/22/33: **mean 0.8955, sd 0.0036, 95% CI [0.8913, 0.8996]**. The test split
is untouched and still 0/60 human-verified, so there is no accuracy claim yet.

Reported figures are the mean across three seeds and the final epoch, never the
best run or the best epoch, because the maximum of a sample is a biased
estimate and picking the best epoch per seed would leak validation into the
result.

## D22. Evidence spans are narrowed to the mention for BIO labelling

37.4% of train evidence spans are a whole clause, because they were built to
prove grounding rather than to mark an entity: the span for `React.js` was
`"Comfortable with React.js and Node, still learning to enjoy "`. Correct
evidence, wrong granularity - labelling the clause teaches the model the
sentence is the entity, and it left 24.3% of tokens marked as entity with 764
of 5072 spans discarded as overlapping.

Narrowing searches for the skill inside its own evidence span, so the span
still resolves which mention is meant when a skill repeats, and it uses the
canonical matcher from `app/skills/evidence.py` - the same rule as the
hallucination metric. Narrowing is alias-aware, because gold labels are
canonical forms while documents carry surfaces (`Node.js` over `Node`, `CI/CD`
over `CI pipelines`).

Result: alignment 84.9% -> 99.6%, overlap drops 764 -> 20, entity token share
24.3% -> 12.6%. The test split needed no narrowing at all, so narrowing
harmonises train and test rather than skewing them.

Four spans still resist narrowing. One, `res-free-00108:Playwright`, has the
evidence span `"Wrote TSQL queries to seed and verify test data"` and appears
to be a genuine label error. It is in the train split, so it cannot affect the
evaluation, and it is recorded rather than dropped.

## D23. ESCO is unioned with the seed vocabulary, reportability moves per concept

ESCO v1.2.1 is present (13,960 released `KnowledgeSkillCompetence` concepts,
100,650 labels). It is **not** used alone.

ESCO is organised around competences, not products. It carries no label for
Jira, Django, Docker, Kubernetes or scikit-learn, so switching the taxonomy
from the 176-concept seed to ESCO *reduced* matches on a test paragraph from
12 to 7, and silently orphaned the hand-written alias map, whose entries key
off seed preferred labels. Left alone it would also have stopped the surrogate
substituter protecting those tool names, letting NER replace `Django` as if it
were a person - undoing the privacy work in D20.

So `load_combined_taxonomy()` unions them: 13,960 ESCO concepts plus the 126
seed concepts ESCO does not already cover (50 of the 176 were covered, and ESCO
wins every collision). Reportability moved from the taxonomy to the concept:
`Skill.is_reportable` is True only for ESCO-backed concepts, and
`Taxonomy.reportable_skills` is what an ESCO-based figure must be computed
over. `RuleBaseline(..., reportable_only=True)` enforces that, and a test
asserts no `seed:` id can appear in its output.

| | concepts | reportable |
|---|---|---|
| dev seed | 176 | 0 |
| ESCO only | 13,960 | 13,960 |
| **combined** | **14,086** | **13,960** |

ESCO labels are normalised at load. 50 of the 100,650 contain a curly
apostrophe, a superscript digit or a U+2010 hyphen that the document
normaliser rewrites; inserted unnormalised into a generated document they
shift every recorded offset. `Document.assert_normalised` caught this
immediately, which is the whole reason that assertion exists.

## D24. Surface matching is indexed, because ESCO made the naive scan unusable

Asking "does this surface appear?" once per surface is `len(surfaces) x
len(document)`. Fine for 186 seed labels; against ESCO's 99,762 surfaces it
measured **175 s for one document** - about 24 hours for the 490-document
train split. `find_unlabelled` had the same shape at **183 s**.

`app/skills/matcher.py` inverts the loop: the document is tokenised once and
each window of up to 13 tokens is normalised and looked up in a dict, so cost
is `len(document) x 13` with no dependence on taxonomy size. Measured 5.6 ms
per document, a 31,000x reduction; `find_unlabelled` went to 84 ms once its
index is cached.

**The canonical rule is unchanged.** The index only proposes candidate
positions; each is confirmed by `find_evidence`, the same function the dataset
locator and the hallucination metric use. `tests/test_matcher.py` asserts the
indexed and per-surface scans return the same spans, and that every returned
span passes `find_evidence`.

Two honest limits: 96 ESCO surfaces exceed the 13-token cap and are listed in
`SurfaceIndex.skipped_surfaces` rather than dropped silently, and the
equivalence test samples 2,000 surfaces plus every surface occurring in its
fixture, because running the full slow scan it replaces costs 175 s.

## D25. Rule-baseline and surrogate-guard bug fixes (alias table, short surfaces)

*Requested as "D21"; D21 and D22 were already taken (token classification,
span narrowing), so the next free numbers are used.*

These are fixes against documented behaviour, not tuning. Each one made the
baseline or the guard do less than its own docstring promised, and none was
chosen by looking at which setting scored better.

**1. The alias table.** The rule baseline and the surrogate guard both read
aliases from `AliasMap.display_forms_for()`. That method is documented as
*generation-only*: it omits the `matching_only` section on purpose, and it is
keyed by alias target, so a concept whose preferred label differs from the
target (common since ESCO replaced seed labels, D23) gets nothing.

| table | aliases missing of 108 | `matching_only` | target not the preferred label | shorter than 3 chars |
|---|---|---|---|---|
| rule baseline | 35 | 14 | 13 | 8 |
| surrogate guard | 29 | 15 | 14 | - |

On validation, 28 of the oracle baseline's 87 misses were these aliases: the
gold name occurred in the document and `resolve()` knew it, but the surface
table did not.

*Fix.* `display_forms_for()` is **unchanged** and stays generation-only.
`aliases.yaml` records why: when "C plus plus" was generatable, the generator
demanded it verbatim and renderings were rejected; emitting `matching_only`
spellings there would reintroduce that. Instead `AliasMap.matching_forms()`
returns every alias `resolve()` knows, in its original spelling, and both
the baseline and the guard use it. A new module, `app/skills/surfaces.py`,
holds the scorer's surface table and `canonical_key` (moved from
`training/eval_bio.py`, behaviour identical), and the baseline's table is
derived from it, so every baseline surface maps to exactly the key the scorer
would give it. Tests assert all 108 aliases are in the baseline table and the
guard, that every baseline surface agrees with the scorer's key, and that
`display_forms_for()` still excludes `matching_only` spellings.

Four alias targets carry no taxonomy label at all ("dot net", "extract
transform load", "representational state transfer", "structured query
language", 11 aliases). The scorer already gives these a fallback key; the
baseline now emits that same key, so it can be credited for them.

**2. Short surfaces.** `MIN_SURFACE_LENGTH` was 3, on the stated grounds that
short skills are "recovered through the alias map's display forms". On
validation that was false: 20 gold mentions were missed only because their
surface was under 3 characters. The canonical locator already matches short
surfaces case-sensitively (`ML` matches, `ml` does not), which is exactly the
safeguard the filter duplicated. The default is now 1, and a test asserts the
baseline and `find_evidence` return identical spans on a two-letter fixture.
28 surfaces of two characters or fewer are now matched, including noisy ESCO
labels ("IT", "HR", "PR", "RE"); their precision cost is in the figures below,
not filtered away.

**3. Not changed: vocabulary gaps.** "Go" is neither a label nor an alias (the
concept is `seed:golang`, label "Golang"). Adding it would be a vocabulary
edit, not a bug fix, so it was left out and is recorded here.

**Effect on validation** (tagger offsets cached, unchanged; seed mean of 3):

| | before D25 | after D25 |
|---|---|---|
| oracle baseline F1, all 90 docs | 0.8971 | 0.9427 |
| oracle baseline F1, freeform 20 | 0.8150 | 0.8283 |
| oracle baseline recall, all | 0.8881 | 0.9601 |
| union baseline F1, all | 0.7856 | 0.8265 |
| tagger minus oracle, all, by cluster | +0.0617 [+0.0215, +0.0860] | +0.0161 [-0.0004, +0.0351] |
| tagger minus oracle, freeform | +0.0189 [-0.0252, +0.0615] | +0.0056 [-0.0338, +0.0452] |

Pre-fix figures stay in `eval_val_analysis.json` and `eval_val_configs.json`;
post-fix figures are in `eval_val_after_d25.json`. Neither is a decision: the
decision rule is evaluated on the frozen test split after 60/60 human
verification.

*Correction recorded.* An earlier report said the tagger recovers "30-31"
non-taxonomy gold keys per seed. That counted spans; the correct count of
distinct (document, key) pairs is 22-23 per seed, of which 19-20 also occur
in train gold.

## D26. Frozen configurations for the comparison

*Requested as "D22"; renumbered as for D25.*

Everything below is fixed before the frozen test split is scored. Changing any
of it after test scoring would make the test figure a tuned one.

**Code and data identity.** When the configurations were frozen, HEAD was
`4e61031` and the baseline, surface table and LLM-baseline code were not yet
committed, so they were pinned by content hash (sha256, first 16 hex digits).
They are now committed: **HEAD `d9e2cdcc808f104cd4282a1e6979010912c2b9f5`** (`d9e2cdc`, 2026-12-03) is the
last commit before this note.

On that commit, every file in the table below has the recorded content. The
recorded hashes are over this Windows working tree, which `* text=auto`
checks out with CRLF line endings. Git stores LF, so a hash over the
committed blob differs for files with line breaks while the content, compared
ignoring line endings, is identical (checked for all 13 committed rows; the
ESCO CSV is gitignored and pinned by its hash alone).

| file | sha256 (16) |
|---|---|
| `app/skills/rule_baseline.py` | `d9e4010af244f679` |
| `app/skills/surfaces.py` | `45dfbf36b941b202` |
| `app/skills/matcher.py` | `36631d6e62a6fadf` |
| `app/skills/evidence.py` | `79e56dbe87038915` |
| `app/skills/normalizer.py` | `7dff5b2a121e6dcd` |
| `app/skills/taxonomy.py` | `85a7ad6c39aa4fd7` |
| `data/taxonomy/aliases.yaml` | `53c5b52ccb0ff5fd` |
| `data/taxonomy/dev_seed_skills.csv` | `2a2eb76129846e39` |
| `data/taxonomy/esco/skills_en.csv` (ESCO v1.2.1, gitignored) | `d03b10efca94b4bc` |
| `data/instruct/splits/train.jsonl` | `d40510d03a1a8ea4` |
| `data/instruct/splits/val.jsonl` | `d3680adc4c56f6cc` |
| `training/train_bio.py` | `a24859355305175d` |
| `training/bio_dataset.py` | `9080491b248a9753` |
| `training/llm_baseline.py` | `6eae8c00477dc7c9` |

**Verifiable from a clean clone.** The table above is raw bytes of the Windows
working tree. The table below pins the same content with CRLF read as LF, so
it is identical on any OS and on the committed blobs. Recompute it with
`python scripts/verify_freeze.py`. It was produced by
`scripts/verify_freeze.py --derive-lf`, which refuses unless every file's raw
bytes still give the hash recorded above; all 14 did on 2026-12-03.

| file | sha256 (16), CRLF normalised to LF |
|---|---|
| `app/skills/rule_baseline.py` | `9d461b54d5e72be5` |
| `app/skills/surfaces.py` | `22a4831a87dd4d75` |
| `app/skills/matcher.py` | `36631d6e62a6fadf` |
| `app/skills/evidence.py` | `5f7b540242313702` |
| `app/skills/normalizer.py` | `6ea1e52067b07918` |
| `app/skills/taxonomy.py` | `319b501d92c11302` |
| `data/taxonomy/aliases.yaml` | `dde4bc77b07101e8` |
| `data/taxonomy/dev_seed_skills.csv` | `2a2eb76129846e39` |
| `data/taxonomy/esco/skills_en.csv` | `2270e4ac5deedf1a` |
| `data/instruct/splits/train.jsonl` | `d40510d03a1a8ea4` |
| `data/instruct/splits/val.jsonl` | `d3680adc4c56f6cc` |
| `training/train_bio.py` | `cfc10e4d6deed481` |
| `training/bio_dataset.py` | `9080491b248a9753` |
| `training/llm_baseline.py` | `6eae8c00477dc7c9` |
**Rule baseline.** Union taxonomy (14,086 concepts), `matching_surfaces()`
with every alias, `min_length=1`, longest match wins, canonical locator rule.
The oracle-vocabulary variant is a diagnostic only and is never a comparator.

**Tagger.** `distilbert-base-uncased`, HF revision
`12040accade4e8a0f71eabdb258fecc2e7e948be`, token classification, labels
`O / B-SKILL / I-SKILL`. Seeds **11, 22, 33**; **5 epochs, fixed**, final
epoch only (no early stopping, no checkpoint selection). Batch 16, gradient
accumulation 1, learning rate 5e-5, weight decay 0.01, warmup ratio 0.1,
chunks of 200 word-pieces with 40 overlap, fp16 training, fp32 inference.
Scheduler steps only when the gradient scaler did not skip (D21). Reported as
the mean of the three seeds with a Student-t interval across seeds.

**LLM baseline.** `deepseek/deepseek-v4.1-flash-1017`, temperature 0,
zero-shot, one model family. Price basis INR 15 / 60 per Mtok (D18).

**Prompt versions tried on validation - the complete list:**

| version | what the model returns | scored as | output cap | run | prompt sha256 (resume / job) |
|---|---|---|---|---|---|
| v1 | the full contract, schema v`1.0` (`ResumeExtraction` / `JobExtraction`), offsets included | schema-valid or invalid; `ungrounded_skills` | 3072 | once, INR 3.9156; record frozen | `e71624b8acc8eb46` / `e5cd8cd4e01c9798` |
| v2 | `{"skills": [{"name", "quote"}]}`; offsets computed by the locator | invalid only if JSON does not parse; unfound quote = ungrounded | 2048 | once | `8e05bf512b6546e8` / `e7125e973feaf9ef` |

Prompt hashes are over the rendered messages with the document replaced by
the literal `{DOCUMENT}`. No other prompt was sent on validation; dry runs
send nothing. In addition, the cached v1 responses were **re-scored post hoc**
under the v2 rule (`llm_zeroshot_v1_posthoc_val.json`). That is not a prompt
version and not a run: no call was made. Because the v2 rule was chosen
after v1 failed on offsets, v2 is a validation-informed design and is
reported as such.

`training/llm_baseline.py` refuses to re-run v1 or overwrite a recorded v2
result, so these records cannot drift.

**Not yet run, by instruction:** few-shot, and a second model family.

### D26 addendum: the test-split decision rule (written 2026-12-03, before any test run)

Fixed before any system is scored on the frozen test split. The rule is
evaluated **once**, on the test split, and only after all 60 test labels are
human-verified (60/60 applied as `human_verified`). Nothing on validation
evaluates it.

**Views.** Primary: **all keys** (every gold key, taxonomy and non-taxonomy).
Sensitivity: **taxonomy-keys-only** (the non-taxonomy gold keys removed from
gold and from every system's predictions). The sensitivity view is reported
next to the primary one and does not decide the outcome.

**Comparator set** - every system below, each under its configuration frozen
in D26 and in the run records:

1. rule baseline, oracle vocabulary (vocabulary restricted to concepts present
   in the test gold set). This supersedes the D26 line "never a comparator".
   Including a system that has seen the answer key's vocabulary can only make
   the rule harder to pass.
2. rule baseline, union vocabulary;
3. LLM zero-shot, `deepseek/deepseek-v4.1-flash-1017`, prompt v2;
4. LLM few-shot (k=4), same model, prompt v2 plus the exemplars recorded below;
5. second model family, `mistralai/mistral-small-24b-instruct-2501`,
   zero-shot and few-shot, prompt v2, the same exemplars.

**Rule.** With F1 the macro document-level skill-set F1 and the tagger's
per-document F1 the mean over seeds 11/22/33: draw a resample of the **15 test
blueprint pairs** with replacement, both renderings of a pair together. Then
compute `F1(tagger) - max over the comparator set of F1(system)` on that
resample, with the max taken **inside** each resample. Use 10,000 resamples,
seed `20261202`, and a 95% percentile interval. The rule holds if the
interval's **lower bound is > 0**. Otherwise it does not hold, and the result
is reported as it is.

**Confirmed by the user on 2026-12-03, before any test run:**

- Only the **15 test blueprint pairs** (30 renderings) enter the rule. The 30
  templated test documents do not.
- The max over the comparator set is taken **inside each resample**, with
  10,000 resamples, seed `20261202` and a 95% percentile interval.

**Pre-registered descriptive report on test (not part of the rule).**
Reported once, next to the rule's result. Nothing in it changes the rule's
outcome.

1. **Extractor family x renderer family, 2x2, for every system.** Rows: the
   extractor's family (DeepSeek, Mistral). Columns: the renderer family of the
   test document (`deepseek/deepseek-v4.1-flash-1017`,
   `mistralai/mistral-small-24b-instruct-2501`; 15 renderings each). Cells:
   macro document F1. Both LLM extractors appear in both modes (zero-shot and
   few-shot), each as its own 2x2. The tagger and both rule baselines have no
   extractor family, so each gets one row over the two renderer columns. This
   shows whether an LLM scores higher on prose written by its own family.
   Descriptive only: with 15 documents per cell, no interval is read as a test.
2. **The 30 templated test documents.** Every system's P/R/F1, with each
   system minus each comparator under a cluster bootstrap over `template_id`
   (10,000 resamples, seed `20261202`). Reported, not used by the rule.

Both views (all keys and taxonomy-only) are given for both reports.

The few-shot exemplar ids and prompt fingerprints are appended below when the
validation runs are made.

**Few-shot exemplars and comparator prompts (recorded before the first call).**
k=4 per document kind, drawn from `train.jsonl` by `random.Random(20261203)`
over id-sorted pools of synthetic rows (`training/llm_fewshot.py`); each
exemplar's answer is its gold label in the v2 shape.

- resume exemplars: `res-tmpl-00441`, `res-free-00076`, `res-free-00026`, `res-free-00110`
- job exemplars: `jd-tmpl-00216`, `jd-tmpl-00164`, `jd-free-00099`, `jd-tmpl-00264`

| system | model | prompt | fingerprint (resume / job) |
|---|---|---|---|
| DeepSeek zero-shot | `deepseek/deepseek-v4.1-flash-1017` | v2 | `8e05bf512b6546e8` / `e7125e973feaf9ef` (run earlier) |
| DeepSeek few-shot | same | v2 + 4 exemplar turn pairs | `0e3264948985629c` / `37b89a2e7df2dca7` |
| Mistral zero-shot | `mistralai/mistral-small-24b-instruct-2501` | v2, unchanged | `8e05bf512b6546e8` / `e7125e973feaf9ef` |
| Mistral few-shot | same | v2 + the same exemplars | `0e3264948985629c` / `37b89a2e7df2dca7` |

Fingerprint = first 16 hex of sha256 over `json.dumps(messages, sort_keys=True)`
with the target document replaced by `{DOCUMENT}` (the recipe that reproduces
the v2 hashes above). Mistral is called under the purpose
`second_family_evaluation`, whose allowlist is that exact model ID
(Apache-2.0, licence-checked in `ALLOWLISTED_TEST_RENDERERS`). Plain
`evaluation` is not widened. Price basis for both families: INR 15 / 60 per
Mtok, the same basis the paired test rendering charged Mistral at. Each run is
made once, with a total cap of INR 15 across the three runs.

## D27. App scoring and weighting defaults are untuned design choices

The analysis service (`app/service.py`) scores a resume against a JD as

    S = alpha * coverage + beta * semantic,   alpha = 0.7, beta = 0.3

- **coverage** = sum of the weights of the JD's skills the resume has, over
  the sum of the weights of all the JD's skills. A required skill weighs
  **1.0** and a preferred one **0.5**. Required vs preferred comes from cue
  phrases: first the clause holding the mention, then its line, then the
  nearest cue-bearing heading above it, else required (`app/jd/requirements.py`).
- **semantic** = `sentence-transformers/all-MiniLM-L6-v2` cosine similarity.
  Each document is split into sections, and each section into chunks of at
  most **200** word-pieces overlapping by **40**. Every JD chunk takes its
  best-matching resume chunk, and the component is the mean of those maxima,
  clipped to [0, 1].

**None of these values was fitted to any split.** 0.7/0.3 puts the explainable,
evidence-backed component first and lets semantic similarity break ties
between resumes with similar coverage. 1.0/0.5 encodes "a preferred skill
counts, at half the weight". 200/40 mirrors the tagger's chunking (D26). They
are design choices, stated as such, overridable through `APP_*` environment
variables (`app/core/settings.py`). No figure in this project reports S as
validated: the measured component is skill extraction (D26).

**Limitations, stated with the defaults.**

1. **The semantic component has not been validated.** It is MiniLM
   (`all-MiniLM-L6-v2`), a general-purpose sentence model, used as is with no
   tuning on resumes or job descriptions. Its similarity has not been checked
   against any judgement of fit, so S as a whole is not a validated measure of
   fit. It is a guide whose two parts can each be inspected. The page says so
   next to the score.
2. **Requirement levels come from cue phrases and headings, not from
   understanding.** The normaliser strips bullet markers, so a JD's list
   items reach the parser as short lines indistinguishable from headings. The
   parser therefore skips such lines while looking for a cue-bearing heading.
   A skill with no cue in its clause, its line or a heading above it is
   treated as required, which overstates requirements in JDs that do not
   signal them. `scripts/jd_requirements_sanity.py` counts how often each
   rule decides on real Djinni JDs.

**Suggestions (Stage 2).** The suggestion prompt is `suggest-v1`
(`app/suggest.py`, fingerprint `bfe555202297e5a9`). It is a new prompt, not
part of D26, and was not evaluated.

- **Input.** The LLM receives only the gap skills, each with the scrubbed JD
  line asking for it, plus the matched skills with their scrubbed resume
  quotes.
- **Output.** One item per gap: `skill_id`, `action` (`add_if_true` or
  `learn`) and `text`.
- **Validation.** The id must be a known gap, used once, and the action must
  be known. The text must be 20 to 280 characters, begin with a condition
  ("If you have..."), and contain no figures or percentages.
- **Retries.** A reply with any invalid item is regenerated once, with the
  problems listed. Items still invalid are then dropped and counted. If the
  LLM cannot be used, every gap gets a conditional template instead.

Degradation is explicit. With no semantic model, S is the coverage alone;
with no JD skills, S is the semantic part alone; each case adds a warning to
the result. The extractor chain is llm_fewshot, then tagger, then rule. A
backend that fails on either document is abandoned for both, so a resume and
its JD are never compared across two extractors. `fallback_used` is set and
the reason is given without quoting the documents.

The served LLM backend is the D26 DeepSeek few-shot configuration, byte for
byte: `app/llm/fewshot.py` and the frozen exemplar asset reproduce the D26
fingerprints, and tests pin both those fingerprints and the equality with the
training builder. The served tagger reproduces the evaluated inference path
(windows of 200 with overlap 40, the same span decoding and merging); a test
compares its spans with the training code on a validation document.

## D28. Tagger-v2 with masked unlabelled lexicon mentions (descriptive, pre-registered)

Registered on 2026-12-03, before tagger-v2 was trained and before any test
run. **Tagger-v2 is descriptive only. It is not part of the D26 rule**, which
keeps the frozen v1 tagger (`training/train_bio.py`, seeds 11/22/33) as its
system. v1's code, checkpoints and results are not changed.

Motivation: the v1 conversion labels every token outside a gold evidence span
`O`, including lexicon mentions the gold does not list (train: 846 templated
and 986 freeform mentions of concepts absent from gold) and repeat mentions
of gold concepts (18 templated, 443 freeform). Those tokens teach "this skill
string is not a skill", which the labels do not actually say.

Training labels (train split only; `training/train_bio_v2.py`). Lexicon
mentions are found by the union rule matcher (every label and alias), and a
mention's concept is its canonical key:

1. a mention overlapping a gold span: unchanged from v1;
2. a mention of a gold concept of the same document whose normalised surface
   (`canonical_form`) equals the normalised surface of a gold span of that
   concept in the same document: labelled positive (B-/I-), as a repeat;
3. every other lexicon mention overlapping no gold span: `-100` (no loss).

Positive labels are applied before masks, and a mask touches only tokens that
are still `O`. Everything else is identical to D26: distilbert-base-uncased,
seeds 11/22/33, 5 epochs, batch 16, learning rate 5e-5, weight decay 0.01,
warm-up 0.1, chunks of 200 overlapping by 40, fp16, the validation split
unchanged.

Report: validation only, macro skill-set P/R/F1 over all keys, for all
documents and the freeform slice, 3-seed mean, next to v1 recomputed by the
same code, plus the number of training tokens whose label changed (O to -100,
O to B/I). On test, if ever run, tagger-v2 is a descriptive row outside the
rule, and no statement of the form "v2 is better" is drawn from validation.
