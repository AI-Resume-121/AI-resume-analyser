# Dataset

Instruction-tuning data for resume/JD → structured JSON extraction.

**Schema version:** 1.0 (`app/llm/schema.py`)
**Status (2026-11-18):** templated batch generated (450); Djinni corpora
downloaded, PII-scanned, 25 real CVs sampled for labelling. Pending: free-written
batch (needs gateway credentials), then frozen splits, then hand verification.

---

## 1. Composition

| Source | Target | Generated | Label source | Marked |
|---|---|---|---|---|
| Templated synthetic | ~450 | ✅ 450 | `by_construction` | `synthetic: true`, `method: templated` |
| Free-written synthetic (**train/val**) | ~150 | ⬜ not run (needs gateway credentials) | `model_prefilled` → `human_verified` | `synthetic: true`, `method: freeform_gateway` |
| Free-written synthetic (**test**, paired) | 15 blueprints × 2 models = 30 | ⬜ not run | `by_construction` → `human_verified` | `synthetic: true`, `method: freeform_gateway`, `blueprint_id` set |
| Djinni real (JD) | matcher eval (Phase 5) | ✅ downloaded, 141,897 rows | none needed yet | `synthetic: false`, `method: djinni_real` |
| Djinni real (CV) | 25 hand-labelled | ✅ 25 sampled, **awaiting labels** | `unlabeled` → `human_verified` | `synthetic: false`, `method: djinni_real` |

Every record carries a `provenance` block naming its generation method, its label
source, and whether a human has verified it. Nothing is implicitly trusted.

### Current templated batch

| | |
|---|---|
| Examples | 450 (227 job descriptions, 223 resumes), all 450 documents unique |
| Subsets | 405 `templated_train`, 45 `templated_heldout` (30 → test, 15 → val, 0 → train) |
| Mean skill mentions / example | 9.0 |
| Median document length | 479 characters |
| Generation vocabulary | curated IT seed list + alias map (see `docs/decisions.md` D4) |
| Generator seed | `20260101` (byte-reproducible) |
| Command | `python -m data.gen.generate_templated --count 450` |

---

## 2. How templated labels are produced

Not annotated — **emitted by construction**. `data/gen/document_builder.py`
records the exact character offset of every skill surface form *as it writes it*.
Recovering spans afterwards by searching would be ambiguous whenever a skill is
mentioned twice, which on a real resume is the normal case.

Two invariants are asserted at generation time, and generation fails rather than
writing a plausible-looking broken dataset:

1. **`assert_normalised`** — the emitted text is already normalised, so
   `normalize_text()` cannot shift offsets downstream.
2. **`assert_spans_exact`** — every recorded span slices back to exactly the
   surface form it claims.

`tests/test_dataset_splits.py` re-checks both over a fresh batch.

### `experience_years` is derivable, not invented

Early generations assigned `experience_years` at random while the document
contained no basis for it — which would have trained the model to emit a
confident unsupported number, the exact behaviour the hallucination metric
exists to detect. Resumes now state explicit year ranges
(`Backend Developer, Northwind Systems (2022 - 2024)`) and the label is their
sum. A test asserts the label equals the sum of ranges parsed back out of the
text.

---

## 3. Known methodological risks

### 3.1 Template leakage

A model trained on templated text can score well on templated test text by
memorising surface patterns rather than learning extraction.

**Mitigations.** Slot vocabulary is partitioned into disjoint `train` and
`heldout` pools (companies, institutions, roles, headings, bullet skeletons, JD
cue phrases). Skill concepts are partitioned by a *stable hash*, so growing the
taxonomy cannot move a concept from held-out into train. The test split is
filled by **quota: 30 free-written + 30 held-out templated**, never from
`templated_train`, and held-out examples **never reach training** (leftovers go
to validation; `make_splits` raises rather than leak them). Results are
reported as **separate columns per subset**; if the model has only learned
templates, the gap between columns exposes it.

Held-out examples deliberately draw only ~30% of their skills from the held-out
concept pool. An earlier version drew 100%, which made every held-out example a
pure unseen-vocabulary test and conflated two different failure modes.

### 3.2 Label independence

Train and val labels are machine-produced. If the same process generated the
data *and* the test labels, the test set measures agreement with the generator,
not correctness — and any shared blind spot is invisible.

**Mitigation.** The 60-example test split is hand-corrected by the project owner
before any number is reported (`REVIEW_CHECKLIST.md`). `human_verified` is
`false` on every record until then, and the evaluation harness refuses to write
a results row from unverified labels.

### 3.3 Teacher ceiling, not an independent upper bound

The same model family generates the free-written data and serves as evaluation
row (e). Row (e) is therefore the **teacher**, not an independent ceiling, and is
labelled as such. The reported quantity is the retention ratio
`F1(adapted 0.5B) / F1(teacher)` with a bootstrap CI.

### 3.4 Small test set

n=60, with ~30 per subset. Expected 95% CI half-widths on F1 are roughly
±0.08–0.12, so only large differences will be statistically distinguishable.
This is reported, not hidden; see `eval/results.md`.

---

## 4. Free-written batch (pending)

```
python scripts/list_models.py --filter deepseek      # discover a model ID
python -m data.gen.generate_freeform --count 150     # requires .env
```

**The model is never asked for character offsets.** It quotes an evidence
snippet; offsets are computed locally by searching the normalised document.
Language models cannot count characters, so requesting offsets would yield
confidently wrong numbers. A quote that cannot be located **rejects the
example** rather than entering the dataset. The rejection rate is reported by
the generator and recorded here once run.

### Generation provenance (recorded per example)

| Field | Value |
|---|---|
| Gateway | AICredits (`aicredits`) |
| Requested model | from `AICREDITS_MODEL` — **not** hardcoded |
| Served model | as reported by the API response, which can differ |
| Date | UTC date of generation |
| Temperature | 0.95 |

Raw responses are cached under `data/gen/cache/` (gitignored); the
`MANIFEST.jsonl` of cache keys, model strings and dates **is** committed, so the
generation history is auditable from the repository alone.

### Output rights

AICredits' Terms of Service are **silent** on output ownership and on training
other models — neither granting nor prohibiting it. §5 prohibits IP
infringement, which arguably routes the question upstream, where DeepSeek's own
terms §4.2(3) *do* explicitly permit *"training other models (such as model
distillation)"*. But the gateway's terms do not transfer that grant, and this
project is AICredits' customer, not DeepSeek's. The gap is documented rather
than assumed away; see `docs/aicredits_rights_query.md`.

Consequence enforced in code: generation refuses any provider outside
`ALLOWLISTED_GENERATION_PROVIDERS` (`deepseek` only). `anthropic/*` and
`openai/*` models are routable through the same gateway but their terms prohibit
using outputs to train other models.

AICredits' privacy policy §10 retains request/response content for 7 days; §2
states prompts are not used to train their models. Only synthetic text is ever
sent.

---

## 4a. Paired blueprint renderings (free-form test half)

The free-form **test** documents are not generated the same way as the
free-form training documents, and the difference is deliberate.

### The problem

One model (the teacher) writes the training data and is also evaluation row
(e). If that same model also writes the test documents, row (e) is scored on
prose in its own style, and the retention ratio `F1(d)/F1(e)` is inflated.

Simply using a different model for the test documents does not fix it: the test
set would then differ from training in author *and* style simultaneously, so a
drop could not distinguish "did not generalise beyond the teacher's style" from
"did not generalise to harder text".

### The design

A **blueprint** fixes the facts — skills (with canonical IDs), role,
employment dates, education, derived `experience_years`, and the
must-have/nice-to-have division for JDs. Two models each write a document
expressing exactly those facts.

```
blueprint bp-000  ──┬── rendered by model A ──→ document A ─┐
  (fixed facts)     └── rendered by model B ──→ document B ─┴─ same gold skills
```

Both renderings share one gold skill set and differ only in wording. The
per-blueprint F1 difference therefore isolates **author style** from task
difficulty.

### Composition

| | |
|---|---|
| Blueprints | 15 (8 resumes, 7 job descriptions) |
| Renderings | 30 (each blueprint × 2 models) |
| Held-out templated | 30 |
| **Test total** | **60** — pending hand verification |

### Guarantees enforced in code

- **Faithfulness.** A rendering missing any blueprint skill is *rejected*, not
  relabelled — relabelling would make the halves of a pair unequal.
- **Pair integrity.** If one half is rejected its partner is dropped too; an
  unpaired document cannot enter a paired analysis.
- **No split contamination.** Both renderings must land in the same split. One
  rendering in training with its twin in test is near-duplicate contamination
  the content hash cannot catch, because the wording differs.
  `_assert_pairs_intact` raises on violation.
- **Seniority consistency.** Seniority is derived from `experience_years`, not
  drawn independently. An earlier version produced "senior" engineers with two
  years of history — self-contradictory, and a fair reason to drop an example.

### Which model wrote what

`SPLIT_MANIFEST.json` records `by_renderer` and `blueprint_pairs` per split,
and every example carries `provenance.generator.requested_model` plus the model
string the API actually returned. The table below is filled in after the run.

| Role | Gateway model ID | Served as | Licence | Documents | Date |
|---|---|---|---|---|---|
| Teacher: training data, row (e), DeepSeek side of each pair | `deepseek/deepseek-v4.1-flash-1017` | `deepseek-ai/DeepSeek-V4.1-Flash-1017` | DeepSeek Open Platform Terms §4.2(3) permit training on outputs | 15 paired test renderings; training batch pending | 2026-11-21 |
| Second renderer: test documents only | `mistralai/mistral-small-24b-instruct-2501` | `mistralai/Mistral-Small-24B-Instruct-2501` | **`apache-2.0`** | 15 paired test renderings | 2026-11-21 |

`deepseek/deepseek-v4-pro` is permitted by the key but **deliberately unused**.
Using it for row (e) would stop `F1(d)/F1(e)` being a *retention* ratio - the
student would be compared against a model that never taught it. Using it as the
DeepSeek side of a pair would mean that side is no longer the teacher, so the
pair would no longer isolate the teacher-style advantage.

### Second renderer's licence, verbatim

Read from the model card and cross-checked against the Hugging Face Hub API's
`license` field on 2026-11-21:

> **Card metadata:** `License: apache-2.0`
>
> **Card, Key Features:** "Apache 2.0 License: Open license allowing usage and
> modification for both commercial and non-commercial purposes."
>
> **Hub API:** `"license":"apache-2.0"`

No `license_name` field is present, and the card states no restriction on use
of the model's outputs. Two further candidates were verified the same way and
are allowlisted but unused: `microsoft/phi-4` (`mit`) and
`openai/gpt-oss-120b` (`apache-2.0`).

Licences were checked **per model, not per family**: the same gateway serves
`mistral-large-*`, `codestral-*` and `ministral-*` under the Mistral Research
Licence or the Mistral AI Non-Production Licence, and those are refused in code
for both training and test rendering.

### Rejection sampling and its measured effect

A rendering is rejected unless every blueprint skill appears, its employment
facts match the blueprint, and its contact details are placeholders. Measured
on the final run (16 blueprints rendered to obtain 15 complete pairs;
per-attempt log in `data/instruct/raw/paired_test_rejections.json`):

| | Blueprints rendered | Complete pairs | Yield |
|---|---|---|---|
| Resumes | 9 | 8 | 89% |
| Job descriptions | 7 | 7 | 100% |
| **All** | **16** | **15** | **94%** |

| Renderer | Rejected attempts | Final failures |
|---|---|---|
| DeepSeek (teacher) | 0 | 0 |
| Mistral (second renderer) | 13 (4 omissions, 7 fact, 3 placeholder) | 1 |

### Correction: the earlier "implicit skill" bias was our bug

An earlier version of this document reported that the second renderer
systematically omitted abstract and conceptual skills - "time series
analysis", "teamwork", "data structures" - and concluded that surviving test
examples under-represent exactly the skills a real extractor finds hardest.

**That conclusion was wrong, and the cause was our own code.** The span locator
matched case-sensitively, so a skill written mid-sentence in lowercase
("experience with time series analysis") was recorded as an omission. Of 24
recorded first-attempt omissions, **22 were the skill present in a different
case** and 1 differed only in hyphenation; just 2 were genuine absences. The
apparent pattern was an artefact: named tools such as `MongoDB` and `Keras`
keep their capitals in running prose, while concepts do not.

It also explains the task gap. Job descriptions mention skills mid-sentence,
resumes list them in a skills block with original casing, which is why JD yield
was 36% against 92% - not because job descriptions are harder to render.

After fixing the locator (`app/skills/evidence.py`: case-insensitive for quotes
of three or more characters, hyphen-tolerant, word-bounded), the same
blueprints yield **94%** overall and **100%** on job descriptions, and the
remaining omissions across the whole run are **4**:

| Skill | Times omitted |
|---|---|
| Natural language processing | 1 |
| GCP | 1 |
| Debugging | 1 |
| Query optimisation | 1 |

Four omissions over 32 renderings show no pattern worth claiming, and no
conclusion is drawn from them.

**Rejection sampling still biases the surviving set**, but by a smaller and
differently-shaped amount than previously claimed. A rendering is accepted only
if the second renderer could express every blueprint skill, so the free-form
test half remains marginally easier than an unfiltered sample. With 4 omissions
in 32 renderings that effect is now small, and the per-attempt log is kept so it
can be re-measured rather than assumed.

The held-out templated half of the test split is not rejection-sampled at all
and acts as the control.

Skill counts per blueprint were deliberately **not** reduced. Shortening them
would have made the test easier and would have hidden the locator bug behind a
plausible-sounding explanation.

### Rendering fidelity beyond skills (resolved)

The renderer validator checks skills and contact details, not employment dates
or degrees. A post-hoc check of all 30 renderings found **5 Mistral renderings
whose stated employment dates contradict the blueprint's**, so their gold
`experience_years` is unsupported by their own text (bp-000, bp-002, bp-004,
bp-016, bp-022), plus one ambiguous case using "Present" (bp-008). One of them
(bp-016) also contains garbled text. The DeepSeek renderings and all skill labels
are unaffected. The heuristic check also flagged four renderings that turned out
consistent on reading (spelled-out numbers, "bachelor's degree", "Present"
matching the current year).

**Resolved.** `data/gen/fact_checks.py` now checks, for every rendering, that
each blueprint role appears with its exact start and end years, that no role is
open-ended, that no extra employment range appears, and that a job description
states its required years. Validated against the 30 earlier renderings it
flagged 8 documents, two of which a hand review had passed (one merged two
roles while keeping every year visible; one used "Present"). On the re-rendered
corpus there are **zero fact violations**, and every resume's gold
`experience_years` equals its blueprint's summed employment ranges.

### Limitation: no generated resume has open-ended employment dates

The fact check rejects "Present", "Current" and similar, because an open-ended
range makes the gold `experience_years` depend on the date the label is read
rather than on the document. The cost is a real loss of realism: a large share
of genuine resumes describe a current role as ongoing, and this corpus contains
none.

An extractor trained and evaluated only on closed ranges may therefore handle
"2023 - Present" worse than these numbers suggest, and the gap will not show up
anywhere in the current evaluation.

**Proposed future work:** a small open-ended subset carrying a fixed as-of date
in the dataset - e.g. `as_of: 2026-11-22` per example, with `experience_years`
computed against it. The as-of date keeps the label stable and auditable while
keeping the surface form realistic. Such a subset would be reported as its own
column rather than pooled, since its labels rest on a convention the other
examples do not need.

### Unlabelled-mention scan of the frozen test split

A gold label decides what counts as a miss for every system under evaluation,
so a skill the document mentions and the label omits silently penalises every
system that finds it. `app/skills/unlabelled.py` scans each test document
against the taxonomy and alias vocabulary, using the same matching rule as the
locator and the hallucination metric, and reports what is present in the text
but absent from gold.

On the 60 frozen test documents:

| | |
|---|---|
| Documents with at least one extra | **35 of 60** |
| Extras in total | **48** |
| In **body text** (usually a real miss) | **16**, across 11 documents |
| In a degree field | 16 |
| In a header line | 12 |
| Inside a job title | 4 |

Context matters more than the raw count. 13 of the first 48 hits were
`Artificial intelligence` inside `M.Sc in Artificial Intelligence` - a field of
study, not a skill - and 11 were `NLP` inside the role name `NLP Engineer`.
Each extra is therefore tagged `body`, `education`, `title` or `header`, which
cuts what a reviewer must read from 48 entries to 16.

The finder is recall-oriented and over-reports by design: it cannot tell "I use
Excel at home" from a skill claim. Nothing is added automatically; the reviewer
accepts or rejects each one.

**Pair gold may legitimately diverge.** Both halves of a pair start with an
identical gold skill set, which is what lets the paired comparison attribute a
difference to writing style. If a reviewer accepts an extra on one half only,
the two golds differ - and that is correct when the skill really is in one
rendering and not the other. The paired comparison scores **per-document F1**
and compares the two scores within each pair, so each document is graded
against its own gold and divergence is not a problem. `REVIEW_CHECKLIST.md`
asks the reviewer to check the pair's other file before accepting, so
divergence is a decision rather than an oversight.

### Contact details in generated documents

Generated documents are committed publicly, so every email and phone number
must be incapable of reaching a real person - "it looks invented" is not a
standard. Only reserved ranges are accepted: emails at RFC 2606 / RFC 6761
domains (`example.com`, `.invalid`, `.test`, `.example`), and phone numbers
either in the NANP fiction range `555-01xx` or undialable by construction
(`+<country> 0...`, where a leading zero is a trunk prefix). A document with no
contact details is also fine.

Enforced in three places, because a prompt is a request and not a guarantee:
the renderer is told the rules, a rendering that breaks them is rejected and
retried, and `tests/test_placeholders.py` scans every committed corpus so a
violation fails the build. The same rules apply to the free-written training
generator. That test immediately caught a dry-run document
containing `555-105-0928`, which also exposed a gap in the PII scrubber: it did
not match NANP `3-3-4` numbers at all.

### How the gap is reported

Paired bootstrap over the per-blueprint F1 difference, reported as
**descriptive** with n≈15 pairs. Not a significance claim — n is too small for
one, and `eval/results.md` says so next to the number.

### Residual bias

Both renderers are instruction-tuned LLMs, so neither writes genuinely
human-authored prose. The 25 hand-labelled Djinni CVs are the only
non-LLM-authored text in the evaluation and are the check on this.

---

## 4b. Free-written training batch (160 examples)

| | |
|---|---|
| Examples | 160 — 80 resumes, 80 job descriptions |
| Teacher | `deepseek/deepseek-v4.1-flash-1017`, served as `deepseek-ai/DeepSeek-V4.1-Flash-1017`, 2026-11-21 |
| Label source | `model_prefilled` — the teacher labels its own documents |
| Skill mentions | 2,259; median 13 per document, range 5–33 |
| Document length | median 1,567 characters, range 969–3,012 |
| `experience_years` | 16 of 160 set to `None` because the document did not support the model's figure |
| `canonical_id` unresolved | 14% of mentions, against the 176-concept development seed rather than ESCO |
| Cost | INR 10.83 over three runs |

Reached in three runs. The first produced 118; the second recovered 28 more at
**zero cost** by re-validating cached responses after two bug fixes, which is
what caching raw responses is for; a third extended the index range to clear
150. 4 of 164 attempts were rejected outright (two bad model quotes, one
lookalike domain, one null API response).

### Measured quality, good and bad

**Documents are genuinely distinct.** Mean pairwise 10-word shingle overlap
across the 160 is **0.000**, with no pair above 3%. The corpus is not 160
paraphrases of each other. (The templated corpus, being slot-filled, averages
0.017 with a maximum of 29% — expected, and still no near-duplicates.)

**Fictional names are heavily reused.** Only 25 distinct names across 80
resumes, and one name accounts for 33 of them. This is cosmetic rather than
harmful: names are never labels, the PII scrubber removes them before any
document reaches the scorer or the embedder, and the similarity measurement
above shows the documents themselves are diverse. It is recorded because it
looks like a generation defect on first reading and is worth being able to
answer.

### Diversity: collapse is confined to the name slot

Measured across the 160 free-written examples:

| Slot | Distinct | Occurrences | Most reused |
|---|---|---|---|
| Candidate names (resume line 1) | **25** | 80 | **one name = 41%** |
| Employers (resumes) | 175 | 204 | top value = 1% |
| Institutions (gold labels) | 67 | 88 | top value = 10% |
| Skill-set combinations | **160** | 160 | **no two documents share one** |
| Distinct skill names | 274 | 2,284 | `Python` 137× |

Name reuse looked like generator mode collapse, so the other slots were
checked before concluding anything. They are diverse: 175 employers across 80
resumes with no value above 1%, and every one of the 160 documents has a unique
skill set. Combined with a mean pairwise document overlap of 0.000, the collapse
is **confined to the fictional-name slot** and is cosmetic: names are never
labels, and the PII scrubber removes them before a document reaches the scorer,
the embedder or any prompt. Regenerating the corpus for name variety was
considered and rejected as paying for a cosmetic fix.

Employer and title figures come from a line-pattern heuristic over the document
text, so they are approximate; the institution, skill and combination figures
come from the gold labels and are exact.

### Conflated labels were split

Of 2,259 original mentions, 4.2% of names contained a slash, comma or
parenthesis. Most were single concepts written that way (`CI/CD` 33×,
`GNU/Linux` 11×, `A/B testing`). The genuinely conflated ones were split by
`data/gen/label_splitter.py`, an explicit allowlist rather than a rule:

| | |
|---|---|
| Mentions before / after | 2,259 → **2,284** (+25) |
| Distinct names before / after | 298 → **274** |
| Compound mentions remaining | **0** |
| `canonical_id` resolved | 86% → **87%** |

Three cases, distinguished because they need opposite treatment:

1. **Two skills → split.** `JavaScript/TypeScript`, `Prometheus/Grafana`,
   `AWS (EC2, S3, Lambda, EKS)`. Each part's span is located inside the
   original span, so it still quotes the document exactly; a part not found in
   the span text is dropped rather than given a guessed offset.
2. **An alias in brackets → narrow to one.** `Python (CPython)` and
   `JavaScript (ES2015)` were initially in the split list, which was a mistake:
   `CPython` and `ES2015` are alias entries for `python` and `javascript`, so
   splitting would have produced two mentions of one concept - the
   duplicate-concept error the templated corpus is tested against. A test now
   checks the whole allowlist for parts sharing a canonical id.
3. **Disjunctions → leave whole.** `a cloud platform (AWS, GCP, or Azure)` is
   one requirement satisfiable three ways. Splitting it would assert the job
   demands all three, replacing one vague label with three false must-haves.

The allowlist is kept honest by `compound_candidates`, which reports any
compound-looking name in neither list; it found 28 spellings beyond the first
six noticed by eye, and a test fails if the corpus contains an unclassified
one.

**The test split was deliberately not machine-split.** Which of the three cases
a label falls into is a judgement, and on the split the reported numbers rest
on, it should be the reviewer's - so `REVIEW_CHECKLIST.md` asks for it instead.

---

## 4c. C0ldSmi1e/resume-dataset - instructor-authorised, LOCAL ONLY

```
python scripts/download_c0ldsmi1e.py
python scripts/pii_scan_c0ldsmi1e.py --sample 600
python scripts/sample_c0ldsmi1e_for_labeling.py --count 25
```

| | |
|---|---|
| Source | `C0ldSmi1e/resume-dataset` (Hugging Face), downloaded 2026-12-02 |
| Licence tag | `apache-2.0` - **uploader-declared** |
| Origin / collection method | **not stated on the card** |
| Anonymisation | **not stated on the card** |
| Size | 2,257 train rows, 200 eval rows |
| Columns | `id`, `category`, `skills`, `education`, `experience`, `text`, `html` |
| Authorisation | **TO BE FILLED IN** - authorised by the project owner's instructor on `<date>`, scope: `<exact wording to be supplied by the project owner>` |
| Status | **LOCAL ONLY.** Never committed, never sent to any API. |

### Why this was accepted when a similar dataset was rejected

Phase 0 rejected `ahmedheakl/resume-atlas` for exactly this shape: a permissive
licence tag over unstated provenance, with real resumes inside. This corpus is
accepted only because the project owner's instructor authorised it for the
coursework.

That authorisation is recorded as what it is. It settles whether the data may
be **used for this project**. It does not establish that the uploader held the
rights the `apache-2.0` tag asserts, and it cannot stand in for the consent of
the people whose resumes are in the file. Both limits are stated here rather
than left for a reader to infer.

### PII scan: the corpus is NOT de-identified

600 documents sampled (seed 13), scanned with the corrected detectors:

| Signal | Documents | Rate |
|---|---|---|
| gendered term (pronoun / honorific) | 149 | 24.83% |
| url | 26 | 4.33% |
| **phone** | **21** | **3.50%** |
| protected attribute | 21 | 3.50% |
| postal code | 17 | 2.83% |
| street address | 13 | 2.17% |
| age | 12 | 2.00% |
| date of birth | 9 | 1.50% |
| **email** | **6** | **1.00%** |
| person name (structural floor) | 11 | 1.83% |

Set against the Djinni corpus, which the platform anonymised before release,
this is a different kind of data:

| | Djinni | This corpus |
|---|---|---|
| email | 0.00% | **1.00%** |
| phone | 0.05% | **3.50%** (70x) |
| date of birth | 0.00% | **1.50%** |

Extrapolated over 2,257 rows that is roughly 23 email addresses and 79 phone
numbers belonging to real people. **The person-name figure is a floor, not a
measurement**: it counts a structural pattern (a short capitalised opening
line) because no regex finds arbitrary names, and a resume essentially always
carries one - so names should be assumed pervasive.

Scrubbing is almost free in content terms: **0.00% of a document removed on
average, 3.08% worst case**, so mitigation costs nothing worth weighing
against it.

### Treatment: local only, enforced in code

Every example sampled from this corpus is marked `provenance.local_only`, and
`app.llm.guards.assert_no_local_only` raises on any attempt to send one to a
hosted model. That guard exists because row (e) of the evaluation sends test
documents to the teacher model over an API: a warning in this document would
not have stopped that, and a comment in the code would not either.

The guard **raises rather than filtering**. Silently dropping the local-only
examples would change the denominator of a reported metric without saying so.
`partition_sendable` is provided for a caller that legitimately evaluates both
halves, so the split is explicit at the call site.

`data/external/` is gitignored and dockerignored; `git ls-files data/external`
returns nothing.

### Surrogate substitution (local-only step)

Scrubbing to `[REDACTED]` destroys the shape of a resume, and a document full
of placeholders no longer parses, segments or reads like what the extractor
meets in production. Surrogate substitution keeps the shape and removes the
person: `app/parsing/surrogate.py` replaces identifiers with consistent
invented values.

```
python scripts/surrogate_c0ldsmi1e.py --count 20
```

Four properties, each the result of a defect found while building it:

1. **Skills survive.** spaCy NER tags `Java`, `Spark`, `Jira` and `Django` as
   PERSON and `Oracle` as NORP. Every taxonomy, alias and seed-skill surface is
   computed first and never substituted.
2. **Structural vocabulary survives.** NER returned `Engineer, Adobe` as one
   ORG span and `B.Tech` as an organisation. Degrees, role words and section
   headings are extraction signal, not identifiers, so they are protected too -
   and an NER span straddling protected text is **trimmed**, not skipped, or
   the employer name in `Engineer, Adobe` would have survived.
3. **Durations are exact.** Every date in a document shifts by the same whole
   number of years, so every interval - and therefore `experience_years` - is
   unchanged. Randomising dates individually would corrupt the only numeric
   label the dataset carries.
4. **Consistency, within a document only.** One real value maps to one fake
   value, and a sweep replaces *every* remaining occurrence: NER tagged a name
   in a header and missed the same name in a later reference line, and one
   surviving occurrence defeats the whole substitution. Surrogates are
   deliberately **not** shared across documents, since a shared surrogate would
   relink the two people it was meant to separate.

Two bugs worth recording. A trailing guard of `(?![\d,.])` on the year pattern
rejected `2019.` at the end of a sentence, so real dates went unshifted; it now
blocks a digit, or a comma or period followed by a digit. And choosing
surrogates by hash alone collided, silently merging two employers into one
name; the hash now picks a starting point and steps to the first free entry.

### Measured: 88% removed, a residual in every document

20 documents, second independent pass (regex + NER) over the substituted text,
counting any identifier-shaped span that is not a known surrogate:

| Signal | Before | After | Removed |
|---|---|---|---|
| `ner:ORG` | 565 | 77 | 86% |
| `ner:PERSON` | 118 | 11 | 91% |
| `ner:GPE` | 90 | 7 | 92% |
| `ner:NORP` | 21 | 2 | 90% |
| `ner:FAC` | 10 | 0 | 100% |
| `ner:LOC` | 4 | 1 | 75% |
| **TOTAL** | **808** | **98** | **88%** |

Substitutions applied: 595 organisations, 310 sweep replacements, 154 date
shifts, 116 persons, 103 places.

**Documents with at least one residual: 20 of 20.**

Three caveats on those figures, all of which make them weaker than they look:

- The input was already PII-scrubbed by the sampling step, so the regex
  detectors found nothing to remove here. This measures names, places and
  organisations only.
- The residual count is an **upper bound on removal**: the second pass uses the
  same detector families as the first, so an identifier neither pass can see
  counts as removed when it is not. True recall is lower than 88%.
- Free text identifies people without naming them - an unusual job history, a
  rare qualification. No substitution reaches that.

### Sending requires a person to have read the document

`provenance.human_cleared` is set only by a person who has read a document and
judged it free of identifying content. `app.llm.guards.is_sendable` allows a
hosted-model call only for a document that is either not local-only or
local-only **and** cleared.

No automated step sets that flag, and a test asserts that running surrogate
substitution does not make a document sendable. 88% removal with a residual in
every document is not evidence that a document is safe to send to a third
party.

`.claude/settings.json` additionally denies Claude Code read access to
`data/private/**`, `data/external/**` and `.env*`, so the agent cannot open
these documents while working on the code that processes them.

### How it is used

1. **Parser robustness.** Real resume text, including the `html` column, as
   input to the PDF/DOCX/TXT and segmentation paths. No labels needed.
2. **A separate "real resumes" column**, 25 documents hand-labelled by the
   project owner via `scripts/review_labels.py`. Sampled across 12 occupation
   categories so no single one dominates; skill lists start **empty**, because
   pre-filling from the corpus's own `skills` column would anchor the labeller
   toward the very labels whose agreement is being measured. The corpus skills
   are kept separately in `labeling/corpus_skills.jsonl` for that comparison.
3. **Agreement with the corpus `skills` column**, measured against the hand
   labels before those skills are treated as weak labels for anything.

**It is never merged into the frozen 60-example test split**, and the splits
were not modified to accommodate it. It is reported as its own column, with its
n and this provenance caveat attached - including that its labels come from a
single annotator and that its documents are not de-identified.

---

## 5. Djinni real-data corpora

```
python scripts/download_djinni.py                      # -> data/external/djinni/ (gitignored)
python scripts/pii_scan_djinni.py --sample 2000
python scripts/sample_djinni_for_labeling.py --count 25
```

| | |
|---|---|
| Publisher | lang-uk; data provided by the Djinni IT job platform |
| Licence | MIT |
| Paper | *Introducing the Djinni Recruitment Dataset: A Corpus of Anonymized CVs and Job Postings*, UNLP @ LREC-COLING 2024 |
| Size (measured) | 141,897 job postings; 210,250 CVs; 100% tagged `en` |
| Downloaded | 2026-11-18 (139.1 MB + 226.4 MB parquet) |

### Measured properties that constrain how it can be used

| Finding | Consequence |
|---|---|
| CV `Experience Years` is **top-coded**: 16,863 rows at `11.0` (= "more than 10") | `11.0` is not an exact duration. Excluded from experience-years MAE; left `null` in labelling records. |
| CVs are short platform profiles: median **751 chars**, p90 1,892 | Not formatted resumes. Section segmentation mostly yields one `other` section, so section attribution is evaluated on synthetic data only. |
| JD experience is a string: `'3y'`, `'2y'`, `'no_exp'` | Parsed to a number before use. |
| `Experience Years` is a platform form field, not necessarily stated in the CV text | MAE against it measures agreement with a self-reported field, not span-grounded extraction. Reported with that caveat. |
| Non-engineering roles present (Design, Marketing, Project Manager, …) | Excluded from the labelling sample; extraction is scoped to technical roles. |

Accepted because provenance survives scrutiny: provided by the platform that
holds the data rather than scraped, anonymised before release, documented in a
peer-reviewed paper, published by a named academic group. Most permissively
*tagged* resume datasets on the Hub fail at least one of those.

**Not committed.** Only the download script is. The data is large and not ours
to re-host.

### Anonymisation is verified, not assumed

The card states the CVs are anonymised but does not say how.
`scripts/pii_scan_djinni.py` measured a random sample of **40,000 CVs**
(seed 7), rescanned after the phone-pattern fix below:

| Rule | CVs with >=1 hit | Rate |
|---|---|---|
| gendered term (pronoun/honorific) | 2,385 | 5.96% |
| url | 504 | 1.26% |
| age | 125 | 0.31% |
| protected attribute (gender/nationality/...) | 60 | 0.15% |
| phone | 6 | 0.01% |
| date of birth | 1 | 0.00% |
| email | 0 | 0.00% |

**Reading:** contact details were effectively removed by the platform - zero
emails in 40,000 CVs, and six phone numbers. Residual URLs (likely portfolio
links) and age or gender statements remain in a few percent, so scrubbing is
necessary rather than merely precautionary. Detectors find *structured*
identifiers only; a 0% email rate is evidence of de-identification, not proof,
because free-form names are not detected at all.

The earlier figure in this document came from a 2,000-CV sample scanned with a
phone pattern that missed NANP `3-3-4` numbers. The rescan with the corrected
pattern returned the same count at n=2,000 (1 phone) and 6 at n=40,000, so the
fix did not reveal hidden phone numbers here - the corpus genuinely has almost
none. The wider sample is reported because at this rate a 2,000-document sample
carries too few hits to bound.

**A detector bug this scan found:** the first run reported `photo` in 19 CVs
(0.95%). All 19 were false positives — "photo editing"-style *skills* on design
CVs. The rule now requires context ("attached", "passport-size", "headshot");
the re-run reports 0. See `docs/decisions.md` D9.

`pii_scrubber.scrub()` runs over every document from this corpus before it
reaches the scorer, the embedder, or any prompt. Real CV text is never sent to
any API.

### Limitation: Ukrainian IT market, 2020–2023

Skewed by geography, industry and period. Skill distribution, seniority
language and salary conventions do not generalise to, for example, the Indian
graduate market this tool is aimed at. Reported as a limitation.

### Real-data labels

Skill P/R/F1 on real data needs hand labels: **25 CVs**, sampled evenly over
the 12 most common technical roles (length 400–2,500 chars), PII-scrubbed,
labelled by the project owner. Skill lists start **empty** — pre-filling from
any extractor would anchor the labeller toward it (`docs/decisions.md` D10).
3 of the 25 have top-coded experience and carry `experience_years: null`.
`eval/results.md` states plainly that the real-data column rests on 25
documents, against 60 for synthetic.

Labelling files live in `data/external/djinni/labeling/` (gitignored): labels
quote real CV text, so they are not committed either.

### One matching rule, shared by the dataset and the metric

Whether an evidence quote occurs in a document is decided in exactly one place,
`app/skills/evidence.py`, by the dataset locator and by the hallucinated-skill
metric alike: case-insensitive for quotes of three or more characters or any
quote containing a symbol, tolerant of whitespace and hyphen differences, and
bounded by non-alphanumerics so `C` cannot match inside `Collaborated`.

They must agree. A stricter metric would score a span the dataset had accepted
as a hallucination, so the hallucinated-skill rate would partly measure a
disagreement between two of our own functions; a laxer one would let fabricated
evidence pass. `tests/test_evidence_matching.py` runs the same case table
through both.

Short, purely alphanumeric skills (`C`, `R`, `Go`) remain case-sensitive, since
case-insensitive `r` would match almost anything. The residual risk is that the
right single letter in an unrelated word still matches, which no rule fixes
without context, so the review export flags every test example containing such
a skill (`CHECK_SHORT_SKILL_SPANS`) for human checking.

### Gold skill IDs are re-resolved, not stored as truth

The truth in every label is the skill *name* plus its evidence. `canonical_id`
is re-resolved against the active taxonomy at review and evaluation time, so
labels made while only the development seed is present remain valid once ESCO
is installed (`docs/decisions.md` D5).

---

## 6. Splits (pending — frozen only after the free-written batch exists)

```
python -m data.gen.make_splits
```

| Split | Target | Composition | Verified by |
|---|---|---|---|
| train | ~450 | `templated_train` + leftover `freeform` | — |
| val | 90 | 15 `templated_heldout` + others | — |
| **test** | **60** | **30 `freeform` + 30 `templated_heldout`**, resumes and JDs interleaved | **project owner, by hand** |

Splits are deliberately **not** frozen yet: freezing before the free-written
batch exists would fill the free-written half of the test quota with training
templates, and the freeze is one-way.

Written once. `make_splits.py` refuses to overwrite an existing manifest without
`--force`, because regenerating splits silently invalidates every metric already
reported against them.

`SPLIT_MANIFEST.json` records a SHA-256 content hash per example. The hash
covers task and input text only — the same document in two splits is leakage
even if its annotations were edited. `tests/test_dataset_splits.py` fails the
build on any cross-split overlap and on any drift between the manifest and the
split files.

---

## 7. Record format

```json
{
  "id": "res-tmpl-00042",
  "task": "resume_extraction",
  "instruction": "Extract the candidate's skills, ...",
  "input": "<normalised document text>",
  "output": { "schema_version": "1.0", "skills": [ ... ], "experience_years": 8.0, "education": [ ... ] },
  "provenance": {
    "synthetic": true,
    "method": "templated",
    "label_source": "by_construction",
    "human_verified": false,
    "generator": null,
    "template_id": "resume-v1-train",
    "note": "synthetic_name=Vivek Rao"
  },
  "tags": { "subset": "templated_train", "seniority": "Senior", "difficulty": "easy", "unseen_skill_count": 0 },
  "split": "unassigned"
}
```

`output.skills[].evidence_span` holds `{start, end, text}` as offsets into
`input`. Both offsets and quoted text are stored because they fail differently:
wrong offsets with real text indicate a misplaced span, while valid offsets for
text that is not in the document indicate fabrication.

All personal names, companies and institutions in synthetic data are invented.

Real resumes held by the project owner are used for qualitative testing only —
never committed, never sent to any API, never used for any reported number.
Their place is `data/private/` (gitignored); `.gitignore` additionally ignores
`*.pdf` / `*.docx` at the repository root as a safety net.
