# Test-split review checklist

**Who:** project owner (you). **What:** 60 examples. **Time:** 60–90 minutes.

This is the single most load-bearing hour in the project. Until it is done,
`human_verified` is `false` on every record and **no metric may be reported**.

## Why this is not a formality

Train and validation labels are machine-produced. If the same process generated
the data *and* its test labels, the test set measures agreement with the
generator rather than correctness, and any blind spot shared between them is
invisible — the model is graded by its own teacher.

Your corrections are what convert the test split from "machine-authored" to
"ground truth". Everything downstream — the four-system comparison, the
fine-tune-vs-prompt verdict, the retention ratio — inherits its credibility from
this step and nowhere else.

## Before you start

```powershell
.\.venv\Scripts\Activate.ps1
python -m data.gen.make_splits                  # writes splits/test.jsonl (once)
python scripts/review_labels.py export          # writes data/instruct/review/<id>.txt + <id>.json
```

Each example is two files:

- `<id>.txt` — the document. Read it; edits here are ignored.
- `<id>.json` — the label. Edit it, then set `"reviewed": true`.
  Set `"drop": true` instead for an unusable document.

**You edit `evidence_text`, never character offsets.** `apply` finds each quote
in the document (nearest its old position, via `start_hint`) and recomputes the
offsets. A quote that isn't verbatim in the document is rejected with a message.
Leave `start_hint` alone; it's only a position hint.

Check progress any time with `python scripts/review_labels.py status`.
Applying partial progress is safe: unreviewed examples stay unverified, and the
evaluation harness refuses unverified test labels.

## What to check, per example

### 1. Skills — the main event

- [ ] **Missing skills.** Is any skill in the document absent from
      `output.skills`? Recall errors are the most common machine-label failure.
- [ ] **Spurious skills.** Is anything listed that is not really a skill?
      (Company names, job titles, and section headings all get mislabelled.)
- [ ] **Evidence.** Does each `evidence_text` quote the right mention? The
      tool checks the quote exists mechanically — your job is whether it is the
      *right* mention. To add a missing skill, add an entry with `name`,
      `evidence_text` and (for JDs) `requirement`; `section` may be left `null`
      and is then derived from the document.
- [ ] **Repeat mentions.** A skill in both Skills and Experience should appear
      twice, with different spans and different `section` values.
- [ ] **One concept, one entry.** `k8s` and `Kubernetes` in the same list are
      one concept, not two.
- [ ] **Split any label that joins two skills.** A gold label naming two
      separate skills must become two entries, each with its own
      `evidence_text` quoting just its own part:

      | Found | Should be |
      |---|---|
      | `JavaScript/TypeScript` | `JavaScript` + `TypeScript` |
      | `Prometheus/Grafana` | `Prometheus` + `Grafana` |
      | `AWS (EC2, S3, Lambda, EKS)` | `AWS` + `EC2` + `S3` + `Lambda` + `EKS` |

      Three things that are **not** this case and must be left alone:
      *single concepts written with a slash* (`CI/CD`, `GNU/Linux`,
      `A/B testing`); *an alias in brackets* (`Python (CPython)` is one skill -
      `CPython` is another name for Python, so make it just `Python`, not two
      entries); and *disjunctions* (`a cloud platform (AWS, GCP, or Azure)` is
      one requirement satisfiable three ways - splitting it would claim the job
      demands all three).

      The train/val corpus was machine-split for the known cases
      (`data/gen/label_splitter.py`). The test split was deliberately left
      untouched, because which of the three cases a label falls into is a
      judgement, and on the split your numbers rest on it should be yours.
- [ ] **Section attribution.** Does `section` match where the mention actually
      sits?

- [ ] **Possible missing skills (`MAYBE_MISSING_FROM_GOLD`).** Each file lists
      skills the document mentions that the gold label omits, found with the
      same matching rule the pipeline uses. **Gold decides what counts as a
      miss for every system under evaluation**, so a skill left out of gold
      silently penalises every system that finds it.

      Each entry has a `where`:

      | `where` | Position of the mention |
      |---|---|
      | `body` | In the body of the document |
      | `education` | Inside an education entry |
      | `title` | Inside a job title |
      | `header` | In the header (the top lines of the document) |

      Set `"add_to_gold": true` on any you accept **and** add it to
      `label.skills` with its own `evidence_text`. The flag alone changes
      nothing; it is a record of your decision.

      Over-reporting is expected — the finder is recall-oriented and cannot
      tell "I use Excel at home" from a skill claim. Rejecting an entry is a
      normal outcome, not a failure.

#### If you add an extra to one half of a pair

The 30 free-form test documents are **15 pairs**: two renderings of the same
fact-set, one per model. Both halves start with an identical gold skill set,
which is what lets the paired comparison attribute a difference to writing
style rather than to the facts.

Adding a skill to one half breaks that symmetry, and **that is allowed**. The
paired comparison scores **per-document F1** and then compares the two scores
within each pair, so each document is graded against its own gold. A skill
genuinely present in one rendering and absent from the other belongs in one
gold label only — forcing them to match would be the error.

What to avoid is adding a skill to one half **out of inattention** when it is
present in both. If you accept an extra, check the pair's other file (same
`bp-NNN` prefix, different model suffix) for the same skill. The pair's two
`.json` files are named:

```
bp-004-deepseek-deepseek-v41-flash-1017.json
bp-004-mistralai-mistral-small-24b-instruct-2501.json
```

`apply` records any divergence, and `DATASET.md` notes it alongside the paired
results.

### 2. Job descriptions only

- [ ] **must_have vs nice_to_have.** Does the cue wording genuinely support the
      label? Pay attention to hedged phrasing ("ideally", "strong plus",
      "familiarity with") — these are where the classifier will be wrong and
      where a wrong gold label is most damaging.
- [ ] **`cue`.** Does it quote the wording that justifies the classification?

### 3. Numbers and education

- [ ] **`experience_years`.** Does it follow from year ranges in the text? If
      the document gives no basis, the correct value is `null`, not a guess.
- [ ] **`education`.** Degree, field, institution and year correct? Omitted
      fields should be `null`, not invented.

### 4. The document itself

- [ ] **Readable as a real document?** If a free-written example is incoherent
      or contradicts itself, mark it `drop` — a bad document makes a bad test
      item regardless of its label.
- [ ] **No real identities.** Synthetic names must be fictional. Flag anything
      that looks like a real person, company or institution.

## Labelling convention

Fill in each item below before reviewing, and apply it the same way to all 60
examples. It decides what counts as gold, so it is written down once rather
than decided per document. Left blank on purpose: the convention is the
reviewer's decision.

- **Title, education and header mentions** (a skill word inside a job title, a
  degree field, or the top lines of the document):

  TODO (reviewer):

- **Aspirational mentions** ("still learning", "currently exploring", "keen to
  pick up"):

  TODO (reviewer):

- **Negated mentions** ("no experience with", "not required"):

  TODO (reviewer):

## Recording your decisions

Run `python scripts/review_labels.py apply`. It is all-or-nothing: if any
reviewed file fails (a quote not in the document, a schema violation such as a
JD skill without `requirement`), nothing is written and every problem is
listed.

| You set | Effect |
|---|---|
| `"reviewed": true` (label unchanged) | stored as `human_verified` |
| `"reviewed": true` (label edited) | your label is validated, stored, marked `human_verified` |
| `"drop": true` | removed from the test split; recorded in the manifest |
| neither | untouched, stays unverified |

Dropping is expected and healthy — the drop rate is reported in
`eval/results.md` as a data-quality statistic. Do not accept a label you are
unsure about to keep the count at 60. `apply` warns if the split falls below
the agreed floor of 50.

## Real CVs (~25, same tool)

```powershell
python scripts/review_labels.py status --labels data/external/djinni/labeling/real_cvs.jsonl --review-dir data/external/djinni/labeling/review
```

These start with **empty** skill lists on purpose (pre-filling would anchor you
toward an extractor). Add every skill with its `evidence_text`. Leave
`experience_years` as pre-filled: it comes from the platform's own field, and
is `null` where the platform top-coded it (`11` means "more than 10").
They live under `data/external/` and are never committed.

## Calibration: do the first five slowly

Label the first five examples carefully and deliberately, then re-read them.
Most inconsistency in hand-labelling comes from the labeller's own standard
drifting partway through — particularly on borderline must-have/nice-to-have
calls. Decide your rule early, write it down below, and apply it mechanically
afterwards.

**My borderline rule (fill this in):**

```
e.g. "familiarity with X" -> nice_to_have
     "working knowledge of X" -> must_have
     "X a plus" -> nice_to_have
```

Record it here, because the report needs to state the annotation standard, not
just the resulting numbers.

## When you are done

```powershell
python scripts/review_labels.py apply
python -m pytest tests/test_dataset_splits.py
```

Confirms no leakage, no manifest drift, and that every test record is now
`human_verified`. Then the evaluation harness will accept the split and Phase 2
can produce real numbers.

### Only now: close Phase 1 in git

**Do not merge or tag before this point.** The `phase-1` tag is meant to mark a
dataset whose test labels a human has signed off; tagging a split that is still
machine-labelled would attach the claim to data that does not support it, and
tags get pushed and referenced in the report.

```powershell
python -m pytest tests/                       # expect all green
git add -A ; git commit -m "Verify the 60-example test split by hand"
git checkout main
git merge --no-ff phase-1-data
git tag -a phase-1 -m "Phase 1: data foundation, test split human-verified"
```

Then `git log --oneline --graph --decorate` to confirm the tag sits on the
merge, and start Phase 2 on a fresh branch (`git checkout -b phase-2-eval`).
