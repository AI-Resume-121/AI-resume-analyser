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
