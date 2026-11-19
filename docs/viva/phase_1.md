# Viva Q&A — Phase 1: Data Foundation

Questions an examiner could reasonably ask about this phase, with short
plain-language answers.

---

### 1. How do you know your synthetic labels are correct?

The templated labels are correct **by construction**: the generator records the
exact character position of each skill *as it writes it*, so the label is a
by-product of generation, not an interpretation of the text. Before writing, it
asserts that the text is already normalised (so positions cannot shift later)
and that every recorded span slices back to exactly the word it claims.

The free-written labels are weaker — a model proposes them — so they are marked
`model_prefilled` and are not ground truth until a human corrects them. The model
is never asked for character positions, because language models cannot count
characters; it quotes a snippet and the position is found by searching. A quote
that isn't in the document rejects the example.

### 2. Isn't training on templates just teaching the model your templates?

That is the main risk, so the vocabulary is partitioned. Companies, roles,
headings, bullet wording and JD cue phrases are split into disjoint `train` and
`heldout` pools. The test set is filled by quota — 30 free-written plus 30
held-out-template examples — and **held-out examples are never trained on**; any
not used in test go to validation, and the split script raises an error rather
than leak them. Results are reported as separate columns per subset, so a model
that only memorised templates shows a visible gap.

An early version of the split logic would have filled the whole test set with
free-written examples and pushed leftover held-out examples into training. Both
were caught by checking the logic against the real data volumes, and both are
now covered by tests.

### 3. You found that `experience_years` was random. Why did that matter?

It would have taught the model to hallucinate. The label said "3 years" while the
document gave no basis for it, so the only way to reduce training loss on that
field is to guess a plausible number — the exact behaviour the hallucination
metric measures. We would have trained the failure in and then reported it as a
property of the model.

Now resumes state explicit year ranges and the label is their sum. A test parses
the ranges back out of the text and checks the arithmetic.

### 4. Many resume datasets on Hugging Face are MIT-licensed. Why reject them?

A licence tag records what the uploader *claimed*, not what they had the right to
grant. Most are re-uploads of scraped real resumes containing names, phones and
emails; whoever scraped them cannot license them.

The Djinni corpus was accepted because its provenance holds up: the data was
provided by the platform that owns it, anonymised before release, described in a
peer-reviewed paper (UNLP @ LREC-COLING 2024), and published by a named academic
group.

### 5. The Djinni card says the CVs are anonymised. Did you check?

Yes, by measurement. A scan of 2,000 random CVs found **no emails and one phone
number** — contact details were genuinely removed — but URLs in 1.6% and
age or gender statements in under 6%. So scrubbing is necessary, and it runs on
every Djinni document. The report records only counts and character-shape
sketches, never the matched text, so the audit itself can't leak anything.

The scan also found a bug in our own scrubber: it flagged "photo" in 19 CVs, and
all 19 were *skills* like "photo editing" on design CVs. The rule now needs
context such as "photo attached"; the re-run finds 0.

We also measured that the experience field is top-coded — 11 means "more than
10" — so those rows are excluded from the experience-years error metric.

### 6. Your PII scrubber nearly damaged the dataset. How?

A failing test for one phone format exposed a worse problem: the original
pattern was essentially "digits, separator, digits", which also matches date
ranges like `2022-2024`. Those ranges are exactly what `experience_years` is
computed from, so the scrubber would have silently deleted the evidence for a
field we were training the model to extract. Phone matches now need positive
evidence — a country code, a bracketed area code, or 10–12 digits in a row — and
a regression test checks that date ranges survive.

### 7. How do you guarantee no leakage between train and test?

Every document gets a SHA-256 hash of its text. Allocation is by hash, and the
hash ignores labels, since the same document in two splits is leakage even if
its labels differ. Tests check the allocation function and the files on disk,
including that they still match the hashes in `SPLIT_MANIFEST.json`.

Splits are written once: the script refuses to overwrite them, because
re-splitting would silently invalidate every reported number. That is also why
they are not frozen yet — freezing before the free-written batch exists would
fill its half of the test quota with training templates, permanently.

### 8. You generate data through a paid gateway. May you train on its output?

We checked rather than assumed. DeepSeek's own terms explicitly allow training
other models on outputs. But we are the *gateway's* customer, and its terms say
nothing either way. Silence is not prohibition, and its one relevant clause
(don't infringe IP) points back to DeepSeek, which permits it. So we proceed,
document the gap, and have asked the gateway for written confirmation.

The same gateway also serves Anthropic and OpenAI models, whose terms *do*
forbid this. So the generator refuses any model that isn't `deepseek/*` — in
code, not by convention, because a convention is easy to forget while swapping
models.
