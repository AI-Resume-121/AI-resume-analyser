# Phase 2 viva: the token-classification fine-tune

Examiner questions and plain-language answers. Every number here was measured
on this machine and is reproducible with the commands shown.

## Hardware and setup

| | |
|---|---|
| GPU | NVIDIA GeForce RTX 3050 Laptop, 4096 MiB VRAM |
| Driver / CUDA | 617.42 / 13.4 |
| torch | 2.14.1+cu130, `torch.cuda.is_available() == True` |
| Model | `distilbert-base-uncased`, 3-label token classification |
| Precision | fp16 autocast with gradient scaler |
| Batch | 16, no gradient accumulation needed (peak 1.50 GiB of 4.0) |
| Throughput | 0.274 s/step (median 0.262), 46 steps/epoch, ~12.6 s/epoch |

```
python -m pip install -r training/requirements.txt --extra-index-url https://download.pytorch.org/whl/cu130
python -c "import torch; print(torch.cuda.is_available())"
python training/bio_dataset.py --split train
python training/train_bio.py --time-steps 20
python training/train_bio.py --seeds 11 22 33 --epochs 5
```

## Result

Validation, exact-span F1, three seeds:

| seed | F1 |
|---|---|
| 11 | 0.8979 |
| 22 | 0.8973 |
| 33 | 0.8913 |
| **mean** | **0.8955** (sd 0.0036, 95% CI [0.8913, 0.8996]) |

**This is the validation split, not the test split.** The test split has not
been touched and its 60 examples are still 0/60 human-verified, so no
headline accuracy claim can be made yet.

---

## Q1. Why a token classifier instead of prompting a large language model?

Because the task is to find *where* a skill is stated, not to produce prose
about it. A token classifier labels each word-piece, so every predicted skill
comes with the character span it came from, and the output cannot be
malformed. A generative model has to be asked for JSON and can return
something that does not parse, or name a skill that is not in the document at
all.

The honest trade-off: this also removes two metrics the project had planned.
A BIO tagger cannot emit invalid JSON and cannot invent a skill absent from
the text, so **JSON-validity rate and hallucinated-skill rate are both
trivially perfect and therefore meaningless** for this model. They remain
meaningful for the prompt-only and few-shot baselines, which is where they will
be reported.

## Q2. Your evidence spans were 37% whole clauses. How is that not a broken dataset?

They were built for a different job. The spans exist to prove *grounding* -
that a claimed skill is actually supported by the document - and a clause
containing the skill does prove that. The span for `React.js` was
`"Comfortable with React.js and Node, still learning to enjoy "`, which is
correct evidence at the wrong granularity.

It is the wrong granularity for token classification, because labelling that
whole clause `B-SKILL I-SKILL I-SKILL…` teaches the model that the sentence is
the entity. Measured consequences before the fix: 24.3% of all tokens labelled
as entity, 627 spans in the train split sharing a start/end pair with another
skill, and 764 of 5072 spans (15%) discarded as overlapping.

The fix narrows each span to the mention inside it, searching **only within the
evidence span** - so the span still does its other job of saying which mention
is meant when a skill appears more than once - using the project's canonical
matcher, the same rule the hallucination metric uses.

| | before | after |
|---|---|---|
| spans aligned | 84.9% | **99.6%** |
| dropped as overlapping | 764 | 20 |
| entity token share | 24.3% | 12.6% |

## Q3. Four spans still cannot be narrowed. What are they?

Seven of the original eight were canonical-versus-surface mismatches: a gold
label of `Node.js` over text reading `Node`, `CI/CD` over `CI pipelines`,
`Bash scripting` over `shell automation`. Making the narrowing alias-aware
resolved those, leaving four.

One of the four looks like a genuine label error: the skill `Playwright` in
`res-free-00108` has the evidence span `"Wrote TSQL queries to seed and verify
test data"`, which contains nothing related to Playwright. It is in the
**train** split, so it cannot corrupt the evaluation, but it is recorded here
rather than quietly dropped.

## Q4. Why report the mean of three seeds rather than your best run?

Because the best of three is a biased estimate - it is the maximum of a random
sample, and reporting it would overstate the model by roughly the spread of
that sample. With 490 training documents the seed-to-seed spread is not
negligible relative to the differences the project wants to measure between
baselines.

As it happened the spread was small here (sd 0.0036), which is itself the
useful finding: it means a later comparison showing a 1-point F1 difference
between two models would be a real difference and not seed noise. That could
only be known by running the seeds.

## Q5. Why span-level F1 and not token accuracy?

Token accuracy is inflated by the class imbalance: 87% of tokens are labelled
`O`, so a model that predicted `O` everywhere would score about 87%. The
reported metric counts an entity correct only when both its boundaries are
exactly right, and it is the same unit the taxonomy baseline and the prompt
baselines are scored on, so the numbers are comparable.

## Q6. What is the gradient scaler for, and what did it break?

fp16 has a much smaller exponent range than fp32, so small gradients round to
zero and the model silently stops learning. The scaler multiplies the loss by a
large factor before the backward pass and divides it out afterwards, keeping
gradients inside the representable range.

It also *skips* the optimizer step whenever it finds an inf or nan, which it
does on the first steps while calibrating. The first version of the trainer
stepped the learning-rate scheduler regardless, so the schedule advanced on
updates that never happened and drifted out of sync with training. Measured: 2
skipped steps per seed. The trainer now advances the schedule only when the
scaler did not reduce its scale, and reports the count.

## Q7. Why is there no bert-base comparison?

The rule set for this project was to add it only with 6 GB of VRAM or more, and
this machine has 4 GB. Worth noting against that rule: measured peak usage at
batch 16 was only **1.50 GiB**, so bert-base would very likely fit. It is an
available single ablation, not a blocked one.

## Q8. What would you fix first given more time?

Checkpoint selection. Seed 11 peaked at 0.9070 on epoch 4 and finished epoch 5
at 0.8979, so the model is mildly past its best by the end of training. The
reported figure is deliberately the **final** epoch rather than the best one,
because picking the best epoch per seed and then averaging would leak the
validation split into the result. Selecting a checkpoint on validation and
reporting it on test is the correct version of that, and is the right next step.
