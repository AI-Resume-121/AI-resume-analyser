# Contributions

Two-student B.Tech CSE final-year project. The course assesses each member's
commits, so **each student commits their own work from their own clone.**
Neither student configures git identity on the other's behalf.

## Identity setup (run once per clone, by that clone's owner)

```bash
git config user.name  "Your Full Name"
git config user.email "your-github-email@example.com"
git config core.hooksPath .githooks     # activates the pre-commit guard
```

Use the email attached to your GitHub account, or commits will not be
attributed to you on GitHub. Verify with `git config --list --local`.

These are **local** settings (no `--global`), so the two clones stay distinct
even on a shared machine.

## Module ownership

The split follows the phase plan so the two tracks can proceed in parallel
after Phase 1, with a clean interface between them: Student A produces the
extraction model and the numbers; Student B turns them into a running service.

### Student A — data, training, evaluation

| Area | Paths |
|---|---|
| Parsing and normalisation | `app/parsing/` |
| Skills taxonomy and aliases | `app/skills/`, `data/taxonomy/` |
| Extraction schema | `app/llm/schema.py` |
| Dataset generation and splits | `data/gen/`, `data/DATASET.md` |
| Fine-tuning | `training/` |
| Evaluation harness, ablations, error analysis | `eval/` |
| Matching and scoring | `app/matching/` |

### Student B — service, interface, deployment

| Area | Paths |
|---|---|
| Database models and repository | `app/db/` |
| API routers and schemas | `app/api/`, `app/main.py` |
| Gap analysis | `app/gap/` |
| Suggestions (rules + grounded LLM) | `app/suggestions/` |
| Frontend | `frontend/` |
| Docker, deployment, CI | `Dockerfile`, `deploy/` |
| Serving runtime | `app/llm/gguf_runner.py` |

### Shared

`app/core/`, `README.md`, `docs/`, `tests/` — whoever writes a module writes
its tests, in the same commit as the code.

The contract between the tracks is `app/llm/schema.py`. Changing it affects
both, so it changes by agreement, and the schema version is bumped.

## Commit conventions

Imperative mood, one logical change per commit:

```
Add PII scrubber and tests
Fix phone pattern matching employment date ranges
```

not `update`, `fixes`, or `wip`.

Phase branches (`phase-1-data`, `phase-2-eval`, …) merge to `main` when that
phase's gate passes; the merge commit is tagged (`phase-1`, `phase-2`, …).

## Declaration

Each student is responsible for being able to explain any work committed under
their name at the viva. Where an AI coding assistant was used, it is recorded
in `AI_DISCLOSURE.md`; commits drafted with assistance carry a `Co-Authored-By`
trailer. Using an assistant does not transfer responsibility for the result.

**Student A:** `<name>` — `<registration number>`
**Student B:** `<name>` — `<registration number>`
