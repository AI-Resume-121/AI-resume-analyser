"""Human review of gold labels: export to editable files, then apply corrections.

    python scripts/review_labels.py export     # splits/test.jsonl -> review/*.json + *.txt
    python scripts/review_labels.py status     # how many are reviewed
    python scripts/review_labels.py refresh-hints  # re-run the finder, keep all review work
    python scripts/review_labels.py apply      # validate + write back as human_verified

Each example becomes two files in the review directory:

    <id>.txt   the document, read-only (edits here are ignored)
    <id>.json  the label - edit this, then set "reviewed": true
               (or set "drop": true for an unusable document)

You edit evidence *text*, never character offsets. ``apply`` recomputes offsets
by locating each quote in the document (nearest to its old position, so editing
one mention of a repeated skill cannot jump to another) and refuses any quote
that does not occur verbatim. Hand-maintained offsets would be the single most
likely source of silent label errors, so they are kept out of human hands.

The same tool serves the real-CV labelling set:

    python scripts/review_labels.py export \\
        --labels data/external/djinni/labeling/real_cvs.jsonl \\
        --review-dir data/external/djinni/labeling/review
"""

from __future__ import annotations

import sys as _sys

# Generated documents contain characters cp1252 cannot encode (non-breaking
# hyphens, dashes, quotes). Without this, printing a rejection reason kills
# the script on Windows *after* the data is written - the work survives but
# the summary is lost and the exit looks like a crash.
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from pydantic import ValidationError  # noqa: E402

from app.core.config import PROJECT_ROOT  # noqa: E402
from app.llm.schema import (  # noqa: E402
    EvidenceSpan,
    ExtractedSkill,
    JobExtraction,
    ResumeExtraction,
)
from app.parsing.section_segmenter import section_for_offset, segment_sections  # noqa: E402
from app.skills.normalizer import load_alias_map  # noqa: E402
from app.skills.resolver import build_concept_index  # noqa: E402
from app.skills.taxonomy import load_taxonomy  # noqa: E402
from data.gen.instruct_schema import (  # noqa: E402
    InstructExample,
    LabelSource,
    TaskKind,
    dump_output,
    read_jsonl,
    write_jsonl,
)
from app.skills.evidence import is_short_skill  # noqa: E402
from app.skills.unlabelled import build_vocabulary, find_unlabelled  # noqa: E402
from data.gen.spans import SpanNotFound, locate_span  # noqa: E402

DEFAULT_LABELS = PROJECT_ROOT / "data" / "instruct" / "splits" / "test.jsonl"
DEFAULT_REVIEW_DIR = PROJECT_ROOT / "data" / "instruct" / "review"


def to_editable(
    example: InstructExample,
    vocabulary: list[tuple[str, str, bool]] | None = None,
    *,
    resolve=None,
) -> dict[str, Any]:
    """Convert a stored label into the human-editable form."""
    output = dict(example.output)
    skills = [
        {
            "name": skill["name"],
            "evidence_text": skill["evidence_span"]["text"],
            "section": skill.get("section"),
            "requirement": skill.get("requirement"),
            "cue": skill.get("cue"),
            # Position hint only, used to disambiguate repeated quotes.
            "start_hint": skill["evidence_span"]["start"],
        }
        for skill in output.pop("skills", [])
    ]
    output.pop("schema_version", None)

    # Skills under three alphanumeric characters are matched case-sensitively
    # and can still hit an unrelated letter ("R" in "R&D", "Go" in "go to
    # market"), so their spans need a human eye. Flagged per example rather
    # than left for the reviewer to notice.
    short = sorted({s["name"] for s in skills if is_short_skill(s["name"])})
    editable = {
        "id": example.id,
        "task": example.task.value,
        "reviewed": example.provenance.human_verified,
        "drop": False,
        "notes": "",
    }
    if short:
        editable["CHECK_SHORT_SKILL_SPANS"] = short

    # Skills the document mentions that gold omits. A gold label decides what
    # counts as a miss for every system under evaluation, so an omission here
    # would silently penalise every system that finds the skill. Body-context
    # entries sort first: the rest sit in a degree field, a job title or a
    # header, where a skill word names a qualification or a role.
    if vocabulary is not None:
        extras = find_unlabelled(example.input, example.output["skills"], vocabulary,
                                 resolve=resolve)
        if extras:
            editable["MAYBE_MISSING_FROM_GOLD"] = [
                {
                    "skill": extra.surface,
                    "where": extra.context_kind,
                    "quote": extra.quote,
                    "add_to_gold": False,
                }
                for extra in sorted(extras, key=lambda e: (not e.likely_real, e.start))
            ]
    editable["label"] = {"skills": skills, **output}
    return editable


def from_editable(
    edited: dict[str, Any], document: str, task: TaskKind
) -> ResumeExtraction | JobExtraction:
    """Rebuild a validated extraction from the edited form.

    Raises:
        SpanNotFound: If an evidence quote does not occur in the document.
        ValidationError: If the label violates the schema.
    """
    index = build_concept_index(load_taxonomy(), load_alias_map())
    sections = segment_sections(document)
    label = dict(edited["label"])

    skills: list[ExtractedSkill] = []
    for entry in label.pop("skills", []):
        start, end = locate_span(document, entry["evidence_text"], near=entry.get("start_hint"))
        skills.append(
            ExtractedSkill(
                name=entry["name"],
                # Re-resolved against the active taxonomy rather than trusted
                # from the file, so labels survive the switch to ESCO.
                canonical_id=index.resolve(entry["name"]),
                evidence_span=EvidenceSpan(start=start, end=end, text=document[start:end]),
                section=entry.get("section") or section_for_offset(sections, start),
                requirement=entry.get("requirement"),
                cue=entry.get("cue"),
            )
        )

    model = JobExtraction if task is TaskKind.JOB else ResumeExtraction
    return model.model_validate({"skills": skills, **label})


def export(labels: Path, review_dir: Path, *, overwrite: bool) -> None:
    """Write one .txt + .json pair per example."""
    review_dir.mkdir(parents=True, exist_ok=True)
    vocabulary = build_vocabulary(load_taxonomy(), load_alias_map())
    written = skipped = 0
    for example in read_jsonl(labels):
        json_path = review_dir / f"{example.id}.json"
        if json_path.exists() and not overwrite:
            skipped += 1  # never clobber work in progress
            continue
        (review_dir / f"{example.id}.txt").write_text(example.input, encoding="utf-8")
        json_path.write_text(
            json.dumps(to_editable(example, vocabulary), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        written += 1
    print(f"exported {written}, kept {skipped} existing review file(s) -> {review_dir}")
    flagged = sorted(
        path.stem for path in review_dir.glob("*.json")
        if "CHECK_SHORT_SKILL_SPANS" in path.read_text(encoding="utf-8")
    )
    if flagged:
        print()
        print(f"{len(flagged)} example(s) contain a short, case-sensitively matched "
              "skill (C, R, Go, ...).")
        print("Check those spans point at the skill and not an unrelated letter:")
        for name in flagged:
            print(f"  {name}")

    _print_unlabelled_summary(review_dir)


def _print_unlabelled_summary(review_dir: Path) -> None:
    """Summarise possible missing gold skills across the exported files."""
    from collections import Counter

    docs_with = total = body_docs = 0
    kinds: Counter[str] = Counter()
    for path in sorted(review_dir.glob("*.json")):
        extras = json.loads(path.read_text(encoding="utf-8")).get(
            "MAYBE_MISSING_FROM_GOLD"
        ) or []
        if not extras:
            continue
        docs_with += 1
        total += len(extras)
        kinds.update(entry["where"] for entry in extras)
        if any(entry["where"] == "body" for entry in extras):
            body_docs += 1

    if not total:
        return
    print()
    print(f"{total} possible missing gold skill(s) across {docs_with} document(s).")
    print(f"  by context: {dict(kinds)}")
    print(f"  {kinds.get('body', 0)} sit in body text, across {body_docs} document(s) "
          "- read those first.")
    print("  The rest sit in a degree field, a job title or a header line, where a")
    print("  skill word names a qualification or a role rather than a claim to it.")
    print('  Set "add_to_gold": true on any you accept, and add it to label.skills.')


HINTS = "MAYBE_MISSING_FROM_GOLD"


def _hint_keys(editable: dict[str, Any]) -> set[tuple[str, str]]:
    """Collect skill and location pairs from editable hints."""
    return {(h["skill"], h["where"]) for h in editable.get(HINTS, [])}


def is_pristine(existing: dict[str, Any], fresh: dict[str, Any]) -> tuple[bool, str]:
    """True when a review file carries no human work, so its hints may be redone.

    Anything a person can change counts as work: ``reviewed``, ``drop``,
    ``notes``, any ``add_to_gold`` tick, and any edit to the label or other
    fields. Only the hint list itself may differ from a fresh export.
    """
    if existing.get("reviewed"):
        return False, "reviewed"
    if existing.get("drop"):
        return False, "drop"
    if existing.get("notes"):
        return False, "notes"
    if any(h.get("add_to_gold") for h in existing.get(HINTS, [])):
        return False, "add_to_gold ticked"
    strip = lambda d: {k: v for k, v in d.items() if k != HINTS}  # noqa: E731
    if strip(existing) != strip(fresh):
        return False, "edited"
    return True, ""


def refresh_hints(labels: Path, review_dir: Path) -> list[dict[str, Any]]:
    """Re-run the finder and rewrite hints only in files with no human work.

    ``export --overwrite`` would replace every file, reviewed ones included;
    plain ``export`` skips every existing file. This is the narrow middle: a
    file is rewritten only when :func:`is_pristine` holds, and otherwise left
    byte-for-byte as it is. Returns one record per example, counts only.
    """
    from app.skills.unlabelled import gold_resolver

    taxonomy, alias_map = load_taxonomy(), load_alias_map()
    vocabulary = build_vocabulary(taxonomy, alias_map)
    resolve = gold_resolver(taxonomy, alias_map)
    records = []
    for example in read_jsonl(labels):
        fresh = to_editable(example, vocabulary, resolve=resolve)
        path = review_dir / f"{example.id}.json"
        new_keys = _hint_keys(fresh)
        if not path.exists():
            existing, pristine, reason = {}, True, ""
        else:
            existing = json.loads(path.read_text(encoding="utf-8"))
            pristine, reason = is_pristine(existing, fresh)
        old_keys = _hint_keys(existing)
        record = {"id": example.id, "old": len(old_keys), "new": len(new_keys),
                  "added": len(new_keys - old_keys), "removed": len(old_keys - new_keys),
                  "action": "refreshed" if pristine else f"kept ({reason})"}
        if pristine and (not path.exists() or existing != fresh):
            (review_dir / f"{example.id}.txt").write_text(example.input, encoding="utf-8")
            path.write_text(json.dumps(fresh, indent=2, ensure_ascii=False) + "\n",
                            encoding="utf-8")
        elif pristine:
            record["action"] = "unchanged"
        records.append(record)
    return records


def status(labels: Path, review_dir: Path) -> None:
    """Report review progress."""
    examples = read_jsonl(labels)
    reviewed = [
        e.id
        for e in examples
        if (review_dir / f"{e.id}.json").exists()
        and json.loads((review_dir / f"{e.id}.json").read_text(encoding="utf-8"))["reviewed"]
    ]
    applied = sum(1 for e in examples if e.provenance.human_verified)
    print(f"{len(reviewed)}/{len(examples)} marked reviewed, {applied} applied as human_verified")


#: Agreed minimum test size. Dropping below it means pulling replacements
#: before any number is reported.
MIN_TEST_SIZE = 50


def apply(labels: Path, review_dir: Path) -> int:
    """Validate reviewed files and write them back. Returns an exit code.

    Reviewed examples become ``human_verified``; examples marked ``drop`` leave
    the split. Unreviewed examples are untouched and stay unverified - the
    evaluation harness refuses unverified test labels, so partial progress is
    safe to apply.
    """
    examples = read_jsonl(labels)
    errors: list[str] = []
    kept: list[InstructExample] = []
    dropped: list[str] = []
    applied = 0

    for example in examples:
        path = review_dir / f"{example.id}.json"
        edited = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        if edited.get("drop"):
            dropped.append(example.id)
            continue
        kept.append(example)
        if not edited.get("reviewed"):
            continue
        try:
            extraction = from_editable(edited, example.input, example.task)
        except (SpanNotFound, ValidationError, KeyError) as exc:
            errors.append(f"{example.id}: {exc}")
            continue

        example.output = dump_output(extraction)
        example.provenance.label_source = LabelSource.HUMAN_VERIFIED
        example.provenance.human_verified = True
        if edited.get("notes", "").strip():
            example.provenance.note = "; ".join(
                part for part in (example.provenance.note, f"review: {edited['notes'].strip()}") if part
            )
        applied += 1

    if errors:
        # All-or-nothing: a half-applied review is harder to reason about than
        # none, so nothing is written until every reviewed file validates.
        print(f"{len(errors)} reviewed file(s) failed validation; nothing written:")
        for line in errors:
            print(f"  - {line}")
        return 1

    write_jsonl(kept, labels)
    _refresh_manifest(labels, kept, dropped)
    verified = sum(1 for e in kept if e.provenance.human_verified)
    print(f"applied {applied}; dropped {len(dropped)}; {verified}/{len(kept)} now human_verified")
    if labels.stem == "test" and len(kept) < MIN_TEST_SIZE:
        print(f"WARNING: {len(kept)} test examples is below the agreed floor of {MIN_TEST_SIZE}.")
    return 0


def _refresh_manifest(labels: Path, examples: list[InstructExample], dropped: list[str]) -> None:
    """Update the split summary after labels change or examples are dropped.

    Content hashes cover document text only, so label edits cannot change them;
    the only permitted hash change is removal by an explicit drop.
    """
    from data.gen.make_splits import MANIFEST_PATH, _describe

    if labels.parent != MANIFEST_PATH.parent or not MANIFEST_PATH.exists():
        return
    manifest = json.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    split = labels.stem
    if split not in manifest["splits"]:
        return
    before = set(manifest["splits"][split]["content_hashes"])
    summary = _describe(examples)
    if not set(summary["content_hashes"]) <= before:
        raise SystemExit("review changed document text - refusing to update manifest")
    manifest["splits"][split] = summary
    manifest.setdefault("dropped_in_review", {}).setdefault(split, [])
    manifest["dropped_in_review"][split] = sorted(
        set(manifest["dropped_in_review"][split]) | set(dropped)
    )
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def main() -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("command", choices=["export", "status", "apply", "refresh-hints"])
    parser.add_argument("--labels", type=Path, default=DEFAULT_LABELS)
    parser.add_argument("--review-dir", type=Path, default=DEFAULT_REVIEW_DIR)
    parser.add_argument("--overwrite", action="store_true", help="export: replace existing files")
    args = parser.parse_args()

    if not args.labels.exists():
        print(f"{args.labels} not found - freeze the splits first (python -m data.gen.make_splits)")
        return 2
    if args.command == "export":
        export(args.labels, args.review_dir, overwrite=args.overwrite)
    elif args.command == "status":
        status(args.labels, args.review_dir)
    elif args.command == "refresh-hints":
        records = refresh_hints(args.labels, args.review_dir)
        print(f"{'id':48} {'old':>4} {'new':>4} {'+':>3} {'-':>3}  action")
        for r in records:
            print(f"{r['id']:48} {r['old']:4} {r['new']:4} {r['added']:3} "
                  f"{r['removed']:3}  {r['action']}")
        changed = sum(1 for r in records if r["added"] or r["removed"])
        kept = sum(1 for r in records if r["action"].startswith("kept"))
        print(f"\n{changed} example(s) with changed hints; {kept} kept untouched "
              "because they carry review work")
    else:
        return apply(args.labels, args.review_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
