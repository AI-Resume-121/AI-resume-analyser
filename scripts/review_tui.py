"""Interactive reviewer for the test labels: one keystroke per example.

    python scripts/review_tui.py
    python scripts/review_tui.py --only bp-          # just the paired ones
    python scripts/review_tui.py --flagged           # only examples with a flag
    python scripts/review_tui.py --all               # include already-reviewed

Shows one example at a time - the document, its gold labels, and anything the
machine pre-check flagged - and records a verdict from a single key. Resumable:
already-reviewed examples are skipped unless ``--all``.

Keys:
    a   accept   label is correct; marks reviewed
    d   drop     unusable document; leaves the test split
    e   edit     open the label in $EDITOR, then accept
    n   note     add a note (then choose again)
    s   skip     decide later
    b   back     revisit the previous example
    q   quit     save and stop

This writes ``reviewed``/``drop``/``notes`` into the review files only. It never
decides a verdict itself, and ``apply`` still validates every edited label
before anything reaches the split.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

from app.core.config import PROJECT_ROOT  # noqa: E402
from data.gen.instruct_schema import read_jsonl  # noqa: E402

TEST_PATH = PROJECT_ROOT / "data" / "instruct" / "splits" / "test.jsonl"
REVIEW_DIR = PROJECT_ROOT / "data" / "instruct" / "review"

#: Terminal width to wrap the document at.
WIDTH = 96


def _read_key() -> str:
    """Read one keypress without waiting for Enter, falling back to a line."""
    try:
        import msvcrt  # Windows

        return msvcrt.getwch().lower()
    except ImportError:
        pass
    try:
        import termios
        import tty

        fd = sys.stdin.fileno()
        saved = termios.tcgetattr(fd)
        try:
            tty.setraw(fd)
            return sys.stdin.read(1).lower()
        finally:
            termios.tcsetattr(fd, termios.TCSADRAIN, saved)
    except Exception:
        return (sys.stdin.readline().strip() or "s")[:1].lower()


def _clear() -> None:
    """Clear the terminal before drawing the next review screen."""
    print("\033[2J\033[H", end="")


def _rule(char: str = "-") -> str:
    """Build a full-width separator line for the review screen."""
    return char * WIDTH


def render(example, data: dict, position: str) -> None:
    """Print one example: flags first, then labels, then the document."""
    _clear()
    print(_rule("="))
    print(f" {position}  {example.id}")
    print(f" task: {example.task.value}"
          f"   reviewed: {data.get('reviewed')}   drop: {data.get('drop')}")
    if data.get("notes"):
        print(f" notes: {data['notes']}")
    print(_rule("="))

    short = data.get("CHECK_SHORT_SKILL_SPANS")
    if short:
        print(f"!! SHORT SKILLS {short} - check each span points at the skill,")
        print("   not a letter inside another word. These match case-sensitively.")
    extras = data.get("MAYBE_MISSING_FROM_GOLD") or []
    body = [e for e in extras if e["where"] == "body"]
    if body:
        print(f"!! MENTIONED IN BODY, ABSENT FROM GOLD ({len(body)}):")
        for entry in body:
            print(f"     {entry['skill']}")
            print(f"       ...{entry['quote'][:WIDTH - 10]}...")
    other = [e for e in extras if e["where"] != "body"]
    if other:
        print(f"   ({len(other)} more in a degree field / title / header - "
              "usually not skill claims)")
    if short or body or other:
        print(_rule())

    label = data["label"]
    years = label.get("experience_years", label.get("experience_years_required"))
    print(f"GOLD  experience_years={years}  skills={len(label['skills'])}")
    for skill in label["skills"]:
        requirement = f" [{skill['requirement']}]" if skill.get("requirement") else ""
        cue = f"  cue={skill['cue']!r}" if skill.get("cue") else ""
        print(f"   {skill['name']}{requirement}  <- {skill['evidence_text'][:52]!r}{cue}")
    education = label.get("education") or label.get("education_required") or []
    for entry in education:
        print(f"   education: {entry}")

    print(_rule())
    text = (REVIEW_DIR / f"{example.id}.txt").read_text(encoding="utf-8")
    for line in text.split("\n"):
        while len(line) > WIDTH:
            cut = line.rfind(" ", 0, WIDTH)
            cut = cut if cut > 40 else WIDTH
            print(line[:cut])
            line = line[cut:].lstrip()
        print(line)
    print(_rule("="))
    print(" [a]ccept  [d]rop  [e]dit  [n]ote  [s]kip  [b]ack  [q]uit")


def save(path: Path, data: dict) -> None:
    """Write the current review record as formatted JSON."""
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def open_editor(path: Path) -> None:
    """Open the label file in $EDITOR (or Notepad) and wait."""
    editor = os.environ.get("EDITOR") or ("notepad" if os.name == "nt" else "nano")
    try:
        subprocess.run([editor, str(path)], check=False)
    except FileNotFoundError:
        print(f"\n  could not launch {editor!r}. Edit {path} by hand, then press any key.")
        _read_key()


def main() -> int:
    """Run the reviewer. Returns a process exit code."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", default="", help="Only ids containing this.")
    parser.add_argument("--flagged", action="store_true",
                        help="Only examples with a short-skill or body-extra flag.")
    parser.add_argument("--all", action="store_true",
                        help="Include examples already marked reviewed.")
    args = parser.parse_args()

    if not REVIEW_DIR.exists():
        print("No review files. Run: python scripts/review_labels.py export", file=sys.stderr)
        return 2

    queue = []
    for example in read_jsonl(TEST_PATH):
        path = REVIEW_DIR / f"{example.id}.json"
        if not path.exists() or args.only not in example.id:
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if data.get("reviewed") and not args.all:
            continue
        if args.flagged and not (
            data.get("CHECK_SHORT_SKILL_SPANS")
            or any(e["where"] == "body" for e in data.get("MAYBE_MISSING_FROM_GOLD") or [])
        ):
            continue
        queue.append((example, path))

    if not queue:
        print("Nothing to review with those filters.")
        return 0

    verdicts: dict[str, str] = {}
    index = 0
    while 0 <= index < len(queue):
        example, path = queue[index]
        data = json.loads(path.read_text(encoding="utf-8"))
        render(example, data, f"{index + 1}/{len(queue)}")
        key = _read_key()

        if key == "q":
            break
        if key == "b":
            index = max(index - 1, 0)
            continue
        if key == "s":
            index += 1
            continue
        if key == "n":
            print("\n  note: ", end="", flush=True)
            data["notes"] = sys.stdin.readline().strip()
            save(path, data)
            continue
        if key == "e":
            open_editor(path)
            data = json.loads(path.read_text(encoding="utf-8"))
            data["reviewed"] = True
            save(path, data)
            verdicts[example.id] = "edited"
            index += 1
            continue
        if key == "a":
            data["reviewed"] = True
            data["drop"] = False
            save(path, data)
            verdicts[example.id] = "accepted"
            index += 1
            continue
        if key == "d":
            data["drop"] = True
            data["reviewed"] = False
            save(path, data)
            verdicts[example.id] = "dropped"
            index += 1
            continue

    _clear()
    done = sum(1 for p in REVIEW_DIR.glob("*.json")
               if json.loads(p.read_text(encoding="utf-8")).get("reviewed"))
    dropped = sum(1 for p in REVIEW_DIR.glob("*.json")
                  if json.loads(p.read_text(encoding="utf-8")).get("drop"))
    print(f"this session: {len(verdicts)} verdict(s)")
    for example_id, verdict in verdicts.items():
        print(f"  {verdict:9} {example_id}")
    print()
    print(f"overall: {done} marked reviewed, {dropped} marked drop, of 60")
    print()
    print("Next: python scripts/review_labels.py apply")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
