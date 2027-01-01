#!/usr/bin/env python3
"""Issue the next release codename from the user's Markdown queue."""
from contextlib import suppress
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
import random
import re
import string
import sys
from tempfile import NamedTemporaryFile

if __name__ == "__main__":
    sys.dont_write_bytecode = True
    # Direct execution puts only the command directory on the import path.
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.interface.codex import Codex, CodexError

SEED = Path(__file__).resolve().with_name("release-codenames.txt")
HISTORY = Path.home() / ".local/state/ai/nextrel/release-codenames.txt"
USAGE = "Usage: nextrel.py [--metrics | --init-history [PREVIOUS_HISTORY] | --help]"
LETTERS = string.ascii_uppercase
HEADER = "\n# Release names\n" + "-" * 58 + "\n"
THEMES = ("rivers", "islands", "towns", "mountains", "plants", "birds",
          "animals", "mythological figures", "stars", "minerals", "flowers")
SCHEMA = {
    "type": "object",
    "properties": {"names": {"type": "array", "items": {"type": "string"}}},
    "required": ["names"],
    "additionalProperties": False,
}


def valid(name):
    return isinstance(name, str) and 1 <= len(name) <= 9 and name.isalpha()


def parse_queue(text):
    if not text.strip():
        return HEADER, []
    header = re.match(r"\n# Release names\n-{3,}\n", text)
    if not header:
        raise ValueError("invalid queue header")
    rows = text[header.end():].splitlines()
    if len(rows) > 26:
        raise ValueError("too many queue rows")
    names = []
    for initial, row in zip(LETTERS[26 - len(rows):], rows):
        match = re.fullmatch(rf"\| {initial} \| ([^|]+) \|", row)
        if not match or not valid(match[1]) or match[1][0].upper() != initial:
            raise ValueError(f"expected a valid {initial} row in a consecutive queue ending at Z")
        names.append(match[1])
    return header[0], names


def render(header, names):
    return header + "".join(f"| {name[0].upper()} | {name} |\n" for name in names)


def print_metrics(metrics):
    # A closed stderr must not discard a completed request.
    with suppress(OSError, ValueError):
        print(json.dumps(asdict(metrics), indent=2), file=sys.stderr)


def generate(used, codex, show_metrics=False):
    theme = random.choice(THEMES)
    batch = {}
    needed = LETTERS
    for attempt in range(2):
        prompt = (
            f"Choose distinctive release codenames from the theme of {theme}. "
            f"Return exactly one word per initial, in this order: {' '.join(needed)}. "
            "Each word must have 1-9 letters only, start with its uppercase initial, "
            "and be unique ignoring case. No tools or file access."
        )
        if attempt:
            blocked = sorted(s for s in used if s[0].upper() in needed)
            prompt += "\nAvoid these taken names, ignoring case: " + ", ".join(blocked)
        try:
            result = codex.ask(prompt, schema=SCHEMA)
        except CodexError as exc:
            if show_metrics:
                print_metrics(exc.metrics)
            raise
        if show_metrics:
            print_metrics(result.metrics)
        reply = result.response
        if not isinstance(reply, dict) or set(reply) != {"names"}:
            raise ValueError("expected a names object from Codex")
        names = reply["names"]
        if not isinstance(names, list) or len(names) != len(needed):
            raise ValueError("wrong number of generated names")
        for initial, name in zip(needed, names):
            if not valid(name) or name[0].upper() != initial:
                raise ValueError(f"invalid generated name for {initial}")
            if name.casefold() not in used:
                batch[initial] = name
        needed = "".join(c for c in LETTERS if c not in batch)
        if not needed:
            result = [batch[c] for c in LETTERS]
            if len({s.casefold() for s in result}) != 26:
                raise ValueError("duplicate generated names")
            return result
    raise ValueError(f"generated names already used for {needed}")


def save(path, text):
    """Replace one file atomically, retaining existing permission bits."""
    with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as tmp:
        staged = Path(tmp.name)
        try:
            if path.exists():
                os.fchmod(tmp.fileno(), path.stat().st_mode & 0o777)
            tmp.write(text)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(staged, path)
        finally:
            staged.unlink(missing_ok=True)


def history_names(text):
    names = [s.strip() for s in text.splitlines() if s.strip()]
    used = {s.casefold(): s for s in names}
    if not names or not all(map(valid, names)) or len(used) != len(names):
        raise ValueError("empty, malformed or duplicate history")
    return used


def initialize(queue, history, previous):
    names = history_names(SEED.read_text(encoding="utf-8"))
    if previous is not None:
        names.update(history_names(previous.read_text(encoding="utf-8")))
    if queue.is_symlink():
        raise ValueError("queue must be a regular file")
    if queue.exists():
        _, pending = parse_queue(queue.read_text(encoding="utf-8"))
        if any(name.casefold() in names for name in pending):
            raise ValueError("queue overlaps history. Check the queue before importing.")
    history.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    # Publish a complete, private history only if no other invocation won the race.
    with NamedTemporaryFile(dir=history.parent, mode="w", encoding="utf-8") as tmp:
        tmp.write("\n".join(names.values()) + "\n")
        tmp.flush()
        os.fsync(tmp.fileno())
        try:
            os.link(tmp.name, history)
        except FileExistsError:
            raise ValueError(f"refusing to replace existing history at {history}") from None


def issue(queue, history, codex, show_metrics=False):
    # Lock a stable inode across file replacements and the entire Z rollover.
    lock = os.open(history.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(lock, fcntl.LOCK_EX)
        original = history.read_text(encoding="utf-8")
        used = set(history_names(original))
        if queue.is_symlink() or history.is_symlink() or queue.resolve() == history.resolve():
            raise ValueError("queue and history must be separate regular files")
        header, names = parse_queue(queue.read_text(encoding="utf-8") if queue.exists() else "")
        if any(s.casefold() in used for s in names):
            raise ValueError("queue overlaps history. Check the last history entry before editing.")
        if not names:
            names = generate(used, codex, show_metrics)
            save(queue, render(header, names))

        name = names[0]
        separator = "" if original.endswith("\n") else "\n"
        save(history, original + separator + name + "\n")
        try:
            save(queue, render(header, names[1:]))
        except OSError:
            save(history, original)
            raise
        try:
            print(name, flush=True)
        except (OSError, ValueError) as exc:
            # A pipe can fail after a partial write. Never issue this name twice.
            raise OSError(f"{name} recorded but stdout failed: {exc}") from exc
        if len(names) == 1:
            try:
                batch = generate(used | {name.casefold()}, codex, show_metrics)
                save(queue, render(header, batch))
            except (CodexError, OSError, ValueError) as exc:
                print(f"nextrel: Z issued. Refill failed: {exc}", file=sys.stderr)
    finally:
        os.close(lock)


def main():
    args = sys.argv[1:]
    if args == ["--help"]:
        print(USAGE)
        return 0
    init = args[:1] == ["--init-history"] and (
        len(args) == 1 or len(args) == 2 and not args[1].startswith("-")
    )
    if not init and args not in ([], ["--metrics"]):
        print(USAGE, file=sys.stderr)
        return 2
    queue = Path.home() / "rels.md"
    try:
        if init:
            initialize(queue, HISTORY, Path(args[1]) if len(args) == 2 else None)
            return 0
        if not HISTORY.exists():
            raise ValueError("missing history. Restore it or run --init-history [PREVIOUS_HISTORY] once.")
        client = Codex(accounting_file=Path.home() / ".config/ai/nextrel/accounting.json")
        issue(queue, HISTORY, client, show_metrics="--metrics" in args)
    except (CodexError, OSError, ValueError) as exc:
        print(f"nextrel: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
