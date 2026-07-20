from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

FORBIDDEN = ("as an ai", "language model", "system prompt", "this experiment")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("path", type=Path)
    args = parser.parse_args()

    records = [
        json.loads(line)
        for line in args.path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    violations = 0
    turns = 0
    for record in records:
        for turn in record["transcript"]:
            turns += 1
            text = turn["text"].strip()
            words = len(text.split())
            problems: list[str] = []
            if words < 25 or words > 90:
                problems.append(f"word_count={words}")
            if not re.search(r"[.!?][\"')\]]?$", text):
                problems.append("possibly_truncated")
            if text.count("?") > 1:
                problems.append(f"questions={text.count('?')}")
            lowered = text.lower()
            if any(term in lowered for term in FORBIDDEN):
                problems.append("meta_or_ai_reference")

            if problems:
                violations += 1
                print(
                    f'{record["model"]} run={record["run"]} pair={record["pair"]} '
                    f'turn={turn["turn"]} speaker={turn["speaker"]}: '
                    + ", ".join(problems)
                )

    print()
    print(f"Records: {len(records)}")
    print(f"Turns checked: {turns}")
    print(f"Turns flagged: {violations}")


if __name__ == "__main__":
    main()
