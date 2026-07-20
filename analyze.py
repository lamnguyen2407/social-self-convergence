from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def flatten_record(record: dict) -> list[dict]:
    rows: list[dict] = []
    for mode in ("contextual", "fresh"):
        metrics = record.get(f"metrics_{mode}")
        if not metrics:
            continue
        rows.append(
            {
                "experiment": record["experiment"],
                "model": record["model"],
                "run": record["run"],
                "pair": record["pair"],
                "question": record["question"],
                "post_mode": mode,
                **metrics,
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Summarize experiment JSONL results.")
    parser.add_argument("inputs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, default=Path("results/summary.csv"))
    args = parser.parse_args()

    rows: list[dict] = []
    for path in args.inputs:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.extend(flatten_record(json.loads(line)))

    if not rows:
        raise SystemExit("No result rows found.")

    df = pd.DataFrame(rows)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False)

    summary = (
        df.groupby(["model", "post_mode"])
        .agg(
            n=("alignment_raw", "size"),
            mean_raw=("alignment_raw", "mean"),
            sd_raw=("alignment_raw", "std"),
            mean_relative=("alignment_relative", "mean"),
            convergence_rate=("alignment_raw", lambda s: float((s > 0).mean())),
            mean_move_a=("movement_a", "mean"),
            mean_move_b=("movement_b", "mean"),
        )
        .reset_index()
    )
    summary_path = args.out.with_name(args.out.stem + "_grouped.csv")
    summary.to_csv(summary_path, index=False)

    print("\nGrouped summary:\n")
    print(summary.to_string(index=False))
    print(f"\nDetailed CSV: {args.out}")
    print(f"Grouped CSV:  {summary_path}")


if __name__ == "__main__":
    main()
