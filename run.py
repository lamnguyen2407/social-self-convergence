from __future__ import annotations

import argparse
import json
from pathlib import Path

from src.backend import LlamaCppBackend, ModelSpec
from src.runner import ExperimentConfig, ExperimentRunner


def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run self-view convergence experiments.")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--models", required=True, type=Path)
    parser.add_argument(
        "--model",
        action="append",
        default=[],
        help="Model label to run. Repeat flag for multiple models. Default: all.",
    )
    parser.add_argument(
        "--runs",
        type=int,
        default=None,
        help="Override number of runs, useful for smoke tests.",
    )
    args = parser.parse_args()

    config_data = load_json(args.config)
    if args.runs is not None:
        config_data["runs"] = args.runs
    config = ExperimentConfig.from_dict(config_data)

    model_data = load_json(args.models)
    selected = set(args.model)
    specs = [
        ModelSpec(
            label=str(item["label"]),
            path=str(item["path"]),
            chat_format=item.get("chat_format"),
        )
        for item in model_data["models"]
        if not selected or item["label"] in selected
    ]
    if not specs:
        raise SystemExit("No matching models found in the model config.")

    for model_index, spec in enumerate(specs):
        backend = LlamaCppBackend(
            spec,
            n_ctx=config.n_ctx,
            n_threads=config.n_threads,
            n_gpu_layers=config.n_gpu_layers,
            seed=config.master_seed + model_index,
        )
        runner = ExperimentRunner(backend, config)
        output = Path(config.output_dir) / f"{config.experiment_name}_{spec.label}.jsonl"
        runner.run_all(output)
        print(f"Saved: {output}")


if __name__ == "__main__":
    main()
