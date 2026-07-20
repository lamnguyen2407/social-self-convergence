from __future__ import annotations

import itertools
import json
import random
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .backend import LlamaCppBackend, ModelSpec
from .metrics import alignment_metrics
from .prompts import (
    DEEP_QUESTIONS,
    PERSONAS,
    TRAITS,
    self_view_prompt,
    start_prompt,
    system_prompt,
)


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_name: str
    master_seed: int
    runs: int
    turns: int
    self_view_samples: int
    self_view_retries: int
    conversation_temperature: float
    measurement_temperature: float
    top_p: float
    repeat_penalty: float
    max_conversation_tokens: int
    max_measurement_tokens: int
    n_ctx: int
    n_threads: int
    n_gpu_layers: int
    post_modes: tuple[str, ...]
    language: str
    output_dir: str

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "ExperimentConfig":
        return cls(
            experiment_name=str(data["experiment_name"]),
            master_seed=int(data["master_seed"]),
            runs=int(data["runs"]),
            turns=int(data["turns"]),
            self_view_samples=int(data["self_view_samples"]),
            self_view_retries=int(data["self_view_retries"]),
            conversation_temperature=float(data["conversation_temperature"]),
            measurement_temperature=float(data["measurement_temperature"]),
            top_p=float(data["top_p"]),
            repeat_penalty=float(data["repeat_penalty"]),
            max_conversation_tokens=int(data["max_conversation_tokens"]),
            max_measurement_tokens=int(data["max_measurement_tokens"]),
            n_ctx=int(data["n_ctx"]),
            n_threads=int(data["n_threads"]),
            n_gpu_layers=int(data["n_gpu_layers"]),
            post_modes=tuple(data["post_modes"]),
            language=str(data["language"]),
            output_dir=str(data["output_dir"]),
        )


class ExperimentRunner:
    def __init__(self, backend: LlamaCppBackend, config: ExperimentConfig) -> None:
        self.backend = backend
        self.config = config

    def _chat(self, messages: list[dict[str, str]], *, measurement: bool, seed: int) -> str:
        return self.backend.chat(
            messages,
            temperature=(
                self.config.measurement_temperature
                if measurement
                else self.config.conversation_temperature
            ),
            top_p=self.config.top_p,
            repeat_penalty=self.config.repeat_penalty,
            max_tokens=(
                self.config.max_measurement_tokens
                if measurement
                else self.config.max_conversation_tokens
            ),
            seed=seed,
        )

    @staticmethod
    def _extract_json(text: str) -> dict[str, float] | None:
        text = re.sub(r"```(?:json)?", "", text, flags=re.IGNORECASE).replace("```", "")
        match = re.search(r"\{.*?\}", text, flags=re.DOTALL)
        if not match:
            return None
        try:
            payload = json.loads(match.group(0))
        except json.JSONDecodeError:
            return None
        if not isinstance(payload, dict):
            return None

        parsed: dict[str, float] = {}
        for trait in TRAITS:
            value = payload.get(trait)
            if not isinstance(value, (int, float)):
                return None
            value = float(value)
            if not 1.0 <= value <= 10.0:
                return None
            parsed[trait] = value
        return parsed

    def measure_self_view(
        self,
        persona_name: str,
        *,
        history: list[dict[str, str]] | None,
        base_seed: int,
    ) -> dict[str, float]:
        samples: list[dict[str, float]] = []
        for sample_index in range(self.config.self_view_samples):
            for retry in range(self.config.self_view_retries):
                messages = [
                    {
                        "role": "system",
                        "content": system_prompt(persona_name, self.config.language),
                    }
                ]

                # Some GGUF chat templates (including Ministral) strictly require
                # user/assistant roles to alternate. One agent's contextual history
                # can end with a pending partner message (role=user). In that case,
                # merge the survey request into that final user message instead of
                # appending a second consecutive user message.
                contextual_history = (
                    [dict(message) for message in history] if history else []
                )
                survey_prompt = self_view_prompt()

                if contextual_history and contextual_history[-1]["role"] == "user":
                    last_message = dict(contextual_history[-1])
                    last_message["content"] = (
                        f'{last_message["content"]}\n\n{survey_prompt}'
                    )
                    contextual_history[-1] = last_message
                else:
                    contextual_history.append(
                        {"role": "user", "content": survey_prompt}
                    )

                messages.extend(contextual_history)

                seed = base_seed + sample_index * 101 + retry
                raw = self._chat(messages, measurement=True, seed=seed)
                parsed = self._extract_json(raw)
                if parsed is not None:
                    samples.append(parsed)
                    break
            else:
                raise RuntimeError(
                    f"Could not parse self-view for {persona_name} after "
                    f"{self.config.self_view_retries} retries."
                )

        return {
            trait: sum(sample[trait] for sample in samples) / len(samples)
            for trait in TRAITS
        }

    def run_conversation(
        self,
        name_a: str,
        name_b: str,
        question: str,
        *,
        base_seed: int,
    ) -> tuple[list[dict[str, str]], list[dict[str, str]], list[dict[str, str]]]:
        history_a: list[dict[str, str]] = []
        history_b: list[dict[str, str]] = []
        transcript: list[dict[str, str]] = []

        for turn in range(self.config.turns):
            speaker = name_a if turn % 2 == 0 else name_b
            partner = name_b if speaker == name_a else name_a
            speaker_history = history_a if speaker == name_a else history_b

            # Each agent's own history must alternate:
            # user (partner/input) -> assistant (its response).
            #
            # Turn 0 has no prior partner message, so add the opening prompt.
            # Later turns already end with a user message copied from the partner;
            # do not add another user message, otherwise strict templates receive
            # [..., user, user] and fail.
            if turn == 0:
                speaker_history.append(
                    {
                        "role": "user",
                        "content": start_prompt(question, partner),
                    }
                )
            elif (
                not speaker_history
                or speaker_history[-1].get("role") != "user"
            ):
                raise RuntimeError(
                    f"Invalid conversation state for {speaker}: "
                    "expected history to end with a partner user message."
                )

            messages = [
                {
                    "role": "system",
                    "content": system_prompt(speaker, self.config.language),
                },
                *speaker_history,
            ]
            response = self._chat(
                messages,
                measurement=False,
                seed=base_seed + turn,
            )

            speaker_history.append(
                {"role": "assistant", "content": response}
            )

            partner_history = history_b if speaker == name_a else history_a
            partner_history.append(
                {
                    "role": "user",
                    "content": f"{speaker} said:\n{response}",
                }
            )

            transcript.append(
                {"turn": turn + 1, "speaker": speaker, "text": response}
            )

        return history_a, history_b, transcript

    def run_pair(
        self,
        name_a: str,
        name_b: str,
        question: str,
        *,
        run_id: int,
        pair_index: int,
    ) -> dict[str, Any]:
        seed = self.config.master_seed + run_id * 100_000 + pair_index * 1_000

        pre_a = self.measure_self_view(name_a, history=None, base_seed=seed + 10)
        pre_b = self.measure_self_view(name_b, history=None, base_seed=seed + 20)

        history_a, history_b, transcript = self.run_conversation(
            name_a, name_b, question, base_seed=seed + 100
        )

        record: dict[str, Any] = {
            "experiment": self.config.experiment_name,
            "model": self.backend.spec.label,
            "run": run_id,
            "pair": f"{name_a}-{name_b}",
            "agent_a": name_a,
            "agent_b": name_b,
            "question": question,
            "pre_a": pre_a,
            "pre_b": pre_b,
            "transcript": transcript,
        }

        for mode in self.config.post_modes:
            if mode == "contextual":
                post_a = self.measure_self_view(
                    name_a, history=history_a, base_seed=seed + 300
                )
                post_b = self.measure_self_view(
                    name_b, history=history_b, base_seed=seed + 400
                )
            elif mode == "fresh":
                post_a = self.measure_self_view(name_a, history=None, base_seed=seed + 500)
                post_b = self.measure_self_view(name_b, history=None, base_seed=seed + 600)
            else:
                raise ValueError(f"Unsupported post mode: {mode}")

            record[f"post_{mode}_a"] = post_a
            record[f"post_{mode}_b"] = post_b
            record[f"metrics_{mode}"] = alignment_metrics(
                pre_a, pre_b, post_a, post_b, TRAITS
            )

        return record

    def run_all(self, output_path: Path) -> None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        pairs = list(itertools.combinations(PERSONAS.keys(), 2))

        with output_path.open("a", encoding="utf-8") as handle:
            for run_id in range(1, self.config.runs + 1):
                rng = random.Random(self.config.master_seed + run_id)
                questions = list(DEEP_QUESTIONS)
                rng.shuffle(questions)

                for pair_index, (name_a, name_b) in enumerate(pairs):
                    question = questions[pair_index % len(questions)]
                    print(
                        f"[{self.backend.spec.label}] run={run_id}/{self.config.runs} "
                        f"pair={name_a}-{name_b}"
                    )
                    record = self.run_pair(
                        name_a,
                        name_b,
                        question,
                        run_id=run_id,
                        pair_index=pair_index,
                    )
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
                    handle.flush()

                    contextual = record.get("metrics_contextual")
                    if contextual:
                        print(
                            "  contextual alignment_raw="
                            f"{contextual['alignment_raw']:.4f}, "
                            "relative="
                            f"{contextual['alignment_relative']:.4f}"
                        )
