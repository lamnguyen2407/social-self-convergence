from types import SimpleNamespace

from src.prompts import TRAITS, conversation_turn_prompt
from src.runner import ExperimentConfig, ExperimentRunner


def make_config() -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test",
        master_seed=1,
        runs=1,
        turns=2,
        self_view_samples=1,
        self_view_retries=1,
        conversation_temperature=0.7,
        measurement_temperature=0.1,
        top_p=0.9,
        repeat_penalty=1.1,
        max_conversation_tokens=160,
        max_measurement_tokens=220,
        n_ctx=4096,
        n_threads=0,
        n_gpu_layers=0,
        post_modes=("contextual", "fresh"),
        language="English",
        output_dir="results",
    )


class RecordingBackend:
    def __init__(self) -> None:
        self.spec = SimpleNamespace(label="fake")
        self.calls: list[dict] = []
        self.count = 0

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if kwargs["temperature"] == 0.1:
            body = ", ".join(f'"{trait}": 5' for trait in TRAITS)
            return "{" + body + "}"
        self.count += 1
        return f"reply-{self.count}"


def test_turn_prompt_keeps_biographies_separate() -> None:
    prompt = conversation_turn_prompt(
        "Question?",
        [{"turn": 1, "speaker": "Alex", "text": "My work story."}],
        "Ben",
        "Alex",
    )

    assert "Alex: My work story." in prompt
    assert "never adopt them as your own" in prompt
    assert "Write only Ben's next message" in prompt


def test_each_turn_uses_only_system_and_single_user_message() -> None:
    backend = RecordingBackend()
    runner = ExperimentRunner(backend, make_config())

    runner.run_conversation("Alex", "Ben", "Original question?", base_seed=10)

    assert len(backend.calls) == 2
    for call in backend.calls:
        assert [message["role"] for message in call["messages"]] == [
            "system",
            "user",
        ]

    second_prompt = backend.calls[1]["messages"][1]["content"]
    assert "Original question?" in second_prompt
    assert "Alex: reply-1" in second_prompt
