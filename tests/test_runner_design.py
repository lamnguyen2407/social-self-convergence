from types import SimpleNamespace

from src.prompts import TRAITS
from src.runner import ExperimentConfig, ExperimentRunner


def config(turns: int = 2) -> ExperimentConfig:
    return ExperimentConfig(
        experiment_name="test",
        master_seed=1,
        runs=1,
        turns=turns,
        self_view_samples=1,
        self_view_retries=1,
        conversation_temperature=0.7,
        measurement_temperature=0.1,
        top_p=0.9,
        repeat_penalty=1.1,
        max_conversation_tokens=100,
        max_measurement_tokens=100,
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
        self.conversation_count = 0

    def chat(self, messages, **kwargs):
        self.calls.append({"messages": messages, **kwargs})
        if kwargs["temperature"] == 0.1:
            payload = ", ".join(f'"{trait}": 5' for trait in TRAITS)
            return "{" + payload + "}"
        self.conversation_count += 1
        return f"reply-{self.conversation_count}"


def test_second_agent_receives_original_question() -> None:
    backend = RecordingBackend()
    runner = ExperimentRunner(backend, config(turns=2))
    question = "What changed how you see yourself?"

    runner.run_conversation("Alex", "Ben", question, base_seed=100)

    second_turn = backend.calls[1]["messages"]
    assert question in second_turn[-1]["content"]
    assert "Alex: reply-1" in second_turn[-1]["content"]


def test_contextual_post_uses_same_transcript_format_for_both_agents() -> None:
    context = ExperimentRunner.contextual_measurement_context(
        "Question?",
        [
            {"turn": 1, "speaker": "Alex", "text": "A"},
            {"turn": 2, "speaker": "Ben", "text": "B"},
        ],
    )

    assert "Conversation question: Question?" in context
    assert "Alex: A" in context
    assert "Ben: B" in context


def test_contextual_and_fresh_post_use_paired_seeds() -> None:
    backend = RecordingBackend()
    runner = ExperimentRunner(backend, config(turns=2))

    runner.run_pair(
        "Alex",
        "Ben",
        "Question?",
        run_id=1,
        pair_index=0,
    )

    measurement_calls = [
        call for call in backend.calls if call["temperature"] == 0.1
    ]
    assert len(measurement_calls) == 6
    assert measurement_calls[2]["seed"] == measurement_calls[4]["seed"]
    assert measurement_calls[3]["seed"] == measurement_calls[5]["seed"]

