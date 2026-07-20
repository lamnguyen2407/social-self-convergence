from src.metrics import alignment_metrics
from src.prompts import TRAITS


def vector(value: float) -> dict[str, float]:
    return {trait: value for trait in TRAITS}


def test_positive_alignment() -> None:
    pre_a = vector(2)
    pre_b = vector(8)
    post_a = vector(4)
    post_b = vector(6)
    metrics = alignment_metrics(pre_a, pre_b, post_a, post_b, TRAITS)
    assert metrics["alignment_raw"] > 0
    assert metrics["alignment_relative"] > 0
    assert metrics["toward_partner_a"] > 0
    assert metrics["toward_partner_b"] > 0


def test_divergence() -> None:
    pre_a = vector(4)
    pre_b = vector(6)
    post_a = vector(2)
    post_b = vector(8)
    metrics = alignment_metrics(pre_a, pre_b, post_a, post_b, TRAITS)
    assert metrics["alignment_raw"] < 0
