from src.prompts import CONVERSATION_RULES, partner_turn_prompt


def test_partner_prompt_preserves_question_and_speaker() -> None:
    prompt = partner_turn_prompt(
        "What changed how you see yourself?",
        "Alex",
        "A concrete response.",
    )

    assert "What changed how you see yourself?" in prompt
    assert "Alex said:" in prompt
    assert "A concrete response." in prompt


def test_quality_rules_prevent_self_dialogue_and_rambling() -> None:
    assert "35 to 75 words" in CONVERSATION_RULES
    assert "no more than 3 sentences" in CONVERSATION_RULES
    assert "Never answer a question that you ask yourself" in CONVERSATION_RULES
    assert "Do not continue the partner's side" in CONVERSATION_RULES
