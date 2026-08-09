from pathlib import Path


PROMPTS_DIR = Path("prompts")


def load_prompt(
    intent: str,
) -> str:
    """
    Build the final system prompt by combining the
    base prompt with the intent-specific prompt.
    """

    base_prompt = (
        PROMPTS_DIR / "base_prompt.txt"
    ).read_text(
        encoding="utf-8"
    )

    intent_prompt = (
        PROMPTS_DIR / f"{intent}_prompt.txt"
    ).read_text(
        encoding="utf-8"
    )

    return (
        base_prompt
        + "\n\n"
        + intent_prompt
    )