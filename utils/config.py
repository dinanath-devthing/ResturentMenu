"""Load the Restaurant Menu Assistant system prompt."""

from pathlib import Path


def load_system_prompt() -> str:
    """Load the system prompt from the project root."""
    prompt_path = Path(__file__).resolve().parent.parent / "prompt.txt"
    try:
        return prompt_path.read_text(encoding="utf-8").strip()
    except FileNotFoundError as exc:
        raise FileNotFoundError(
            f"Required system prompt file was not found: {prompt_path}"
        ) from exc


def get_system_prompt() -> str:
    """Return the configured Restaurant Menu Assistant system prompt."""
    return load_system_prompt()


SYSTEM_PROMPT = get_system_prompt()
