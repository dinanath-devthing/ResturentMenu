import os
import re
from typing import Optional

from dotenv import load_dotenv
from google import genai
from google.genai.errors import APIError

from utils.config import SYSTEM_PROMPT

MODEL_NAME = "gemini-2.5-flash"


class LLMClientError(RuntimeError):
    """Raised when Gemini cannot provide a usable response."""


def _response_field(value, name):
    if isinstance(value, dict):
        return value.get(name)
    return getattr(value, name, None)


def _response_items(value):
    if value is None or isinstance(value, (str, bytes)):
        return ()
    if isinstance(value, dict):
        return (value,)
    try:
        return tuple(value)
    except TypeError:
        return ()


def _is_timeout_error(error: Exception) -> bool:
    message = str(error).casefold()
    return isinstance(error, TimeoutError) or "timeout" in message or "timed out" in message


class LLMClient:
    """Client for calling the Gemini API."""

    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the Gemini client.

        Args:
            api_key: Optional Gemini API key.
                     If not provided, use GEMINI_API_KEY
                     from the environment.
        """

        resolved_api_key = (
            api_key if api_key is not None else os.getenv("GEMINI_API_KEY")
        )
        if not resolved_api_key or not resolved_api_key.strip():
            raise ValueError(
                "GEMINI_API_KEY not found in environment variables"
            )

        self.client = genai.Client(api_key=resolved_api_key)
        self.model = MODEL_NAME
        self.model_name = self.model

    def call(self, user_query: str) -> str:
        """Call the LLM with the system prompt and user query."""
        full_prompt = SYSTEM_PROMPT.format(user_query=user_query)
        try:
            response = self.client.models.generate_content(
                model=self.model,
                contents=full_prompt,
            )
        except Exception as exc:
            if _is_timeout_error(exc):
                raise LLMClientError(
                    f"The Gemini API request timed out: {exc}. Please try again."
                ) from exc
            if isinstance(exc, APIError):
                raise LLMClientError(
                    "The Gemini API request failed. Please try again."
                ) from exc
            raise

        response_text = response if isinstance(response, str) else _response_field(
            response, "text"
        )
        if not isinstance(response_text, str) or not response_text.strip():
            response_text = _response_field(response, "output_text")
        if not isinstance(response_text, str) or not response_text.strip():
            candidate_texts = []
            for candidate in _response_items(
                _response_field(response, "candidates")
            ):
                content = _response_field(candidate, "content")
                for part in _response_items(_response_field(content, "parts")):
                    part_text = _response_field(part, "text")
                    if isinstance(part_text, str) and part_text.strip():
                        candidate_texts.append(part_text)
            response_text = "\n".join(candidate_texts)
        if not isinstance(response_text, str) or not response_text.strip():
            return (
                "Sorry, I encountered an error in: "
                "I didn't receive a valid response from Gemini. Please try again."
            )
        response_text = response_text.strip()
        fenced_response = re.fullmatch(
            r"```[^\r\n]*\r?\n(.*?)\r?\n?```", response_text, flags=re.DOTALL
        )
        if fenced_response:
            response_text = fenced_response.group(1).strip()
        return response_text


class MenuAssistant:
    """Assistant that answers restaurant-related queries using an LLM."""

    def __init__(self):
        """Initialize the menu assistant."""
        load_dotenv()
        self.llm_client = LLMClient()

    def answer(self, query: str) -> str:
        """Answer a user's restaurant-related question."""
        if not isinstance(query, str) or not query.strip():
            return "Please enter a question so I can help you find a restaurant."
        try:
            return self.llm_client.call(query.strip())
        except LLMClientError as exc:
            return f"Sorry, I encountered an error in: {exc}"
        except Exception as exc:
            if _is_timeout_error(exc):
                return (
                    "Sorry, I encountered an error in: "
                    f"The Gemini API request timed out: {exc}. Please try again."
                )
            raise



def main():
    print("Restaurant Menu Assistant")
    print("Ask about cuisine, price, location, or dishes. Type 'quit' to exit.")

    try:
        assistant = MenuAssistant()
    except ValueError as exc:
        print(f"Unable to start the assistant: {exc}")
        return

    while True:
        try:
            query = input("\nYou: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if query.lower() in {"quit", "exit"}:
            print("Goodbye!")
            break
        if not query:
            print("Assistant: Please enter a question so I can help you find a restaurant.")
            continue

        print(f"Assistant: {assistant.answer(query)}")


if __name__ == "__main__":
    main()
