import io
import os
import re
import unittest
from contextlib import redirect_stdout
from unittest.mock import Mock, patch

from main import LLMClient, LLMClientError, MenuAssistant
from google.genai.errors import APIError
from utils.config import SYSTEM_PROMPT


class LLMClientTests(unittest.TestCase):
    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_uses_environment_key_and_required_generation_call(
        self, client_factory, load_dotenv
    ):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = Mock(text='{"ok": true}')
        client_factory.return_value = fake_client
        query = "Find affordable vegan food in Riverside with grain bowls"

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            result = LLMClient().call(query)

        self.assertEqual(result, '{"ok": true}')
        client_factory.assert_called_once_with(api_key="test-key")
        load_dotenv.assert_not_called()
        fake_client.models.generate_content.assert_called_once_with(
            model="gemini-2.5-flash",
            contents=SYSTEM_PROMPT.format(user_query=query),
        )

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_explicit_key_takes_precedence_over_environment(
        self, client_factory, load_dotenv
    ):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "environment-key"}, clear=True):
            client = LLMClient(api_key="explicit-key")

        client_factory.assert_called_once_with(api_key="explicit-key")
        self.assertEqual(client.model, "gemini-2.5-flash")

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_missing_key_fails_before_client_creation(self, client_factory, load_dotenv):
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaisesRegex(
                ValueError, "GEMINI_API_KEY not found in environment variables"
            ):
                LLMClient()

        client_factory.assert_not_called()

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_blank_explicit_key_is_rejected(
        self, client_factory, load_dotenv
    ):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "environment-key"}, clear=True):
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                LLMClient(api_key="")

        client_factory.assert_not_called()

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_empty_response_is_reported_without_raising(
        self, client_factory, load_dotenv
    ):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = Mock(text="  ")
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()

        response = client.call("Recommend a restaurant")

        self.assertIn("Sorry, I encountered an error in:", response)
        self.assertIn("I didn't receive a valid response", response)

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_none_response_returns_fallback_message(
        self, client_factory, load_dotenv
    ):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = None
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()

        response = client.call("Recommend a restaurant")

        self.assertIn("I didn't receive a valid response", response)

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_markdown_fence_is_removed_from_response(
        self, client_factory, load_dotenv
    ):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = Mock(
            text='```json\n{"restaurant_name": "El Fuego"}\n```'
        )
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()

        self.assertEqual(
            client.call("Recommend Mexican food"),
            '{"restaurant_name": "El Fuego"}',
        )

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_candidate_text_is_used_when_response_text_is_missing(
        self, client_factory, load_dotenv
    ):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = Mock(
            text=None,
            candidates=iter([
                Mock(content=Mock(parts=[Mock(text='{"restaurant_name": "El Fuego"}')]))
            ]),
        )
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()

        self.assertEqual(
            client.call("Recommend Mexican food"),
            '{"restaurant_name": "El Fuego"}',
        )

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_dictionary_response_text_is_supported(
        self, client_factory, load_dotenv
    ):
        fake_client = Mock()
        fake_client.models.generate_content.return_value = {
            "text": '{"restaurant_name": "El Fuego"}'
        }
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()

        self.assertEqual(
            client.call("Recommend Mexican food"),
            '{"restaurant_name": "El Fuego"}',
        )

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_api_failure_is_reported(self, client_factory, load_dotenv):
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = APIError(
            503, {"message": "service unavailable"}
        )
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()
        with self.assertRaisesRegex(LLMClientError, "API request failed"):
            client.call("Recommend a restaurant")

    @patch("main.load_dotenv")
    @patch("main.genai.Client")
    def test_request_timeout_is_reported(self, client_factory, load_dotenv):
        fake_client = Mock()
        fake_client.models.generate_content.side_effect = Exception("Request timeout")
        client_factory.return_value = fake_client

        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}, clear=True):
            client = LLMClient()
        with self.assertRaisesRegex(LLMClientError, "Request timeout"):
            client.call("Recommend a restaurant")


class AssistantTests(unittest.TestCase):
    def test_prompt_contains_all_restaurants_and_output_rules(self):
        database_entries = (
            "- Sakura Sushi: Japanese, $$, Downtown - Traditional sushi bar with seasonal fish and omakase.",
            "- Bella Pasta: Italian, $$, Midtown - Handmade pasta, wood-fired pizzas, and classic desserts.",
            "- El Fuego: Mexican, $, East Side - Street tacos, fresh salsas, and aguas frescas.",
            "- Spice Route: Indian, $$, West End - Regional curries, biryanis, and tandoori specials.",
            "- Green Bowl: Vegan, $, Riverside - Grain bowls, smoothies, and plant-based treats.",
            "- La Brasserie: French, $$$, Uptown - Bistro classics, steak frites, and a curated wine list.",
        )
        for entry in database_entries:
            self.assertIn(entry, SYSTEM_PROMPT)
        self.assertIn("{user_query}", SYSTEM_PROMPT)
        self.assertIn("exactly these six keys", SYSTEM_PROMPT)
        self.assertIn("plain-text reply only", SYSTEM_PROMPT)

    def test_prompt_formats_with_literal_json_braces(self):
        formatted_prompt = SYSTEM_PROMPT.format(user_query="Find Mexican food")

        self.assertIn('{\n  "restaurant_name":', formatted_prompt)
        self.assertIn("User Query: Find Mexican food", formatted_prompt)

    def test_prompt_schema_has_exactly_the_required_keys(self):
        schema = SYSTEM_PROMPT.split("exactly these six keys", 1)[1].split("}", 1)[0]
        keys = re.findall(r'^\s*"([^"]+)"\s*:', schema, flags=re.MULTILINE)

        self.assertEqual(
            keys,
            [
                "restaurant_name",
                "cuisine",
                "price_range",
                "recommendation",
                "must_try_dish",
                "location",
            ],
        )

    @patch("main.LLMClient")
    def test_answer_passes_query_to_client(self, client_factory):
        fake_client = client_factory.return_value
        fake_client.call.return_value = '{"restaurant_name": "Green Bowl"}'
        assistant = MenuAssistant()

        response = assistant.answer("  Where can I get affordable vegan food?  ")

        self.assertEqual(response, '{"restaurant_name": "Green Bowl"}')
        fake_client.call.assert_called_once_with("Where can I get affordable vegan food?")

    @patch("main.load_dotenv")
    @patch("main.LLMClient")
    def test_assistant_loads_dotenv_before_initializing_client(
        self, client_factory, load_dotenv
    ):
        MenuAssistant()

        load_dotenv.assert_called_once_with()
        client_factory.assert_called_once_with()

    @patch("main.LLMClient")
    def test_client_error_has_expected_prefix(self, client_factory):
        client_factory.return_value.call.side_effect = LLMClientError(
            "The Gemini API request timed out."
        )
        assistant = MenuAssistant()

        response = assistant.answer("Find sushi")

        self.assertTrue(response.startswith("Sorry, I encountered an error in:"))

    @patch("main.LLMClient")
    def test_off_topic_plain_text_is_returned_unchanged(self, client_factory):
        response_text = (
            "I'm here to help you find a restaurant! "
            "What cuisine or dining experience are you looking for?"
        )
        client_factory.return_value.call.return_value = response_text
        assistant = MenuAssistant()

        response = assistant.answer("Tell me a joke")

        self.assertEqual(response, response_text)
        self.assertNotIn("{", response)

    @patch("main.LLMClient")
    def test_empty_query_does_not_call_client(self, client_factory):
        assistant = MenuAssistant()

        response = assistant.answer(" \t ")

        self.assertIn("enter a question", response)
        client_factory.return_value.call.assert_not_called()

    @patch("main.LLMClient")
    def test_request_timeout_is_returned_as_assistant_message(self, client_factory):
        client_factory.return_value.call.side_effect = Exception("Request timeout")
        assistant = MenuAssistant()

        response = assistant.answer("Find sushi")

        self.assertIn("Request timeout", response)

    @patch("main.MenuAssistant")
    @patch("builtins.input", side_effect=["Find sushi downtown", "quit"])
    def test_main_runs_interactive_prompt_until_exit(self, user_input, assistant_class):
        assistant = assistant_class.return_value
        assistant.answer.return_value = '{"restaurant_name": "Sakura Sushi"}'

        with redirect_stdout(io.StringIO()):
            from main import main

            main()

        assistant.answer.assert_called_once_with("Find sushi downtown")
        user_input.assert_called()


if __name__ == "__main__":
    unittest.main()
