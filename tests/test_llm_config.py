import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from llm import OpenAILLM


class OpenAILLMConfigTests(unittest.TestCase):
    def test_openrouter_uses_its_key_endpoint_and_model(self):
        environment = {
            "OPENROUTER_API_KEY": "test-openrouter-key",
            "OPENAI_API_KEY": "ignored-openai-key",
            "OPENAI_MODEL": "provider/model-name",
            "OPENAI_BASE_URL": "https://ignored.example/v1",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch("openai.OpenAI") as openai_client:
                llm = OpenAILLM()

        openai_client.assert_called_once_with(
            api_key="test-openrouter-key",
            base_url="https://openrouter.ai/api/v1",
        )
        self.assertEqual(llm.model, "provider/model-name")

        openai_client.return_value.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content="ok"))]
        )
        self.assertEqual(llm.chat("system", [{"role": "user", "content": "hello"}]), "ok")
        openai_client.return_value.chat.completions.create.assert_called_once_with(
            model="provider/model-name",
            max_tokens=1200,
            temperature=0,
            messages=[
                {"role": "system", "content": "system"},
                {"role": "user", "content": "hello"},
            ],
        )

    def test_standard_openai_key_and_custom_endpoint_remain_supported(self):
        environment = {
            "OPENAI_API_KEY": "test-openai-key",
            "OPENAI_BASE_URL": "https://compatible.example/v1",
            "OPENAI_MODEL": "compatible-model",
        }
        with patch.dict(os.environ, environment, clear=True):
            with patch("openai.OpenAI") as openai_client:
                llm = OpenAILLM()

        openai_client.assert_called_once_with(
            api_key="test-openai-key",
            base_url="https://compatible.example/v1",
        )
        self.assertEqual(llm.model, "compatible-model")


if __name__ == "__main__":
    unittest.main()
