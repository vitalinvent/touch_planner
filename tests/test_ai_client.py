import unittest
from unittest.mock import patch

from ai_client import AIClient


class FakeResponse:
    status_code = 200
    text = ""

    def json(self):
        return {"message": {"content": '{"ok": true}'}}


class AIClientComparisonSettingsTests(unittest.TestCase):
    @patch("ai_client.requests.post", return_value=FakeResponse())
    def test_ollama_uses_compare_timeout_thinking_and_token_limit(self, post):
        client = AIClient({
            "provider": "ollama",
            "base_url": "http://localhost:11434",
            "model": "qwen3:8b",
            "timeout": 77,
            "thinking": True,
            "max_output_tokens": 640,
        })
        result = client.chat_json("system", "user")
        self.assertEqual(result, {"ok": True})
        kwargs = post.call_args.kwargs
        self.assertEqual(kwargs["timeout"], 77)
        self.assertTrue(kwargs["json"]["think"])
        self.assertEqual(kwargs["json"]["options"]["num_predict"], 640)

    @patch("ai_client.requests.post", return_value=type("R", (), {
        "status_code": 200,
        "text": "",
        "json": lambda self: {"choices": [{"message": {"content": '{"ok": true}'}}]},
    })())
    def test_openai_compatible_uses_token_limit(self, post):
        client = AIClient({
            "provider": "openai",
            "base_url": "http://localhost:1234/v1",
            "model": "local-model",
            "max_output_tokens": 384,
        })
        client.chat_json("system", "user")
        self.assertEqual(post.call_args.kwargs["json"]["max_tokens"], 384)


if __name__ == "__main__":
    unittest.main()
