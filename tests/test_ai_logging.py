from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import event_log
from ai_client import AIClient


class AIRequestLoggingTests(unittest.TestCase):
    def test_ai_client_logs_effective_settings_prompt_and_response_without_secrets(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            log_path = root / "events.log"
            client = AIClient({
                "provider": "ollama", "base_url": "http://127.0.0.1:11434",
                "model": "qwen3:8b", "temperature": 0.2, "timeout": 77,
                "daily_max_tokens": 1536, "thinking": False, "api_key": "top-secret-key",
            })
            with patch.object(event_log, "LOG_DIR", root), patch.object(event_log, "LOG_PATH", log_path), \
                 patch.object(client, "_ollama", return_value='{"difficulty":2,"daily_tasks":[]}'):
                result = client.chat_json("system prompt full", "user prompt full")
            self.assertEqual(result["difficulty"], 2)
            log_text = log_path.read_text(encoding="utf-8")
            self.assertIn("AI request sent", log_text)
            self.assertIn("system prompt full", log_text)
            self.assertIn("user prompt full", log_text)
            self.assertIn("qwen3:8b", log_text)
            self.assertIn("1536", log_text)
            self.assertIn("AI raw response received", log_text)
            self.assertIn("AI JSON parsed", log_text)
            self.assertIn("daily_tasks", log_text)
            self.assertNotIn("top-secret-key", log_text)


if __name__ == "__main__":
    unittest.main()
