import unittest
from unittest.mock import patch

from ai_client import AIClient
from database import DEFAULT_SETTINGS


class FakeResponse:
    status_code = 200
    text = ''

    def __init__(self, data):
        self._data = data

    def json(self):
        return self._data


class AIComparisonSettingsTests(unittest.TestCase):
    def test_defaults_include_balanced_comparison_profile(self):
        self.assertEqual(DEFAULT_SETTINGS['compare_mode'], 'balanced')
        self.assertEqual(DEFAULT_SETTINGS['compare_candidates'], 10)
        self.assertEqual(DEFAULT_SETTINGS['compare_batch_size'], 5)
        self.assertEqual(DEFAULT_SETTINGS['compare_parallelism'], 2)
        self.assertFalse(DEFAULT_SETTINGS['compare_thinking'])

    @patch('ai_client.requests.post')
    def test_ollama_receives_comparison_thinking_and_token_limit(self, post):
        post.return_value = FakeResponse({'message': {'content': '{"ok":true}'}})
        settings = {'provider': 'ollama', 'base_url': 'http://localhost:11434', 'model': 'qwen3:8b',
                    'compare_thinking': False, 'compare_max_tokens': 512}
        AIClient(settings).chat_json('system', 'user', max_tokens=512, thinking=False)
        payload = post.call_args.kwargs['json']
        self.assertFalse(payload['think'])
        self.assertEqual(payload['options']['num_predict'], 512)

    @patch('ai_client.requests.post')
    def test_openai_compatible_receives_token_limit(self, post):
        post.return_value = FakeResponse({'choices': [{'message': {'content': '{"ok":true}'}}]})
        settings = {'provider': 'openai', 'base_url': 'http://localhost:8000/v1', 'model': 'model',
                    'compare_max_tokens': 768}
        AIClient(settings).chat_json('system', 'user', max_tokens=768)
        payload = post.call_args.kwargs['json']
        self.assertEqual(payload['max_tokens'], 768)


if __name__ == '__main__':
    unittest.main()
