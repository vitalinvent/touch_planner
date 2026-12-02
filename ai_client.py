from __future__ import annotations

import json
import re
from typing import Any

import requests


class AIError(RuntimeError):
    pass


class AIClient:
    def __init__(self, settings: dict[str, Any]):
        self.settings = settings
        self.provider = str(settings.get("provider", "ollama")).lower()
        self.base_url = str(settings.get("base_url", "http://127.0.0.1:11434")).rstrip("/")
        self.model = str(settings.get("model", "qwen3:8b")).strip()
        self.api_key = str(settings.get("api_key", "")).strip()
        self.timeout = int(settings.get("timeout", 180))
        self.temperature = float(settings.get("temperature", 0.25))

    def chat_json(self, system_prompt: str, user_prompt: str, *, max_tokens: int | None = None,
                  thinking: bool | None = None) -> dict[str, Any] | list[Any]:
        if not self.model:
            raise AIError("Не указана модель")
        if self.provider == "ollama":
            raw = self._ollama(system_prompt, user_prompt, max_tokens=max_tokens, thinking=thinking)
        else:
            raw = self._openai_compatible(system_prompt, user_prompt, max_tokens=max_tokens)
        return self._parse_json(raw)

    def _ollama(self, system_prompt: str, user_prompt: str, *, max_tokens: int | None = None,
                thinking: bool | None = None) -> str:
        url = self.base_url
        if not url.endswith("/api/chat"):
            url += "/api/chat"
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "stream": False,
            "format": "json",
            "options": {"temperature": self.temperature},
        }
        # Ollama's `think` field is supported by newer versions/models. If it is
        # ignored by an older version, the JSON-format constraint still applies.
        if max_tokens is not None:
            payload["options"]["num_predict"] = int(max_tokens)
        if thinking is not None:
            payload["think"] = bool(thinking)
        else:
            payload["think"] = bool(self.settings.get("thinking", False))
        try:
            response = requests.post(url, json=payload, timeout=self.timeout)
            if response.status_code >= 400:
                raise AIError(f"Ollama вернул HTTP {response.status_code}: {response.text[:500]}")
            data = response.json()
        except requests.RequestException as exc:
            raise AIError(f"Не удалось подключиться к Ollama ({url}): {exc}") from exc
        except ValueError as exc:
            raise AIError("Ollama вернул некорректный JSON ответа") from exc
        message = data.get("message", {})
        content = message.get("content") or data.get("response") or ""
        if not content and message.get("thinking"):
            content = message["thinking"]
        if not content:
            raise AIError("Модель вернула пустой ответ")
        return str(content)

    def _openai_compatible(self, system_prompt: str, user_prompt: str, *, max_tokens: int | None = None) -> str:
        url = self.base_url
        if not url.endswith("/chat/completions"):
            url += "/chat/completions" if url.endswith("/v1") else "/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }
        if max_tokens is not None:
            payload["max_tokens"] = int(max_tokens)
        try:
            response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            if response.status_code >= 400:
                # A few OpenAI-compatible servers do not implement response_format.
                if "response_format" in str(response.text).lower() or response.status_code == 400:
                    payload.pop("response_format", None)
                    response = requests.post(url, headers=headers, json=payload, timeout=self.timeout)
            if response.status_code >= 400:
                raise AIError(f"API вернул HTTP {response.status_code}: {response.text[:500]}")
            data = response.json()
        except requests.RequestException as exc:
            raise AIError(f"Не удалось подключиться к API ({url}): {exc}") from exc
        except ValueError as exc:
            raise AIError("API вернул некорректный JSON ответа") from exc
        choices = data.get("choices") or []
        content = choices[0].get("message", {}).get("content") if choices else None
        if isinstance(content, list):
            content = "".join(str(x.get("text", "")) for x in content if isinstance(x, dict))
        if not content:
            raise AIError("Модель вернула пустой ответ")
        return str(content)

    @staticmethod
    def _parse_json(raw: str) -> dict[str, Any] | list[Any]:
        text = raw.strip()
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
        try:
            parsed = json.loads(text)
            if isinstance(parsed, (dict, list)):
                return parsed
        except json.JSONDecodeError:
            pass
        # Recover JSON object/array when a model adds a short explanation.
        starts = [i for i in (text.find("{"), text.find("[")) if i >= 0]
        if starts:
            start = min(starts)
            for end in range(len(text), start, -1):
                candidate = text[start:end].strip()
                if candidate.endswith(("}", "]")):
                    try:
                        parsed = json.loads(candidate)
                        if isinstance(parsed, (dict, list)):
                            return parsed
                    except json.JSONDecodeError:
                        continue
        raise AIError("Не удалось разобрать JSON от модели. Проверьте модель и промпт.")
