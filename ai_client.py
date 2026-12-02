from __future__ import annotations

import json
import re
from typing import Any

import requests
from event_log import log_event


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
        self.max_tokens = max(64, int(settings.get("ai_max_tokens", 512)))
        self.trace = None

    def chat_json(self, system_prompt: str, user_prompt: str) -> dict[str, Any] | list[Any]:
        if not self.model:
            raise AIError("Не указана модель")
        log_event("AI request", provider=self.provider, model=self.model,
                  system_prompt=system_prompt[:5000], user_prompt=user_prompt[:12000])
        if self.trace:
            self.trace(f"AI → запрос · {self.model} · thinking={'вкл' if self.settings.get('thinking') else 'выкл'} · tokens={self.max_tokens} · {user_prompt[:220].replace(chr(10), ' ')}")
        if self.provider == "ollama":
            raw = self._ollama(system_prompt, user_prompt)
        else:
            raw = self._openai_compatible(system_prompt, user_prompt)
        parsed = self._parse_json(raw)
        log_event("AI response", provider=self.provider, model=self.model,
                  raw_response=raw[:12000], parsed_response=parsed)
        if self.trace:
            self.trace(f"AI ← ответ · {str(raw)[:360].replace(chr(10), ' ')}")
        return parsed

    def _ollama(self, system_prompt: str, user_prompt: str) -> str:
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
            "options": {"temperature": self.temperature, "num_predict": self.max_tokens},
        }
        # Ollama's `think` field is supported by newer versions/models. If it is
        # ignored by an older version, the JSON-format constraint still applies.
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

    def _openai_compatible(self, system_prompt: str, user_prompt: str) -> str:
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
            "max_tokens": self.max_tokens,
            "response_format": {"type": "json_object"},
        }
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
