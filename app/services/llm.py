"""Graceful Gemini client wrapper.

If no API key is configured, or the call fails, we degrade to an explicit
`None` rather than crashing - so the pipeline still works for EDA-only use.
"""

from __future__ import annotations

from typing import Optional

from ..config import get_settings


class LLMClient:
    def __init__(self) -> None:
        settings = get_settings()
        self._client = None
        self.model = settings.gemini_model
        self.temperature = settings.gemini_temperature
        self._load(settings.gemini_api_key)

    def _load(self, api_key: str) -> None:
        if not api_key:
            return
        try:
            from google import genai  # type: ignore

            self._client = genai.Client(api_key=api_key)
        except Exception:
            self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def generate(self, prompt: str, temperature: Optional[float] = None) -> Optional[str]:
        if not self.available:
            return None
        try:
            from google.genai import types  # type: ignore

            resp = self._client.models.generate_content(
                model=self.model,
                contents=prompt,
                config=types.GenerateContentConfig(
                    temperature=temperature if temperature is not None else self.temperature
                ),
            )
            text = getattr(resp, "text", None)
            return text.strip() if text else None
        except Exception:
            return None


_client: Optional[LLMClient] = None


def get_llm_client() -> LLMClient:
    global _client
    if _client is None:
        _client = LLMClient()
    return _client
