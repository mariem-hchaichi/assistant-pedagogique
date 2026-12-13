"""Client LLM générique (API compatible OpenAI).

Le même code fonctionne avec :
  - Groq (gratuit, rapide)   LLM_BASE_URL=https://api.groq.com/openai/v1
  - Ollama (local, hors-ligne) LLM_BASE_URL=http://localhost:11434/v1
  - OpenAI, Mistral, etc.
"""
from __future__ import annotations

import json
import re

from openai import OpenAI

from .config import settings


class LLM:
    def __init__(self, base_url: str | None = None, api_key: str | None = None,
                 model: str | None = None, temperature: float | None = None,
                 max_tokens: int | None = None):
        self.model = model or settings.llm_model
        self.temperature = settings.llm_temperature if temperature is None else temperature
        self.max_tokens = max_tokens or settings.llm_max_tokens
        self.client = OpenAI(base_url=base_url or settings.llm_base_url,
                             api_key=api_key or settings.llm_api_key or "ollama")

    def chat(self, messages: list[dict], temperature: float | None = None,
             max_tokens: int | None = None) -> str:
        resp = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=self.temperature if temperature is None else temperature,
            max_tokens=max_tokens or self.max_tokens,
        )
        return (resp.choices[0].message.content or "").strip()

    def complete(self, system: str, user: str, **kw) -> str:
        return self.chat([{"role": "system", "content": system},
                          {"role": "user", "content": user}], **kw)


def extract_json(text: str):
    """Extrait le premier objet/tableau JSON d'une réponse de LLM
    (tolère les blocs ```json ... ``` et le texte autour)."""
    text = re.sub(r"```(?:json)?", "", text)
    starts = [i for i in (text.find("{"), text.find("[")) if i != -1]
    if not starts:
        raise ValueError("Aucun JSON trouvé dans la réponse du modèle")
    start = min(starts)
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    end = text.rfind(closer)
    if end <= start:
        raise ValueError("JSON incomplet dans la réponse du modèle")
    return json.loads(text[start:end + 1])
