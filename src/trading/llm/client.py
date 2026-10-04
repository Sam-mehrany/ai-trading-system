"""Local LLM client (Ollama).

Every call that feeds the system asks for JSON matching a pydantic schema, so
replies are machine-checked instead of trusted.
"""

from __future__ import annotations

import json
import logging
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from trading.config import get_settings

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, model: str | None = None, base_url: str | None = None):
        cfg = get_settings().llm
        self.model = model or cfg.model
        self.base_url = (base_url or cfg.base_url).rstrip("/")
        self.temperature = cfg.temperature
        self.max_tokens = cfg.max_tokens
        self.num_ctx = cfg.num_ctx
        self._http = httpx.Client(timeout=cfg.timeout_seconds)

    def list_models(self) -> list[str]:
        r = self._http.get(f"{self.base_url}/api/tags")
        r.raise_for_status()
        return [m["name"] for m in r.json().get("models", [])]

    def chat(
        self, system: str, user: str, fmt: dict | str | None = None,
        history: list[dict] | None = None, max_tokens: int | None = None, num_ctx: int | None = None,
    ) -> str:
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        messages += history or []
        payload = {
            "model": self.model,
            "stream": False,
            "messages": messages,
            # cap output: a model rambling inside a JSON string otherwise runs for minutes
            "options": {"temperature": self.temperature, "num_predict": max_tokens or self.max_tokens,
                        "num_ctx": num_ctx or self.num_ctx},
        }
        if fmt is not None:
            payload["format"] = fmt
        try:
            r = self._http.post(f"{self.base_url}/api/chat", json=payload)
            r.raise_for_status()
        except httpx.HTTPError as e:
            raise LLMError(f"Ollama request failed: {e}") from e
        return r.json()["message"]["content"]

    def structured(self, system: str, user: str, schema: type[T], retries: int = 2) -> T:
        """Ask for JSON constrained to `schema`; validate, retry on bad output.

        Give string fields a `max_length` in the schema: Ollama turns it into a
        grammar limit, which is what stops small models from rambling.
        """
        json_schema = schema.model_json_schema()
        history: list[dict] = []
        last_err: Exception | None = None
        for attempt in range(retries + 1):
            raw = self.chat(system, user, fmt=json_schema, history=history)
            try:
                return schema.model_validate(json.loads(raw))
            except (json.JSONDecodeError, ValidationError) as e:
                last_err = e
                log.warning("LLM returned invalid %s (attempt %d): %s", schema.__name__, attempt + 1, e)
                # at temperature 0 an identical retry gives an identical answer; add feedback
                history = [
                    {"role": "assistant", "content": raw[:500]},
                    {"role": "user", "content": f"That reply was invalid ({str(e)[:200]}). "
                                                "Answer again with complete, short JSON."},
                ]
        raise LLMError(f"No valid {schema.__name__} after {retries + 1} attempts: {last_err}")
