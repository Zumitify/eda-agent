"""LLM client wrapper: provider-agnostic interface, retries, token accounting.

Only the Anthropic provider is implemented. Every call goes through
``LLMClient.complete`` (free text) or ``LLMClient.complete_structured``
(Pydantic-validated output), so swapping providers means implementing one
class.
"""

from __future__ import annotations

import json
import os
import time
from typing import Type, TypeVar

import structlog
from pydantic import BaseModel, ValidationError

from eda_agent.models import LLMConfig

log = structlog.get_logger()

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """Raised when the LLM call fails after retries or returns unusable output."""


class LLMClient:
    """Thin wrapper over the Anthropic SDK with structured-output support
    and cumulative token accounting."""

    def __init__(self, config: LLMConfig, api_key: str | None = None):
        self.config = config
        self.total_input_tokens = 0
        self.total_output_tokens = 0
        self._client = None
        self._api_key = api_key or os.environ.get("ANTHROPIC_API_KEY")

    # Lazily construct so unit tests / --help never need credentials.
    @property
    def client(self):
        if self._client is None:
            import anthropic

            self._client = anthropic.Anthropic(api_key=self._api_key)
        return self._client

    @property
    def total_tokens(self) -> int:
        return self.total_input_tokens + self.total_output_tokens

    def _record_usage(self, usage) -> None:
        self.total_input_tokens += getattr(usage, "input_tokens", 0) or 0
        self.total_output_tokens += getattr(usage, "output_tokens", 0) or 0

    def ping(self) -> str:
        """Cheap connectivity check; returns the model's reply text."""
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=16,
            messages=[{"role": "user", "content": "Reply with the single word: pong"}],
        )
        self._record_usage(response.usage)
        return next((b.text for b in response.content if b.type == "text"), "")

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        """Free-text completion."""
        response = self.client.messages.create(
            model=self.config.model,
            max_tokens=max_tokens or self.config.max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        self._record_usage(response.usage)
        text = next((b.text for b in response.content if b.type == "text"), "")
        log.debug("llm.complete", chars=len(text))
        return text

    def complete_structured(
        self,
        system: str,
        user: str,
        output_model: Type[T],
        max_tokens: int | None = None,
        max_retries: int = 2,
    ) -> T:
        """Completion validated against a Pydantic model.

        Uses the API's structured-output support (``messages.parse``) when
        available, falling back to JSON-in-text extraction so older SDK
        versions and mocked clients keep working.
        """
        last_err: Exception | None = None
        for attempt in range(1 + max_retries):
            try:
                return self._structured_once(system, user, output_model, max_tokens)
            except (ValidationError, json.JSONDecodeError, ValueError) as e:
                last_err = e
                log.warning("llm.structured_retry", attempt=attempt, error=str(e))
                time.sleep(0.5 * (attempt + 1))
        raise LLMError(
            f"LLM failed to produce valid {output_model.__name__} "
            f"after {max_retries + 1} attempts: {last_err}"
        )

    def _structured_once(
        self, system: str, user: str, output_model: Type[T], max_tokens: int | None
    ) -> T:
        parse = getattr(self.client.messages, "parse", None)
        if parse is not None:
            try:
                response = parse(
                    model=self.config.model,
                    max_tokens=max_tokens or self.config.max_tokens,
                    system=system,
                    messages=[{"role": "user", "content": user}],
                    output_format=output_model,
                )
                self._record_usage(response.usage)
                if response.parsed_output is not None:
                    return response.parsed_output
            except (TypeError, AttributeError):
                pass  # SDK without structured-output support — fall through
        # Fallback: ask for JSON and parse it out of the reply.
        schema = json.dumps(output_model.model_json_schema(), indent=None)
        text = self.complete(
            system=system
            + "\n\nRespond ONLY with a JSON object matching this schema "
            "(no prose, no markdown fences):\n" + schema,
            user=user,
            max_tokens=max_tokens,
        )
        return output_model.model_validate_json(_extract_json(text))


def _extract_json(text: str) -> str:
    """Pull the first JSON object out of a possibly-fenced reply."""
    text = text.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
        text = text.strip()
    start = text.find("{")
    if start == -1:
        raise ValueError("no JSON object found in LLM reply")
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]
    raise ValueError("unbalanced JSON object in LLM reply")
