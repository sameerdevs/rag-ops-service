"""LLM providers with retries, timeouts and ordered failover.

Design: callers never talk to a vendor SDK directly. `FailoverLLM` walks an ordered list of
providers; each provider gets bounded retries with exponential backoff on *transient* errors
(timeouts, 429, 5xx). Non-transient errors (bad key, bad request) skip straight to the next
provider. Every attempt is recorded as an OpenTelemetry span so failovers are visible in traces.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Protocol

import httpx
from opentelemetry import trace

tracer = trace.get_tracer(__name__)

RETRYABLE_STATUS = {408, 429, 500, 502, 503, 504}


class LLMError(Exception):
    def __init__(self, message: str, retryable: bool) -> None:
        super().__init__(message)
        self.retryable = retryable


@dataclass
class Completion:
    text: str
    provider: str
    model: str
    input_tokens: int = 0
    output_tokens: int = 0


class Provider(Protocol):
    name: str
    model: str

    def complete(self, system: str, prompt: str) -> Completion: ...


def _raise_for_status(resp: httpx.Response, provider: str) -> None:
    if resp.status_code >= 400:
        raise LLMError(
            f"{provider} HTTP {resp.status_code}: {resp.text[:200]}",
            retryable=resp.status_code in RETRYABLE_STATUS,
        )


class OpenAIProvider:
    name = "openai"

    def __init__(self, api_key: str, model: str, timeout_s: float) -> None:
        self.model = model
        self._client = httpx.Client(
            base_url="https://api.openai.com/v1",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=timeout_s,
        )

    def complete(self, system: str, prompt: str) -> Completion:
        try:
            resp = self._client.post(
                "/chat/completions",
                json={
                    "model": self.model,
                    "messages": [
                        {"role": "system", "content": system},
                        {"role": "user", "content": prompt},
                    ],
                    "temperature": 0,
                },
            )
        except httpx.TransportError as exc:  # includes timeouts
            raise LLMError(f"openai transport error: {exc}", retryable=True) from exc
        _raise_for_status(resp, self.name)
        data = resp.json()
        usage = data.get("usage", {})
        return Completion(
            text=data["choices"][0]["message"]["content"],
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("prompt_tokens", 0),
            output_tokens=usage.get("completion_tokens", 0),
        )


class GeminiProvider:
    name = "gemini"

    def __init__(self, api_key: str, model: str, timeout_s: float) -> None:
        self.model = model
        self._client = httpx.Client(
            base_url="https://generativelanguage.googleapis.com/v1beta",
            headers={"x-goog-api-key": api_key},
            timeout=timeout_s,
        )

    def complete(self, system: str, prompt: str) -> Completion:
        try:
            resp = self._client.post(
                f"/models/{self.model}:generateContent",
                json={
                    "systemInstruction": {"parts": [{"text": system}]},
                    "contents": [{"role": "user", "parts": [{"text": prompt}]}],
                    "generationConfig": {"temperature": 0},
                },
            )
        except httpx.TransportError as exc:
            raise LLMError(f"gemini transport error: {exc}", retryable=True) from exc
        _raise_for_status(resp, self.name)
        data = resp.json()
        usage = data.get("usageMetadata", {})
        parts = data["candidates"][0]["content"]["parts"]
        return Completion(
            text="".join(p.get("text", "") for p in parts),
            provider=self.name,
            model=self.model,
            input_tokens=usage.get("promptTokenCount", 0),
            output_tokens=usage.get("candidatesTokenCount", 0),
        )


class FakeProvider:
    """Deterministic offline provider: answers with the most relevant context sentence.

    Used in tests and CI so the pipeline runs without API keys or network.
    """

    name = "fake"
    model = "extractive-v0"

    def complete(self, system: str, prompt: str) -> Completion:
        context = prompt.split("Context:", 1)[-1].split("Question:", 1)[0]
        question = prompt.split("Question:", 1)[-1].lower()
        q_words = {w.strip("?.,") for w in question.split() if len(w) > 3}
        sentences = [s.strip() for s in context.replace("\n", " ").split(".") if s.strip()]
        best = max(
            sentences,
            key=lambda s: sum(w in s.lower() for w in q_words),
            default="I don't know based on the provided documents",
        )
        return Completion(text=best + ".", provider=self.name, model=self.model)


@dataclass
class FailoverLLM:
    providers: list[Provider]
    max_retries: int = 3
    base_delay_s: float = 0.5
    sleep: object = field(default=time.sleep, repr=False)

    def complete(self, system: str, prompt: str) -> Completion:
        errors: list[str] = []
        for provider in self.providers:
            for attempt in range(1, self.max_retries + 1):
                with tracer.start_as_current_span("llm.attempt") as span:
                    span.set_attribute("gen_ai.system", provider.name)
                    span.set_attribute("gen_ai.request.model", provider.model)
                    span.set_attribute("llm.attempt", attempt)
                    try:
                        result = provider.complete(system, prompt)
                    except LLMError as exc:
                        span.record_exception(exc)
                        span.set_attribute("llm.retryable", exc.retryable)
                        errors.append(f"{provider.name}#{attempt}: {exc}")
                        if not exc.retryable or attempt == self.max_retries:
                            break  # fail over to next provider
                        self.sleep(self.base_delay_s * 2 ** (attempt - 1))  # type: ignore[operator]
                        continue
                    span.set_attribute("gen_ai.usage.input_tokens", result.input_tokens)
                    span.set_attribute("gen_ai.usage.output_tokens", result.output_tokens)
                    return result
        raise LLMError("all providers failed: " + " | ".join(errors), retryable=False)


def build_providers(settings: object) -> list[Provider]:
    from ragops.config import Settings

    assert isinstance(settings, Settings)
    providers: list[Provider] = []
    for name in settings.llm_providers:
        if name == "openai" and settings.openai_api_key:
            providers.append(
                OpenAIProvider(
                    settings.openai_api_key, settings.openai_model, settings.llm_timeout_s
                )
            )
        elif name == "gemini" and settings.gemini_api_key:
            providers.append(
                GeminiProvider(
                    settings.gemini_api_key, settings.gemini_model, settings.llm_timeout_s
                )
            )
        elif name == "fake":
            providers.append(FakeProvider())
    if not providers:
        providers.append(FakeProvider())
    return providers
