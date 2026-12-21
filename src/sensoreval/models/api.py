"""API models (Anthropic, OpenAI, Azure OpenAI). Keys are read from the environment only.

Each call reserves its worst-case cost (estimated input tokens + max_tokens output) in the shared
:class:`BudgetTracker` before it is sent, then books the actual cost from the usage report.
Keys are never logged, stored or put into results.
"""

from __future__ import annotations

import os
import time
from typing import Any

from ..core import Item
from .base import BudgetTracker, Completion, Messages, Model

SAFETY = 1.25  # margin on the worst-case estimate


def _est_tokens(messages: Messages) -> int:
    # numeric CSV tokenises at ~2 chars/token, prose at ~4; use 2 to stay conservative
    return int(sum(len(m["content"]) for m in messages) / 2.0) + 32


class _APIModel(Model):
    env_keys: tuple[str, ...] = ()

    def __init__(self, model_id: str, *, price_in_per_mtok: float, price_out_per_mtok: float,
                 budget: BudgetTracker, name: str | None = None, max_retries: int = 3):
        missing = [k for k in self.env_keys if not os.environ.get(k)]
        if missing:
            raise RuntimeError(f"missing environment variable(s): {', '.join(missing)}")
        self.model_id = model_id
        self.name = name or model_id
        self.p_in = price_in_per_mtok / 1e6
        self.p_out = price_out_per_mtok / 1e6
        self.budget = budget
        self.max_retries = max_retries

    def _call(self, messages: Messages, max_tokens: int, stop: list[str] | None) -> tuple[str, int, int]:
        raise NotImplementedError

    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Item | None = None, context: dict[str, Any] | None = None) -> Completion:
        self.budget.reserve(SAFETY * (_est_tokens(messages) * self.p_in + max_tokens * self.p_out))
        t0 = time.time()
        err: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                text, n_in, n_out = self._call(messages, max_tokens, stop)
                cost = n_in * self.p_in + n_out * self.p_out
                self.budget.add(cost)
                return Completion(text=text, input_tokens=n_in, output_tokens=n_out, cost_usd=cost,
                                  latency_s=time.time() - t0)
            except Exception as e:  # network / rate limit; the SDKs raise many types
                err = e
                time.sleep(2**attempt)
        raise RuntimeError(f"{self.name}: request failed after {self.max_retries} attempts: {type(err).__name__}")


class AnthropicModel(_APIModel):
    env_keys = ("ANTHROPIC_API_KEY",)

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        import anthropic

        self.client = anthropic.Anthropic()  # reads ANTHROPIC_API_KEY

    def _call(self, messages: Messages, max_tokens: int, stop: list[str] | None) -> tuple[str, int, int]:
        system = "\n".join(m["content"] for m in messages if m["role"] == "system")
        msgs = [m for m in messages if m["role"] != "system"]
        kw: dict[str, Any] = {"model": self.model_id, "max_tokens": max_tokens, "messages": msgs, "temperature": 0}
        if system:
            kw["system"] = system
        if stop:
            kw["stop_sequences"] = [s for s in stop if s.strip()]
        r = self.client.messages.create(**kw)
        text = "".join(b.text for b in r.content if getattr(b, "type", "") == "text")
        if r.stop_reason == "stop_sequence" and r.stop_sequence:
            text += r.stop_sequence
        return text, r.usage.input_tokens, r.usage.output_tokens


class OpenAIModel(_APIModel):
    env_keys: tuple[str, ...] = ("OPENAI_API_KEY",)

    def __init__(self, *a: Any, **kw: Any):
        super().__init__(*a, **kw)
        import openai

        self.client = openai.OpenAI()  # reads OPENAI_API_KEY

    def _call(self, messages: Messages, max_tokens: int, stop: list[str] | None) -> tuple[str, int, int]:
        r = self.client.chat.completions.create(model=self.model_id, messages=messages,
                                                max_completion_tokens=max_tokens, stop=stop or None, temperature=0)
        text = r.choices[0].message.content or ""
        u = r.usage
        return text, (u.prompt_tokens if u else 0), (u.completion_tokens if u else 0)


class AzureOpenAIModel(OpenAIModel):
    env_keys = ("AZURE_OPENAI_API_KEY", "AZURE_OPENAI_ENDPOINT")

    def __init__(self, *a: Any, **kw: Any):
        _APIModel.__init__(self, *a, **kw)
        import openai

        self.client = openai.AzureOpenAI(  # model_id is the deployment name
            api_version=os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21"),
        )
