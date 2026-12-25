"""Model interface, completion cache and a hard budget cap, shared by every LLM-using project.

`item` is whatever the calling project uses to describe one task instance; only scripted mocks read
it, and the cache uses its `item_id` attribute (if any) to keep mock replies item-specific.
"""

from __future__ import annotations

import hashlib
import json
import threading
from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

Messages = list[dict[str, str]]


@dataclass
class Completion:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0
    cached: bool = False


class BudgetExceeded(RuntimeError):
    pass


class BudgetTracker:
    """Hard spending cap shared by all API models in a run.

    `reserve` is called *before* a request with a worst-case cost estimate. If the estimate could push
    the total over the cap the request is refused, so the cap is never crossed even on the last call.
    """

    def __init__(self, cap_usd: float):
        self.cap_usd = float(cap_usd)
        self.spent_usd = 0.0
        self._lock = threading.Lock()

    def reserve(self, est_usd: float) -> None:
        with self._lock:
            if self.spent_usd + est_usd > self.cap_usd:
                raise BudgetExceeded(
                    f"budget cap ${self.cap_usd:.2f} reached (spent ${self.spent_usd:.4f}, next call up to ${est_usd:.4f})"
                )

    def add(self, usd: float) -> None:
        with self._lock:
            self.spent_usd += usd

    @property
    def remaining(self) -> float:
        return self.cap_usd - self.spent_usd


class Model(ABC):
    name: str = "model"
    #: True for scripted baselines that may read the structured item (not just the prompt)
    is_mock: bool = False

    @abstractmethod
    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Any = None, context: dict[str, Any] | None = None) -> Completion:
        """Return the assistant reply to `messages`."""

    def close(self) -> None:  # release resources (GPU memory)
        return None


class FunctionModel(Model):
    """A scripted mock from a plain function (messages, item, context) -> reply text. For offline tests."""

    is_mock = True

    def __init__(self, fn: Callable[[Messages, Any, dict[str, Any] | None], str], name: str):
        self.fn = fn
        self.name = name

    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Any = None, context: dict[str, Any] | None = None) -> Completion:
        return Completion(text=self.fn(messages, item, context))


class CachedModel(Model):
    """Wrap a deterministic model with an on-disk completion cache (JSONL), so runs can resume."""

    def __init__(self, inner: Model, cache_path: Path):
        self.inner = inner
        self.name = inner.name
        self.is_mock = inner.is_mock
        self.path = Path(cache_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._cache: dict[str, dict[str, Any]] = {}
        if self.path.exists():
            for line in self.path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    rec = json.loads(line)
                    self._cache[rec["key"]] = rec["completion"]

    @staticmethod
    def key(name: str, messages: Messages, max_tokens: int, stop: list[str] | None) -> str:
        blob = json.dumps([name, messages, max_tokens, stop or []], sort_keys=True)
        return hashlib.sha256(blob.encode()).hexdigest()

    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Any = None, context: dict[str, Any] | None = None) -> Completion:
        # scripted baselines read the item itself, so identical messages do not imply identical replies
        item_id = getattr(item, "item_id", None)
        k = self.key(self.name + ("|" + str(item_id) if (self.is_mock and item_id is not None) else ""),
                     messages, max_tokens, stop)
        if k in self._cache:
            c = Completion(**self._cache[k])
            c.cached = True
            c.cost_usd = 0.0
            return c
        c = self.inner.generate(messages, max_tokens, stop=stop, item=item, context=context)
        d = asdict(c)
        self._cache[k] = d
        with self.path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"key": k, "completion": d}) + "\n")
        return c

    def close(self) -> None:
        self.inner.close()
