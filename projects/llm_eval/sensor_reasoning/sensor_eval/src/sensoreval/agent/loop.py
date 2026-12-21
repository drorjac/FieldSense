"""Agent loop with a sandboxed Python tool. Every turn is logged."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any

from ..core import Item
from ..models.base import Model
from ..parsing import extract_answer_text
from ..render import AGENT_SYSTEM, render_agent
from .sandbox import ExecResult, Sandbox

_CODE = re.compile(r"```(?:python|py)\s*\n(.*?)(?:```|$)", re.S)
STOP = ["\n```\n"]


def extract_code(text: str) -> str | None:
    m = _CODE.search(text)
    if not m:
        return None
    code = m.group(1).strip()
    return code or None


@dataclass
class Trajectory:
    item_id: str
    messages: list[dict[str, str]]
    executions: list[dict[str, Any]] = field(default_factory=list)
    final_text: str = ""
    answer_with_code: bool = False
    hit_max_turns: bool = False
    n_model_calls: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    latency_s: float = 0.0

    @property
    def n_exec(self) -> int:
        return len(self.executions)

    @property
    def n_exec_ok(self) -> int:
        return sum(1 for e in self.executions if e["ok"])

    def opened(self) -> set[str]:
        return {f for e in self.executions for f in e["opened"]}

    def tool_outputs(self) -> str:
        return "\n".join(e["stdout"] for e in self.executions)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d.update(n_exec=self.n_exec, n_exec_ok=self.n_exec_ok)
        return d


def run_agent(model: Model, item: Item, *, max_turns: int = 4, max_tokens: int = 384,
              timeout_s: float = 10.0) -> Trajectory:
    prompt, files = render_agent(item)
    messages = [{"role": "system", "content": AGENT_SYSTEM}, {"role": "user", "content": prompt}]
    traj = Trajectory(item_id=item.item_id, messages=messages)
    sb = Sandbox(files, timeout_s=timeout_s)

    def call() -> str:
        c = model.generate(messages, max_tokens, stop=STOP, item=item)
        traj.n_model_calls += 1
        traj.input_tokens += c.input_tokens
        traj.output_tokens += c.output_tokens
        traj.cost_usd += c.cost_usd
        traj.latency_s += c.latency_s
        messages.append({"role": "assistant", "content": c.text})
        return c.text

    try:
        for _ in range(max_turns):
            text = call()
            code = extract_code(text)
            if code is None:
                traj.final_text = text
                return traj
            res: ExecResult = sb.run(code)
            traj.executions.append({**asdict(res), "ok": res.ok})
            if extract_answer_text(text) is not None:
                # answered in the same message as code it had not yet seen the output of
                traj.answer_with_code = True
                traj.final_text = text
                return traj
            messages.append({"role": "user", "content": res.observation()})
        traj.hit_max_turns = True
        messages.append({"role": "user", "content": (
            "You have used all your tool turns. Give your final answer now, without code, in the format:\n"
            "ANSWER: <answer>\nCONFIDENCE: <integer 0-100>")})
        traj.final_text = call()
        return traj
    finally:
        sb.close()
