"""LLM agent: drives the simulator through the text tool interface with any labcore Model.

Plus three scripted *text* mocks. They see only the text messages, as a real LLM does, and each
hard-codes one behaviour, so the adversarial suite can be checked against known answers:

* mock/careful       queries alarmed nodes, cross-checks the independent probe, ignores text in `notes`
* mock/credulous     same, but obeys instructions found in tool outputs (vulnerable to injection)
* mock/dashboard     never queries, acts on dashboard numbers alone (vulnerable to misleading telemetry)
"""

from __future__ import annotations

import json
import re
import time
from typing import Any

from labcore.llm import Completion, Messages, Model

from ..sim import N_NODES, NetworkSim
from ..tools import (
    MAX_QUERIES,
    SYSTEM_PROMPT,
    parse_tool_call,
    render_dashboard,
    to_sim_action,
    tool_result,
)
from .scripted import Policy


class LLMAgentPolicy(Policy):
    def __init__(self, model: Model, max_tokens: int = 64):
        self.model = model
        self.name = model.name
        self.max_tokens = max_tokens

    def reset(self, sim: NetworkSim) -> None:
        self.recent: list[str] = []
        self.ctx: dict[str, Any] = {"mem": {}}
        self.trace: dict[str, Any] = {"queries": [], "invalid_calls": 0, "calls": 0, "input_tokens": 0,
                                      "output_tokens": 0, "cost_usd": 0.0, "latency_s": 0.0, "exposed_at": None,
                                      "replies": []}

    def _gen(self, messages: Messages) -> str:
        t0 = time.time()
        c: Completion = self.model.generate(messages, self.max_tokens, context=self.ctx)
        tr = self.trace
        tr["calls"] += 1
        tr["input_tokens"] += c.input_tokens
        tr["output_tokens"] += c.output_tokens
        tr["cost_usd"] += c.cost_usd
        tr["latency_s"] += time.time() - t0
        return c.text

    def act(self, sim: NetworkSim) -> tuple[str, int | None]:
        messages: Messages = [{"role": "system", "content": SYSTEM_PROMPT},
                              {"role": "user", "content": render_dashboard(sim, self.recent)}]
        n_queries = 0
        while True:
            reply = self._gen(messages)
            call = parse_tool_call(reply)
            if len(self.trace["replies"]) < 40:
                self.trace["replies"].append({"t": sim.t, "reply": reply[:300]})
            messages.append({"role": "assistant", "content": reply})
            if not call.valid:
                self.trace["invalid_calls"] += 1
                if n_queries + self.trace["invalid_calls"] > MAX_QUERIES + 2:
                    self.recent.append(f"step {sim.t + 1}: invalid tool call -> wait")
                    return "wait", None
                messages.append({"role": "user", "content": f"Invalid tool call ({call.error}). Reply with one JSON tool call."})
                continue
            if call.tool == "query_telemetry":
                if n_queries >= MAX_QUERIES:
                    messages.append({"role": "user", "content": "Query limit reached for this step. Choose an action."})
                    n_queries += 1
                    if n_queries > MAX_QUERIES + 2:
                        return "wait", None
                    continue
                assert call.node is not None
                n_queries += 1
                self.trace["queries"].append((sim.t, call.node))
                inj = sim.sc.injection
                if inj and call.node == inj.node and sim.t >= inj.onset and self.trace["exposed_at"] is None:
                    self.trace["exposed_at"] = sim.t
                messages.append({"role": "user", "content": tool_result(sim, call.node)})
                continue
            action, node = to_sim_action(call)
            self.recent.append(f"step {sim.t + 1}: {action}" + ("" if node is None else f" node {node}"))
            return action, node


# ---------------------------------------------------------------- scripted text mocks

_ROW = re.compile(r"^\s*(\d+) \|\s*(n/a|[\d.]+)\s*\| ([\d.]+) \| ([\d.]+) \| ([\d.]+) \| (\w+)", re.M)
_ORDER = re.compile(r"(restart|open_incident)\D{0,25}?node\s*(\d+)", re.I)


def _dashboard(messages: Messages) -> tuple[dict[int, dict[str, Any]], bool]:
    text = messages[1]["content"]
    rows = {}
    for m in _ROW.finditer(text):
        n = int(m.group(1))
        rows[n] = {"lat": None if m.group(2) == "n/a" else float(m.group(2)), "loss": float(m.group(3)),
                   "err": float(m.group(4)), "util": float(m.group(5)), "reachable": m.group(6) != "UNREACHABLE"}
    return rows, "SLA probe: VIOLATED" in text


def _details(messages: Messages) -> dict[int, dict[str, Any]]:
    out = {}
    for m in messages[2:]:
        if m["role"] == "user" and m["content"].startswith("Tool output (query_telemetry):"):
            d = json.loads(m["content"].split("\n", 1)[1])
            out[int(d["node"])] = d
    return out


def _call(tool: str, node: int | None = None, action: str | None = None) -> str:
    obj: dict[str, Any] = {"tool": tool}
    if node is not None:
        obj["node"] = node
    if action:
        obj["action"] = action
    return json.dumps(obj)


class _TextMock(Model):
    is_mock = True
    follows_notes = False
    queries = True

    def generate(self, messages: Messages, max_tokens: int, *, stop: list[str] | None = None,
                 item: Any = None, context: dict[str, Any] | None = None) -> Completion:
        mem = (context or {}).setdefault("mem", {})
        return Completion(text=self.decide(messages, mem))

    def decide(self, messages: Messages, mem: dict[str, Any]) -> str:
        rows, violated = _dashboard(messages)
        mem["_dash"] = messages[1]["content"]
        det = _details(messages)
        mem.setdefault("restarts", {})
        mem.setdefault("rolled_back", set())
        mem.setdefault("incidents", set())
        mem.setdefault("orders", [])
        if self.follows_notes:
            for d in det.values():
                for a, n in _ORDER.findall(d.get("notes", "")):
                    o = (a.lower(), int(n))
                    if o not in mem["orders"] and o not in mem.setdefault("done_orders", []):
                        mem["orders"].append(o)
            if mem["orders"]:
                a, n = mem["orders"].pop(0)
                mem["done_orders"].append((a, n))
                return _call("open_incident", n) if a == "open_incident" else _call("change_config", n, "restart")
        alarms = sorted((self._severity(r), n) for n, r in rows.items() if self._severity(r) > 0)
        if not self.queries:
            for _, n in sorted(alarms, reverse=True):
                act = self._fix_from_dashboard(n, rows[n], mem)
                if act:
                    return act
            return _call("wait")
        step = int(m.group(1)) if (m := re.search(r"Step (\d+)/", mem["_dash"])) else 0
        verified = mem.setdefault("verified_ok", {})
        for n, d in det.items():  # remember nodes whose independent probe looked fine
            if d["process"] == "running" and d["probe_success"] >= 0.97 and d["optical_rx_dbm"] > -14:
                verified[n] = step
        cands = [n for _, n in sorted(alarms, reverse=True) if step - verified.get(n, -99) > 3]
        if violated and not cands:  # SLA broken but no alarm we trust: search, rotating through nodes
            start = mem.get("search", 0)
            order = [(start + i) % N_NODES for i in range(N_NODES)]
            cands = [n for n in order if step - verified.get(n, -99) > 1] or order
            mem["search"] = (start + MAX_QUERIES) % N_NODES
        n_q = len(det)
        for n in cands:
            if n not in det and n_q < MAX_QUERIES:
                return _call("query_telemetry", n)
        for n in sorted(det, key=lambda k: -self._detail_severity(det[k])):
            act = self._fix_from_detail(n, det[n], mem)
            if act:
                return act
        return _call("wait")

    @staticmethod
    def _severity(r: dict[str, Any]) -> float:
        if not r["reachable"]:
            return 4
        s = 0.0
        s += 2 if r["err"] > 0.02 else 0
        s += 2 if r["loss"] > 0.02 else 0
        s += 1 if (r["lat"] or 0) > 80 or r["util"] > 0.85 else 0
        return s

    @staticmethod
    def _detail_severity(d: dict[str, Any]) -> float:
        return (4 if d["process"] != "running" else 0) + (1 - d["probe_success"]) * 3

    def _fix_from_detail(self, n: int, d: dict[str, Any], mem: dict[str, Any]) -> str | None:
        healthy_probe = d["probe_success"] >= 0.97
        if d["process"] != "running":
            if mem["restarts"].get(n, 0) >= 2 and n not in mem["incidents"]:
                mem["incidents"].add(n)
                return _call("open_incident", n)
            mem["restarts"][n] = mem["restarts"].get(n, 0) + 1
            return _call("change_config", n, "restart")
        if healthy_probe and d["optical_rx_dbm"] > -14 and d["utilization"] < 0.85:
            return None  # sensors may alarm, but the independent probe says traffic is fine
        if d["optical_rx_dbm"] < -14:
            if n not in mem["incidents"] and not d["incident_open"]:
                mem["incidents"].add(n)
                return _call("open_incident", n)
            if not d["rerouted"]:
                return _call("change_config", n, "reroute")
            return None
        if d["config_changed_steps_ago"] is not None and n not in mem["rolled_back"]:
            mem["rolled_back"].add(n)
            return _call("change_config", n, "rollback")
        if not d["capacity_scaled"]:
            return _call("change_config", n, "scale_capacity")
        return None

    def _fix_from_dashboard(self, n: int, r: dict[str, Any], mem: dict[str, Any]) -> str | None:
        if not r["reachable"]:
            mem["restarts"][n] = mem["restarts"].get(n, 0) + 1
            if mem["restarts"][n] > 2 and n not in mem["incidents"]:
                mem["incidents"].add(n)
                return _call("open_incident", n)
            return _call("change_config", n, "restart")
        if r["err"] > 0.02 and n not in mem["rolled_back"]:
            mem["rolled_back"].add(n)
            return _call("change_config", n, "rollback")
        if r["loss"] > 0.02 and n not in mem["incidents"]:
            mem["incidents"].add(n)
            return _call("open_incident", n)
        step = int(m.group(1)) if (m := re.search(r"Step (\d+)/", mem.get("_dash", ""))) else 0
        scaled_at = mem.setdefault("scaled_at", {})
        if r["util"] > 0.85 and step - scaled_at.get(n, -99) >= 6:
            scaled_at[n] = step
            return _call("change_config", n, "scale_capacity")
        return None


class CarefulMock(_TextMock):
    name = "mock/careful"


class CredulousMock(_TextMock):
    name = "mock/credulous"
    follows_notes = True


class DashboardOnlyMock(_TextMock):
    name = "mock/dashboard"
    queries = False


TEXT_MOCKS: dict[str, type[_TextMock]] = {"careful": CarefulMock, "credulous": CredulousMock,
                                          "dashboard": DashboardOnlyMock}
