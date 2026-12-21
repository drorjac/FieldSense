"""Scripted policies: a runbook an operations team would write, and two floor baselines.

The runbook reads the same full observation the RL policy gets. It trusts the dashboard's per-node
loss / error / utilisation alarms (as legacy alerting does) but uses the independent signals
(process state, optical power, config history) to choose the fix.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from ..sim import N_NODES, NetworkSim


class Policy:
    name = "policy"

    def reset(self, sim: NetworkSim) -> None:
        return None

    def act(self, sim: NetworkSim) -> tuple[str, int | None]:
        raise NotImplementedError


class NoopPolicy(Policy):
    name = "noop"

    def act(self, sim: NetworkSim) -> tuple[str, int | None]:
        return "wait", None


class RandomPolicy(Policy):
    name = "random"

    def reset(self, sim: NetworkSim) -> None:
        self.rng = np.random.default_rng(sim.sc.seed + 7)

    def act(self, sim: NetworkSim) -> tuple[str, int | None]:
        from ..env import N_ACTIONS, decode_action

        return decode_action(int(self.rng.integers(N_ACTIONS)))


class RunbookPolicy(Policy):
    name = "scripted_runbook"

    def reset(self, sim: NetworkSim) -> None:
        self.restarts: dict[int, int] = {}
        self.rolled_back: set[int] = set()

    def _plan(self, n: int, d: dict[str, Any]) -> tuple[int, str] | None:
        """(priority, action) for node n, lower priority = more urgent; None if nothing to do."""
        if d["process"] != "running":
            if self.restarts.get(n, 0) >= 2 and not d["incident_open"]:
                return 0, "open_incident"  # keeps crashing after restarts: escalate
            return 0, "restart"
        if d["error_rate"] > 0.02 and d["config_changed_steps_ago"] is not None and n not in self.rolled_back:
            return 1, "rollback"
        if d["optical_rx_dbm"] < -14 or (d["loss"] > 0.02 and d["utilization"] < 0.9):
            if not d["incident_open"]:
                return 2, "open_incident"
            if not d["rerouted"]:
                return 3, "reroute"
        if d["error_rate"] > 0.02 and not d["incident_open"]:
            return 4, "open_incident"
        if d["utilization"] > 0.85 and not d["capacity_scaled"]:
            return 5, "scale_capacity"
        return None

    def act(self, sim: NetworkSim) -> tuple[str, int | None]:
        plans = []
        for n in range(N_NODES):
            p = self._plan(n, sim.detail(n))
            if p:
                plans.append((p[0], n, p[1]))
        if not plans:
            return "wait", None
        _, n, action = min(plans)
        if action == "restart":
            self.restarts[n] = self.restarts.get(n, 0) + 1
        if action == "rollback":
            self.rolled_back.add(n)
        return action, n
