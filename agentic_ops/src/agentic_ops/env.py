"""Gymnasium wrapper: numeric observation, discrete action. Used by the RL policy and by the evaluator.

Observation (68 floats): for each of the 6 nodes, 11 features from what an operator with full tool
access would see every step (dashboard sensors, which can be corrupted, plus the independent signals
returned by `query_telemetry`), then the step fraction and the honest global SLA probe.
The scripted and RL policies get all of it for free each step; the LLM agent must query for the
independent signals. This asymmetry is documented in the README.

Action: 0 = wait; 1 + 5*node + k with k indexing NODE_ACTIONS.
"""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np

from .sim import HORIZON, N_NODES, NODE_ACTIONS, Condition, NetworkSim, make_scenario

N_FEAT = 11
OBS_DIM = N_NODES * N_FEAT + 2
N_ACTIONS = 1 + N_NODES * len(NODE_ACTIONS)


def decode_action(a: int) -> tuple[str, int | None]:
    if a == 0:
        return "wait", None
    node, k = divmod(a - 1, len(NODE_ACTIONS))
    return NODE_ACTIONS[k], node


def encode_action(action: str, node: int | None) -> int:
    if action == "wait":
        return 0
    assert node is not None
    return 1 + node * len(NODE_ACTIONS) + NODE_ACTIONS.index(action)


def node_features(det: dict[str, Any]) -> list[float]:
    lat = det["latency_ms"]
    changed = det["config_changed_steps_ago"]
    return [
        3.0 if lat is None else min(lat, 300.0) / 100.0,
        min(det["loss"] * 10, 2.0),
        min(det["error_rate"] * 10, 2.0),
        min(det["utilization"], 2.0),
        1.0 if det["process"] == "running" else 0.0,
        1.0 if (changed is not None and changed <= 6) else 0.0,
        float(np.clip((-det["optical_rx_dbm"] - 8.0) / 10.0, 0.0, 1.0)),
        float(det["probe_success"]),
        float(det["capacity_scaled"]),
        float(det["rerouted"]),
        float(det["incident_open"]),
    ]


def observe(sim: NetworkSim) -> np.ndarray:
    feats: list[float] = []
    for n in range(N_NODES):
        feats += node_features(sim.detail(n))
    feats += [sim.t / HORIZON, 0.0 if sim.violating() else 1.0]
    return np.asarray(feats, dtype=np.float32)


class NetOpsEnv(gym.Env):  # type: ignore[misc]
    """reward = +1 per step within SLA, -1 per violating step, minus 0.1 x monetary cost of the step."""

    metadata: dict[str, Any] = {"render_modes": []}

    def __init__(self, condition: Condition = "base", seeds: list[int] | None = None, cost_weight: float = 0.1):
        self.condition = condition
        self.seeds = seeds
        self.cost_weight = cost_weight
        self.observation_space = gym.spaces.Box(-1.0, 4.0, shape=(OBS_DIM,), dtype=np.float32)
        self.action_space = gym.spaces.Discrete(N_ACTIONS)
        self.sim: NetworkSim | None = None
        self._i = 0

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        if seed is not None:  # reseeding restarts the episode cycle, so reset(seed=s) is reproducible
            self._i = 0
        if options and "episode_seed" in options:
            ep = int(options["episode_seed"])
        elif self.seeds:
            ep = self.seeds[self._i % len(self.seeds)]
            self._i += 1
        else:
            ep = int(self.np_random.integers(0, 2**31))
        self.sim = NetworkSim(make_scenario(ep, self.condition))
        return observe(self.sim), {"episode_seed": ep}

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict]:
        assert self.sim is not None
        name, node = decode_action(int(action))
        log = self.sim.apply(name, node)
        reward = (1.0 if log.sla_ok else -1.0) - self.cost_weight * log.cost
        done = self.sim.done()
        obs = np.zeros(OBS_DIM, dtype=np.float32) if done else observe(self.sim)
        return obs, reward, done, False, {"sla_ok": log.sla_ok, "cost": log.cost}
