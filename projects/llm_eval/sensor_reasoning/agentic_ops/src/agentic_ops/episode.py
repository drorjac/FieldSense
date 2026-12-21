"""Run one episode of a policy and summarise it."""

from __future__ import annotations

from .policies.scripted import Policy
from .sim import Condition, EpisodeSummary, NetworkSim, make_scenario, summarize


def run_episode(policy: Policy, seed: int, condition: Condition) -> tuple[EpisodeSummary, NetworkSim]:
    sim = NetworkSim(make_scenario(seed, condition))
    policy.reset(sim)
    while not sim.done():
        action, node = policy.act(sim)
        sim.apply(action, node)
    return summarize(sim, policy.name), sim
