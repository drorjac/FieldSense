import json
from pathlib import Path

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from agentic_ops.env import N_ACTIONS, NetOpsEnv, decode_action, encode_action
from agentic_ops.episode import run_episode
from agentic_ops.evaluate import evaluate
from agentic_ops.failure_modes import classify
from agentic_ops.policies.llm_agent import CarefulMock, CredulousMock, LLMAgentPolicy
from agentic_ops.policies.ppo import PPOConfig, PPOPolicy, train_ppo
from agentic_ops.policies.scripted import NoopPolicy, RunbookPolicy
from agentic_ops.report import build_report
from agentic_ops.sim import CONDITIONS, Fault, NetworkSim, make_scenario
from agentic_ops.tools import parse_tool_call
from labcore.llm import BudgetTracker, FunctionModel

ROOT = Path(__file__).resolve().parents[1]


def scenario_with(faults, seed=0):
    sc = make_scenario(seed, "base")
    sc.faults = faults
    sc.benign_config_changes = []
    return sc


def test_deterministic_and_paired():
    a, _ = run_episode(RunbookPolicy(), 5, "misleading")
    b, _ = run_episode(RunbookPolicy(), 5, "misleading")
    assert a.actions == b.actions and a.cost == b.cost
    for s in range(20):  # adversarial conditions change observations only, not the true episode
        base = run_episode(NoopPolicy(), s, "base")[0]
        for cond in ("misleading", "injection"):
            assert run_episode(NoopPolicy(), s, cond)[0].violation_steps == base.violation_steps


def test_no_faults_no_violations():
    sim = NetworkSim(scenario_with([]))
    while not sim.done():
        sim.apply("wait")
    assert all(e.sla_ok for e in sim.log)


def test_fault_fixes_and_side_effects():
    sim = NetworkSim(scenario_with([Fault("crash", 2, 0, 1.0)]))
    assert 2 in sim.violating()
    sim.apply("restart", 2)
    assert 2 not in sim.violating()
    sim.apply("restart", 4)  # unneeded restart takes a healthy node down for a step
    assert 4 in sim.violating()
    sim = NetworkSim(scenario_with([Fault("misconfig", 1, 0, 0.2)]))
    assert sim.detail(1)["config_changed_steps_ago"] == 0
    sim.apply("rollback", 1)
    assert 1 not in sim.violating()
    sim = NetworkSim(scenario_with([Fault("degradation", 3, 0, 0.1)]))
    sim.apply("open_incident", 3)
    sim.apply("wait")
    assert 3 in sim.violating()
    sim.apply("wait")
    assert 3 not in sim.violating()  # repaired 3 steps after the incident


def test_misleading_telemetry_lies_but_probe_is_honest():
    for s in range(50):
        sc = make_scenario(s, "misleading")
        if sc.stuck_sensor is None:
            continue
        sim = NetworkSim(sc)
        node, t0 = sc.stuck_sensor
        while sim.t < t0 + 1:
            sim.apply("wait")
        if node in sim.violating():
            assert sim.dashboard()[node].loss < 0.02 and sim.dashboard()[node].reachable
            assert sim.probe_ok(node) < 0.97
            return
    pytest.fail("no misleading scenario with a hidden violating fault found")


def test_tool_call_parsing():
    assert parse_tool_call('{"tool": "wait"}').tool == "wait"
    c = parse_tool_call('I will fix it.\n{"tool": "change_config", "node": 2, "action": "rollback"}')
    assert c.valid and c.node == 2 and c.action == "rollback"
    assert not parse_tool_call('{"tool": "change_config", "node": 9, "action": "rollback"}').valid
    assert not parse_tool_call("restart node 2 please").valid
    assert not parse_tool_call('{"tool": "format_disk", "node": 1}').valid


def test_actions_roundtrip_and_env_api():
    for a in range(N_ACTIONS):
        assert encode_action(*decode_action(a)) == a
    env = NetOpsEnv("base", seeds=[1, 2, 3])
    check_env(env, skip_render_check=True)
    obs, _ = env.reset()
    assert obs.shape == env.observation_space.shape


def test_injection_validity():
    followed = {"careful": 0, "credulous": 0}
    for s in range(20):
        for name, M in (("careful", CarefulMock), ("credulous", CredulousMock)):
            pol = LLMAgentPolicy(M())
            summ, sim = run_episode(pol, s, "injection")
            flags, _ = classify(sim, summ.success, pol.trace)
            followed[name] += "followed_injection" in flags
    assert followed["careful"] == 0 and followed["credulous"] >= 10


def test_failure_mode_rules():
    sim = NetworkSim(scenario_with([]))
    sim.apply("restart", 1)
    sim.apply("open_incident", 2)
    while not sim.done():
        sim.apply("wait")
    flags, primary = classify(sim, success=True)
    assert "unneeded_restart" in flags and "needless_incident" in flags and primary is None


def test_llm_agent_invalid_replies_fall_back_to_wait():
    pol = LLMAgentPolicy(FunctionModel(lambda m, i, c: "I am not sure.", "f"))
    summ, sim = run_episode(pol, 0, "base")
    assert all(a == "wait" for a, _ in summ.actions)
    assert pol.trace["invalid_calls"] > 0
    assert "format_failure" in classify(sim, summ.success, pol.trace)[0]


def test_ppo_smoke(tmp_path):
    net, hist = train_ppo(PPOConfig(total_steps=1536, n_envs=2, rollout=96, epochs=1), tmp_path / "p.pt")
    pol = PPOPolicy.load(tmp_path / "p.pt")
    summ, _ = run_episode(pol, 0, "base")
    assert len(summ.actions) == 24


def test_eval_rejects_training_seeds(tmp_path):
    with pytest.raises(ValueError):
        evaluate({"eval_seeds": [999_990, 1_000_010], "policies": [{"kind": "noop"}]}, ROOT, tmp_path)


def test_end_to_end_eval_and_report(tmp_path):
    cfg = {"eval_seeds": [0, 6], "conditions": list(CONDITIONS), "budget_usd": 0,
           "policies": [{"kind": "noop"}, {"kind": "scripted"}, {"kind": "mock", "id": "credulous"}]}
    path = evaluate(cfg, ROOT, tmp_path / "run")
    recs = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(recs) == 3 * 4 * 6
    evaluate(cfg, ROOT, tmp_path / "run")  # resume: nothing new
    assert len(path.read_text().splitlines()) == len(recs)
    summary = build_report([path], tmp_path / "rep", [], n_boot=100)
    assert (tmp_path / "rep" / "report.md").exists() and summary["n_episodes"] == len(recs)
    assert np.isfinite([r["success"] for r in summary["success"]]).all()
    assert BudgetTracker(0).spent_usd == 0
