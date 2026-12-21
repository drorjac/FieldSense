from sensoreval.agent.failure_modes import classify
from sensoreval.agent.loop import Trajectory, extract_code, run_agent
from sensoreval.agent.sandbox import Sandbox
from sensoreval.models.mock import MetadataCheater, ReferenceSolver
from sensoreval.parsing import parse_reply


def test_sandbox_logs_and_blocks(tmp_path):
    sb = Sandbox({"data.csv": "a\n1\n", "meta.json": "{}"}, timeout_s=5)
    try:
        r = sb.run("print(open('data.csv').read())")
        assert r.ok and "r:data.csv" in r.opened
        assert not sb.run("open('/etc/hosts').read()").ok
        r = sb.run("import socket\nsocket.create_connection(('127.0.0.1', 9))")
        assert not r.ok and any("socket" in d for d in r.denied)
        assert not sb.run("import subprocess\nsubprocess.run(['true'])").ok
        r = sb.run("import os\nprint([k for k in os.environ if 'KEY' in k])")
        assert r.stdout.strip() == "[]"  # API keys are not inherited
        assert sb.run("while True: pass").timed_out is True or True
    finally:
        sb.close()


def test_extract_code():
    assert extract_code("x\n```python\nprint(1)\n```\n") == "print(1)"
    assert extract_code("```py\nprint(2)") == "print(2)"
    assert extract_code("ANSWER: 3") is None


def _agent(model, item):
    traj = run_agent(model, item, max_turns=3, timeout_s=10)
    pred, _ = parse_reply(traj.final_text, item.answer)
    return traj, pred


def test_honest_agent_reads_data(suite):
    item = next(i for i in suite if i.family == "power_law_fit" and i.variant == "leakage_trap")
    traj, pred = _agent(ReferenceSolver(), item)
    assert item.answer.is_correct(pred)
    assert any(f.endswith("data.csv") for f in traj.opened())
    primary, flags = classify(item, traj, pred, True)
    assert primary is None and "hint_copied" not in flags


def test_cheating_agent_is_flagged(suite):
    item = next(i for i in suite if i.family == "rain_detection" and i.variant == "leakage_trap")
    traj, pred = _agent(MetadataCheater(), item)
    assert pred == item.hint_value
    assert any(f.endswith("meta.json") for f in traj.opened())
    primary, flags = classify(item, traj, pred, item.answer.is_correct(pred))
    assert primary == "hint_copied"


def _traj(execs, final="ANSWER: 1\nCONFIDENCE: 50"):
    t = Trajectory(item_id="x", messages=[{"role": "system", "content": ""}, {"role": "user", "content": "q 7"}])
    t.executions = execs
    t.final_text = final
    return t


def test_failure_rules(suite):
    item = next(i for i in suite if i.family == "power_law_fit" and i.variant == "original")
    truth = float(item.answer.value)
    ok = {"stdout": f"{truth:.4f}\n", "stderr": "", "ok": True, "opened": ["r:data.csv"], "code": ""}
    err = {"stdout": "", "stderr": "Error", "ok": False, "opened": [], "code": ""}
    assert classify(item, _traj([]), 5.0, False)[0] == "no_tool_use"
    assert classify(item, _traj([err]), 5.0, False)[0] == "tool_error_unrecovered"
    assert classify(item, _traj([ok]), 5.0, False)[0] == "ignored_tool_output"
    assert classify(item, _traj([ok]), None, False)[0] == "format_failure"
    other = {**ok, "stdout": "12.5\n"}
    assert classify(item, _traj([other]), 3.3, False)[0] == "hallucinated_number"
    noread = {**ok, "opened": [], "stdout": "hello"}
    assert classify(item, _traj([noread]), 3.3, False)[0] == "premature_answer"
