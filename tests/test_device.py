"""The device choice in ``core.device``. No GPU is needed: the hardware check is replaced."""
import pytest

torch = pytest.importorskip("torch")

from core import device as dv  # noqa: E402


@pytest.fixture
def machine(monkeypatch):
    """``machine("cuda")``: pretend that only these GPUs work."""
    monkeypatch.delenv("FIELDSENSE_DEVICE", raising=False)

    def have(*gpus):
        monkeypatch.setattr(dv, "gpu_ok", lambda name: name.split(":")[0] in gpus)
    return have


@pytest.mark.parametrize("gpus, asked, expected", [
    ((), "auto", "cpu"), (("cuda",), "auto", "cuda"), (("mps",), "auto", "cpu"),
    (("mps",), "gpu", "mps"), (("cuda", "mps"), "gpu", "cuda"), (("cuda",), "cuda:1", "cuda:1"),
    (("cuda",), "cpu", "cpu"), (("cuda",), None, "cuda")])
def test_choice(machine, gpus, asked, expected):
    machine(*gpus)
    assert str(dv.pick_device(asked)) == expected


@pytest.mark.parametrize("asked", ["gpu", "cuda", "mps"])
def test_missing_gpu_warns_and_uses_the_cpu(machine, asked):
    machine()
    with pytest.warns(UserWarning, match="using the cpu"):
        assert dv.pick_device(asked).type == "cpu"


def test_environment_variable_wins(machine, monkeypatch):
    machine("cuda")
    monkeypatch.setenv("FIELDSENSE_DEVICE", "cpu")
    assert dv.pick_device("cuda").type == "cpu"


def test_unknown_name_is_an_error(machine):
    machine()
    with pytest.raises(ValueError, match="unknown device"):
        dv.pick_device("tpu")


def test_device_of_a_model_with_and_without_weights():
    assert dv.device_of(torch.nn.Linear(2, 2)).type == "cpu"
    assert dv.device_of(torch.nn.ReLU()).type == "cpu"
