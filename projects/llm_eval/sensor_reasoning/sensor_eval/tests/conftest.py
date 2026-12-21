import pytest

from sensoreval.perturbations import PERTURBATIONS
from sensoreval.suite import SuiteSpec, build_suite
from sensoreval.tasks import FAMILIES


@pytest.fixture(scope="session")
def suite():
    return build_suite(SuiteSpec(list(FAMILIES), list(PERTURBATIONS), [0, 1], 6))
