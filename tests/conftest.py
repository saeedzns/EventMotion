import numpy as np
import pytest

from eventmotion.datasets.synthetic import make_sequence
from eventmotion.optical_flow.frontend import FrontendConfig, run_frontend


@pytest.fixture(scope="session")
def seq():
    """Small synthetic 6-DoF sequence shared by integration tests."""
    return make_sequence("rich", duration=5.0, seed=3, small=True)


@pytest.fixture(scope="session")
def vis(seq):
    return run_frontend(seq.events, seq.camera, FrontendConfig(radius=2), 0.02, 4.9, keep_flow=True)


@pytest.fixture
def rng():
    return np.random.default_rng(0)
