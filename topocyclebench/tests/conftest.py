from pathlib import Path

import matplotlib
import pytest

from topocycle.io import load_complex

matplotlib.use("Agg")

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture
def one_cycle():
    return load_complex(FIXTURES / "one_cycle.yaml")


@pytest.fixture
def filled_triangle():
    return load_complex(FIXTURES / "filled_triangle.yaml")


@pytest.fixture
def two_cycles():
    return load_complex(FIXTURES / "two_cycles.yaml")


@pytest.fixture
def quadruped_k4():
    return load_complex(FIXTURES / "quadruped_k4.yaml")
