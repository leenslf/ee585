import pytest

pytestmark = pytest.mark.skip(reason="TODO: vio.metrics not implemented")


def test_nees_of_consistent_gaussian_is_dof():
    """Mean NEES of samples drawn from N(0, P) is close to the state dimension."""


def test_ate_zero_for_identical_trajectories():
    """ATE via evo is 0 when the estimate equals GT."""
