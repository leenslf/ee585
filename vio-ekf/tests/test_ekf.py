import pytest

pytestmark = pytest.mark.skip(reason="TODO: vio.ekf not implemented")


def test_jacobian_F_matches_numerical():
    """Error-state transition Jacobian vs finite differences."""


def test_measurement_jacobian_H_matches_numerical():
    """Pixel Jacobian w.r.t. the 15-dim error state vs finite differences."""


def test_covariance_stays_symmetric_positive_definite():
    """P symmetric PD after many predict/update cycles (Joseph form)."""


def test_injection_and_reset():
    """x (+) dx then reset leaves dx = 0 and quaternion unit-norm."""


def test_mahalanobis_gating_rejects_outlier():
    """A gross pixel outlier is rejected by the chi^2 gate."""
