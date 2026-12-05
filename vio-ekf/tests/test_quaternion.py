import pytest

pytestmark = pytest.mark.skip(reason="TODO: vio.quaternion not implemented")


def test_skew_matches_cross_product():
    """skew(a) @ b == cross(a, b) for random a, b."""


def test_exp_log_roundtrip():
    """Log(Exp(theta)) == theta for |theta| < pi."""


def test_quat_matrix_roundtrip_and_hamilton_order():
    """R(q1 * q2) == R(q1) @ R(q2); [w, x, y, z] ordering."""


def test_scipy_conversion_order():
    """Our [w,x,y,z] <-> scipy [x,y,z,w] conversion is correct."""


def test_carla_frame_conversion():
    """CARLA left-handed pose -> our right-handed frame (docs/conventions.md)."""
