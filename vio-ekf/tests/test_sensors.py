import pytest

pytestmark = pytest.mark.skip(reason="TODO: vio.sensors not implemented")


def test_imu_noiseless_matches_gt_derivatives():
    """With zero noise and bias, integrating generated IMU reproduces GT."""


def test_imu_noise_statistics():
    """Empirical white-noise std and bias random-walk growth match config."""


def test_pinhole_projection_known_point():
    """A point on the optical axis projects to (cx, cy)."""


def test_visibility_rejects_behind_camera_and_out_of_image():
    """Points with z <= 0 or outside image bounds are not observed."""
