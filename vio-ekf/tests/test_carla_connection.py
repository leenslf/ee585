"""Manual GPU-machine check (HANDOFF checklist item 5). Needs carla-server running."""
import pytest

pytestmark = [pytest.mark.carla, pytest.mark.skip(reason="needs a running CARLA server")]


def test_client_version_matches_server():
    """client.get_client_version() == client.get_server_version()."""


def test_receive_one_rgb_frame_synchronous():
    """Enable sync mode, spawn an RGB camera, tick once, receive one image."""
