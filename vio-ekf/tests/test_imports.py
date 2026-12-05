"""Smoke test: the package and every module import (they are stubs for now)."""
import importlib

import pytest

MODULES = [
    "vio", "vio.quaternion", "vio.sim_carla", "vio.sensors",
    "vio.frontend", "vio.dataset", "vio.imu_only", "vio.vision_only", "vio.ekf",
    "vio.run", "vio.metrics", "vio.plots",
]


@pytest.mark.skip(reason="TODO: enable once modules contain code")
@pytest.mark.parametrize("name", MODULES)
def test_module_imports(name):
    importlib.import_module(name)
