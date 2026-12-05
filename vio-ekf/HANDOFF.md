# Handoff for the build/test agent

Nothing has been built, installed or run yet. All commands run from `docker/`
(compose reads `docker/.env`). The CARLA version is set only in `docker/.env`.

## VERIFY items
| File:line | Check |
|---|---|
| `docker/Dockerfile.dev:4` | Optional: pin `ubuntu:22.04` by digest |
| `docker/Dockerfile.dev:17` | PyPI has a cp310 wheel for `carla==0.9.15`. If not: Python 3.8 (deadsnakes) or the wheel in the server image at `PythonAPI/carla/dist/`; then update `pyproject.toml:9` too |
| `docker/Dockerfile.dev:20` | `libjpeg8`, `libpng16-16`, `libtiff5` cover the carla wheel's shared libs (`import carla` without errors) |
| `docker/Dockerfile.dev:29` | User creation works for macOS IDs (501:20) and for an existing UID/GID |
| `docker/requirements.txt:11` | `evo==1.28.0` exists and resolves with the numpy/scipy/matplotlib/pandas pins |
| `docker/docker-compose.yml:33` | `./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000` is right for `carlasim/carla:0.9.15` |
| `docker/docker-compose.yml:47` | Required NVIDIA driver / Container Toolkit for Vulkan in the server image |
| `pyproject.toml:9` | `requires-python` matches the image's Python |
| `config/trajectories/town03_loop.yaml:14` | `carla.CityObjectLabel` names in 0.9.15 (`Poles`, `TrafficSigns`, `TrafficLight`) |
| `docs/dataset_format.md:25` | EuRoC/TUM-VI CSV header spellings |

Not pinned on purpose: apt package versions (Ubuntu repos drop old versions). Pin them if the build has to be reproducible byte for byte.

## Checklist (in order)
- [ ] 1. `HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose build dev` succeeds.
- [ ] 2. `docker compose run --rm dev pytest` collects all tests: all skipped, none erroring.
- [ ] 3. `docker compose run --rm dev python -c "import vio, carla, evo"` works, and
      `pip show carla` gives the same version as `CARLA_VERSION` in `docker/.env`.
- [ ] 4. `docker compose run --rm dev touch data/_probe results/_probe`: on the host
      `ls -n` shows your UID/GID. Delete the probe files afterwards.
- [ ] 5. GPU machine: `docker compose --profile gpu up -d carla-server` starts (check the logs);
      a client in `dev` (`CARLA_HOST=carla-server`, port 2000) connects, enables
      synchronous mode, spawns an RGB camera, ticks once and receives one frame.
      Turn the stubs in `tests/test_carla_connection.py` into this check.

## Open decisions
- No fallback data source; all experiments depend on CARLA recordings.

## Notes
- `src/vio/*` holds docstrings only, by design. Tests are skipped stubs.
- `PYTHONPATH=/workspace/src` is set in the image, and pytest sets `pythonpath = ["src"]`,
  so `vio` imports without `pip install -e .`. The devcontainer also runs the editable install.
