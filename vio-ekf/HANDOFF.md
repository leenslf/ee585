# Handoff for the build/test agent

All commands run from `docker/` (compose reads `docker/.env`).
The CARLA version is set only in `docker/.env`.

## VERIFY items
| File:line | Check |
|---|---|
| `docker/Dockerfile.dev:4` | Optional: pin `ubuntu:22.04` by digest |
| `docker/Dockerfile.dev:29` | User creation works for macOS IDs (501:20) and for an existing UID/GID (1000:1000 works) |
| `docker/docker-compose.yml:33` | `./CarlaUE4.sh -RenderOffScreen -nosound -carla-rpc-port=2000` is right for `carlasim/carla:0.9.15` |
| `docker/docker-compose.yml:47` | Required NVIDIA driver / Container Toolkit for Vulkan in the server image |
| `config/trajectories/town03_loop.yaml:14` | `carla.CityObjectLabel` names in 0.9.15 (`Poles`, `TrafficSigns`, `TrafficLight`) |
| `docs/dataset_format.md:25` | EuRoC/TUM-VI CSV header spellings |

Not pinned on purpose: apt package versions (Ubuntu repos drop old versions). Pin them if the build has to be reproducible byte for byte.

## Checklist
- [ ] GPU machine: `docker compose --profile gpu up -d carla-server` starts (check the logs);
      a client in `dev` (`CARLA_HOST=carla-server`, port 2000) connects, enables
      synchronous mode, spawns an RGB camera, ticks once and receives one frame.
      Needs at least 8 GB of video memory and at least 40 GB of free disk:
      `carlasim/carla:0.9.15` is 8.9 GB compressed and about 16–20 GB unpacked.

## Open decisions
- No fallback data source; all experiments depend on CARLA recordings.
- Where to run CARLA: the dev laptop's GPU (2 GB) is too small, so a lab or server GPU is needed.

## Notes
- `src/vio/*` holds docstrings only, by design.
- `PYTHONPATH=/workspace/src` is set in the image, so `vio` imports without `pip install -e .`. The devcontainer also runs the editable install.
