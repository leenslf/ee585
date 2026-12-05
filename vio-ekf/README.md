# vio-ekf

EKF on a planar vehicle model with 4 states: position `x, y` (m, world frame), heading
`ψ` (rad, from the world x-axis) and forward speed `v` (m/s). IMU forward acceleration
and yaw rate drive the prediction; camera observations of known 3D landmarks drive the
update (see `docs/state_definition.md`). All trajectories come from CARLA, recorded once per
trajectory. There is no other data source. IMU and landmark measurements are generated
offline from the CARLA ground truth.

## GPU machine (CARLA recording)
Recording data **requires** the GPU machine running `carla-server`
(NVIDIA driver + NVIDIA Container Toolkit).
```bash
cd docker
docker compose --profile gpu up -d carla-server
docker compose run --rm dev python scripts/record_carla.py \
    --trajectory config/trajectories/town03_loop.yaml \
    --sensors config/sensors/carla_rig.yaml --out data/carla/town03_loop
docker compose --profile gpu down
```
The CARLA version is set once in `docker/.env` (`CARLA_VERSION`) and used for both the
server image and the client wheel. Share finished recordings (`data/carla/<sequence>/`)
with the team.

## Laptop (no GPU, dev only)
Cannot record. Can work on code and tests, and process recordings shared with it
(copy them to `data/carla/`).
```bash
cd docker
HOST_UID=$(id -u) HOST_GID=$(id -g) docker compose build dev
docker compose run --rm dev pytest
docker compose run --rm dev python scripts/generate_dataset.py --config config/experiments/mc_synthetic.yaml
docker compose run --rm dev python scripts/run_benchmark.py --config config/experiments/mc_synthetic.yaml
docker compose run --rm -p 8888:8888 dev jupyter lab --ip 0.0.0.0 --no-browser
```
Or open the repo in VS Code and choose **Reopen in Container** (`.devcontainer/`).

## Folders
| Path | Contents |
|---|---|
| `docker/`, `.devcontainer/` | environment |
| `docs/` | conventions, state, metrics, dataset format, plan, derivations, notes |
| `config/` | `sensors/`, `trajectories/`, `filter/`, `experiments/` |
| `src/vio/` | the package (CARLA recording, sensor models, filter, I/O, metrics) |
| `scripts/` | thin CLIs over `src/vio` |
| `tests/` | pytest |
| `data/` | CARLA recordings in ASL layout (not in git), see `docs/dataset_format.md` |
| `results/` | run outputs (not in git) |
| `reports/` | interim, final, presentation |

## Rule: every run saves its config
Each run writes to `results/<experiment>/<run-id>/` and **must** include a copy of the
fully resolved config (`config.yaml`) used to produce it, so any result can be reproduced.
