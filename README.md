# vio-ekf

EKF on a planar vehicle model with 6 states: position `x, y` (m, world frame), heading
`ψ` (rad, from the world x-axis), body-frame velocity `vx, vy` (m/s, forward and lateral)
and yaw rate `ω` (rad/s). The IMU (body x/y acceleration, yaw rate) and camera observations
of known 3D landmarks feed the filter (see `docs/state_definition.md`). All trajectories come from CARLA, recorded once per
trajectory. There is no other data source. IMU and landmark measurements are generated
offline from the CARLA ground truth.

## Setup
Everything runs in Docker, so you don't install Python packages or CARLA yourself.
`vio-ekf/docker/docker-compose.yml` defines two **services**. A service is one container
(an isolated, ready-made environment) plus its settings: which folders it can see and
which ports it opens. Docker Compose starts the services and lets them talk to each other.

| Service | What it is | Who uses it, and when |
|---|---|---|
| `dev` | Python with all project packages and the CARLA client | Everyone, for all code, experiments and notebooks |
| `carla-server` | The CARLA simulator | Only to record new data, on a machine with an NVIDIA GPU (8 GB or more) |

### Daily work: `dev`
1. Install Docker and the VS Code **Dev Containers** extension.
2. Open the `vio-ekf/` folder in VS Code and run **Dev Containers: Reopen in Container**
   (`Ctrl+Shift+P`). The first time takes a few minutes.
3. Work as usual. The VS Code terminal runs inside the container:
   ```bash
   python scripts/generate_dataset.py --config config/experiments/mc_synthetic.yaml
   python scripts/run_benchmark.py --config config/experiments/mc_synthetic.yaml
   ```

Your files stay on your machine; the container only sees them. Put recordings you get
from the team in `vio-ekf/data/carla/`. If `docker/requirements.txt` changes, run
**Dev Containers: Rebuild Container**.

### Recording data: `carla-server`
Only needed when a new trajectory is recorded (a few times in the whole project).
On the GPU machine:
1. Start the simulator from a normal terminal (not inside the container):
   ```bash
   cd vio-ekf/docker && docker compose --profile gpu up -d carla-server
   ```
2. Record from the VS Code terminal, inside `dev`:
   ```bash
   python scripts/record_carla.py \
       --trajectory config/trajectories/town03_loop.yaml \
       --sensors config/sensors/carla_rig.yaml --out data/carla/town03_loop
   ```
3. Stop the simulator: `docker compose stop carla-server` (from `vio-ekf/docker`).
4. Share the new `data/carla/<sequence>/` folder with the team.

## Folders
| Path | Contents |
|---|---|
| `docker/`, `.devcontainer/` | environment |
| `docs/` | conventions, state, metrics, dataset format, plan, derivations, notes |
| `config/` | `sensors/`, `trajectories/`, `filter/`, `experiments/` |
| `src/vio/` | the package (CARLA recording, sensor models, filter, I/O, metrics) |
| `scripts/` | thin CLIs over `src/vio` |
| `data/` | CARLA recordings in ASL layout (not in git), see `docs/dataset_format.md` |
| `results/` | run outputs (not in git) |
| `reports/` | interim, final, presentation |

## Rule: every run saves its config
Each run writes to `results/<experiment>/<run-id>/` and **must** include a copy of the
fully resolved config (`config.yaml`) used to produce it, so any result can be reproduced.
