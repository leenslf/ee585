"""CARLA recording: world setup, landmark selection, synchronous recording.

Per tick (200 Hz): GT pose/velocity and the CARLA IMU (clean, converted to body frame);
every cam_stride ticks: one RGB image.
"""

import math
import queue
import threading
from pathlib import Path

import carla
import cv2
import numpy as np
import yaml

from .imu import carla_to_body
from .quaternion import carla_rpy_deg_to_quat, rpy_deg_to_rot

# Body (x fwd, y left, z up) <- Optical Camera (x right, y down, z fwd)
R_B_OPT = np.array([
    [0.0,  0.0, 1.0],
    [-1.0, 0.0, 0.0],
    [0.0, -1.0, 0.0],
], dtype=np.float64)


def _extract_landmarks(world: carla.World, lm_cfg: dict) -> list[tuple[int, float, float, float, str]]:
    """Extract environment objects in our right-handed frame, prioritizing YOLO-detectable classes."""
    cfg_classes = lm_cfg.get("classes", ["TrafficLight", "TrafficSigns", "Poles"])
    priority = [c for c in ("TrafficLight", "TrafficSigns") if c in cfg_classes]
    rest = [c for c in cfg_classes if c not in priority]
    classes = priority + rest

    max_count = int(lm_cfg.get("max_count", 500))
    min_spacing = float(lm_cfg.get("min_spacing_m", 2.0))

    raw = []
    for cls_name in classes:
        label = getattr(carla.CityObjectLabel, cls_name, None)
        if label is None:
            print(f"[warn] Unknown CityObjectLabel: {cls_name}")
            continue
        for obj in world.get_environment_objects(label):
            loc = obj.bounding_box.location if hasattr(obj, "bounding_box") else obj.transform.location
            pt = np.array([loc.x, -loc.y, loc.z], dtype=np.float64)
            raw.append((int(obj.id) & 0x7FFFFFFF, pt, cls_name))

    kept_pts: list[np.ndarray] = []
    used_ids: set[int] = set()
    rows: list[tuple[int, float, float, float, str]] = []
    for obj_id, pt, cls_name in raw:
        if len(rows) >= max_count:
            break
        if any(np.linalg.norm(pt - prev) < min_spacing for prev in kept_pts):
            continue
        while obj_id in used_ids:
            obj_id += 1
        used_ids.add(obj_id)
        kept_pts.append(pt)
        rows.append((obj_id, float(pt[0]), float(pt[1]), float(pt[2]), cls_name))
    return rows


def record_sequence(
    traj_path: str | Path,
    sensors_path: str | Path,
    out_dir: str | Path,
    host: str = "localhost",
    port: int = 2000,
    duration_override_s: float | None = None,
) -> None:
    traj_cfg = yaml.safe_load(Path(traj_path).read_text())
    sens_cfg = yaml.safe_load(Path(sensors_path).read_text())

    mav0 = Path(out_dir) / "mav0"
    cam_data_dir = mav0 / "cam0" / "data"
    gt_dir = mav0 / "state_groundtruth_estimate0"
    lm_dir = mav0 / "landmarks0"
    imu_dir = mav0 / "imu0"
    for d in (cam_data_dir, gt_dir, lm_dir, imu_dir):
        d.mkdir(parents=True, exist_ok=True)

    client = carla.Client(host, port)
    client.set_timeout(20.0)
    world = client.get_world()

    target_town = traj_cfg["town"]
    if target_town not in world.get_map().name:
        print(f"Loading town {target_town}...")
        world = client.load_world(target_town)

    leftover = [a.id for a in world.get_actors().filter("vehicle.*")]
    if leftover:
        client.apply_batch_sync([carla.command.DestroyActor(aid) for aid in leftover], True)

    if "weather" in traj_cfg and hasattr(carla.WeatherParameters, traj_cfg["weather"]):
        world.set_weather(getattr(carla.WeatherParameters, traj_cfg["weather"]))

    original_settings = world.get_settings()
    dt = float(traj_cfg["sim_step_s"])
    duration_s = float(duration_override_s or traj_cfg["duration_s"])
    total_steps = int(round(duration_s / dt))

    cam_cfg = sens_cfg["camera"]
    cam_rate = float(cam_cfg["rate_hz"])
    cam_stride = max(1, int(round((1.0 / dt) / cam_rate)))
    width = int(cam_cfg["width"])
    height = int(cam_cfg["height"])
    fov_deg = float(cam_cfg["fov_deg"])

    settings = world.get_settings()
    settings.synchronous_mode = True
    settings.fixed_delta_seconds = dt
    world.apply_settings(settings)

    tm = client.get_trafficmanager(8000)
    tm.set_synchronous_mode(True)
    tm.set_random_device_seed(int(traj_cfg.get("seed", 0)))

    vehicle = None
    cam_sensor = None
    imu_sensor = None

    try:
        # 1. Extract & save landmarks
        lm_rows = _extract_landmarks(world, traj_cfg.get("landmarks", {}))
        with (lm_dir / "map.csv").open("w") as f:
            f.write("#id,x,y,z,class\n")
            for row in lm_rows:
                f.write(f"{row[0]},{row[1]:.6f},{row[2]:.6f},{row[3]:.6f},{row[4]}\n")
        print(f"Saved {len(lm_rows)} landmarks -> {lm_dir / 'map.csv'}", flush=True)

        # 2. Write cam0/sensor.yaml
        fu = width / (2.0 * math.tan(math.radians(fov_deg) / 2.0))
        fv = fu
        cu, cv = width / 2.0, height / 2.0
        t_BC = np.array(cam_cfg["T_BC"]["translation"], dtype=np.float64)
        R_BC = rpy_deg_to_rot(cam_cfg["T_BC"].get("rpy_deg", [0.0, 0.0, 0.0])) @ R_B_OPT
        T_BS = np.eye(4, dtype=np.float64)
        T_BS[:3, :3] = R_BC
        T_BS[:3, 3] = t_BC

        sensor_yaml = {
            "sensor_type": "camera",
            "rate_hz": cam_rate,
            "resolution": [width, height],
            "camera_model": "pinhole",
            "intrinsics": [float(fu), float(fv), float(cu), float(cv)],
            "distortion_model": "radtan",
            "distortion_coefficients": [0.0, 0.0, 0.0, 0.0],
            "T_BS": {
                "cols": 4,
                "rows": 4,
                "data": [float(v) for v in T_BS.reshape(-1)],
            },
        }
        (mav0 / "cam0" / "sensor.yaml").write_text(yaml.safe_dump(sensor_yaml, sort_keys=False))

        # 3. Spawn ego vehicle
        bp_lib = world.get_blueprint_library()
        ego_cfg = traj_cfg["ego"]
        veh_bp = bp_lib.filter(ego_cfg["blueprint"])[0]
        spawn_pts = world.get_map().get_spawn_points()
        spawn_tf = spawn_pts[int(ego_cfg.get("spawn_point_index", 0))]
        vehicle = world.spawn_actor(veh_bp, spawn_tf)
        vehicle.set_autopilot(True, tm.get_port())
        speed_diff_pct = float(ego_cfg.get("speed_diff_pct", 50.0))
        tm.vehicle_percentage_speed_difference(vehicle, speed_diff_pct)
        tm.ignore_lights_percentage(vehicle, 100.0)

        # 4. Attach RGB camera (do NOT set sensor_tick; avoids CARLA C++ tick segfault at 200 Hz)
        cam_bp = bp_lib.find("sensor.camera.rgb")
        cam_bp.set_attribute("image_size_x", str(width))
        cam_bp.set_attribute("image_size_y", str(height))
        cam_bp.set_attribute("fov", str(fov_deg))
        rpy_mount = cam_cfg["T_BC"].get("rpy_deg", [0.0, 0.0, 0.0])
        cam_tf_carla = carla.Transform(
            carla.Location(x=float(t_BC[0]), y=float(-t_BC[1]), z=float(t_BC[2])),
            carla.Rotation(
                roll=float(-rpy_mount[0]),
                pitch=float(rpy_mount[1]),
                yaw=float(-rpy_mount[2]),
            ),
        )
        cam_sensor = world.spawn_actor(cam_bp, cam_tf_carla, attach_to=vehicle)
        cam_queue: queue.Queue = queue.Queue()
        cam_sensor.listen(cam_queue.put)

        # 4b. Attach IMU at the vehicle origin (IMU frame == body frame, same point as GT).
        # Recorded clean: noise is added per run in vio/imu.add_imu_noise. Default
        # sensor_tick (0) -> one sample every world tick (200 Hz).
        imu_bp = bp_lib.find("sensor.other.imu")
        for attr in (
            "noise_accel_stddev_x", "noise_accel_stddev_y", "noise_accel_stddev_z",
            "noise_gyro_stddev_x", "noise_gyro_stddev_y", "noise_gyro_stddev_z",
            "noise_gyro_bias_x", "noise_gyro_bias_y", "noise_gyro_bias_z",
        ):
            if imu_bp.has_attribute(attr):
                imu_bp.set_attribute(attr, "0.0")
        imu_sensor = world.spawn_actor(imu_bp, carla.Transform(), attach_to=vehicle)
        imu_queue: queue.Queue = queue.Queue()
        imu_sensor.listen(imu_queue.put)

        imu_rate = 1.0 / dt
        imu_yaml = {
            "sensor_type": "imu",
            "comment": "CARLA sensor.other.imu, recorded without noise, converted to body frame "
                       "(x fwd, y left, z up). Noise is added per run (vio/imu.add_imu_noise).",
            "rate_hz": float(imu_rate),
            "T_BS": {"cols": 4, "rows": 4, "data": [float(v) for v in np.eye(4).reshape(-1)]},
        }
        (imu_dir / "sensor.yaml").write_text(yaml.safe_dump(imu_yaml, sort_keys=False))

        # Background PNG writer so disk I/O doesn't stall CARLA ticks
        save_queue: queue.Queue = queue.Queue()

        def _writer_loop() -> None:
            while True:
                item = save_queue.get()
                if item is None:
                    save_queue.task_done()
                    break
                out_path, raw_bytes = item
                # CARLA raw_data is BGRA; cv2.imwrite expects BGR directly
                bgra = np.frombuffer(raw_bytes, dtype=np.uint8).reshape((height, width, 4))
                cv2.imwrite(str(out_path), bgra[:, :, :3], [cv2.IMWRITE_PNG_COMPRESSION, 1])
                save_queue.task_done()

        writer_thread = threading.Thread(target=_writer_loop, daemon=True)
        writer_thread.start()

        spectator = world.get_spectator()

        # 5. Synchronous recording loop
        gt_f = (gt_dir / "data.csv").open("w")
        cam_f = (mav0 / "cam0" / "data.csv").open("w")
        gt_f.write("#timestamp,p_RS_R_x,p_RS_R_y,p_RS_R_z,q_RS_w,q_RS_x,q_RS_y,q_RS_z,v_RS_R_x,v_RS_R_y,v_RS_R_z\n")
        cam_f.write("#timestamp [ns],filename\n")
        imu_f = (imu_dir / "data.csv").open("w")
        imu_f.write(
            "#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
            "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n"
        )

        dt_ns = int(round(dt * 1e9))
        print(
            f"Recording {duration_s:.1f}s ({total_steps} steps @ {1.0/dt:.0f} Hz, "
            f"camera every {cam_stride} steps)...",
            flush=True,
        )

        for step in range(total_steps):
            frame = world.tick()
            t_ns = step * dt_ns

            while True:
                img = cam_queue.get(timeout=5.0)
                if img.frame == frame:
                    break

            while True:
                imu_meas = imu_queue.get(timeout=5.0)
                if imu_meas.frame == frame:
                    break
            g, a = imu_meas.gyroscope, imu_meas.accelerometer
            gyro_b, accel_b = carla_to_body([g.x, g.y, g.z], [a.x, a.y, a.z])
            imu_f.write(
                f"{t_ns},{gyro_b[0]:.9f},{gyro_b[1]:.9f},{gyro_b[2]:.9f},"
                f"{accel_b[0]:.9f},{accel_b[1]:.9f},{accel_b[2]:.9f}\n"
            )

            tf = vehicle.get_transform()
            vel = vehicle.get_velocity()
            q_wb = carla_rpy_deg_to_quat(tf.rotation.roll, tf.rotation.pitch, tf.rotation.yaw)
            gt_f.write(
                f"{t_ns},{tf.location.x:.6f},{-tf.location.y:.6f},{tf.location.z:.6f},"
                f"{q_wb[0]:.8f},{q_wb[1]:.8f},{q_wb[2]:.8f},{q_wb[3]:.8f},"
                f"{vel.x:.6f},{-vel.y:.6f},{vel.z:.6f}\n"
            )

            if step % cam_stride == 0:
                chase_loc = tf.transform(carla.Location(x=-6.0, z=3.0))
                chase_rot = carla.Rotation(pitch=-12.0, yaw=tf.rotation.yaw, roll=0.0)
                spectator.set_transform(carla.Transform(chase_loc, chase_rot))

                fname = f"{t_ns}.png"
                save_queue.put((cam_data_dir / fname, bytes(img.raw_data)))
                cam_f.write(f"{t_ns},{fname}\n")

            if step % int(round(2.0 / dt)) == 0:
                print(f"  t={step * dt:5.1f}s / {duration_s:.1f}s", flush=True)

        save_queue.put(None)
        writer_thread.join()

        gt_f.close()
        cam_f.close()
        imu_f.close()
        print(f"Recording complete -> {mav0}", flush=True)

    finally:
        try:
            actors_to_destroy = [a for a in (imu_sensor, cam_sensor, vehicle) if a is not None]
            if actors_to_destroy:
                client.apply_batch_sync([carla.command.DestroyActor(a.id) for a in actors_to_destroy], True)
        except Exception:
            pass
        try:
            tm.set_synchronous_mode(False)
            world.apply_settings(original_settings)
        except Exception:
            pass
        cam_sensor = None
        imu_sensor = None
        vehicle = None