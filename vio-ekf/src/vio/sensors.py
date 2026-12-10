"""Sensor models: everything that produces measurements for the estimators.

Sections:
1. IMU             generated offline from ground truth
2. Camera model    pose + map -> visible landmarks and pixels (shared by both sources)
3. Synthetic source  camera model on the GT pose + Gaussian pixel noise   (source: synthetic)
4. Detected source   landmarks found in the CARLA RGB images (front end)  (source: detected)
5. Evaluation      detected vs noise-free projection
Both landmark sources return the same frames [(t, ids, uv), ...] that vision_only.py
and ekf.py take, so the estimators never know which source ran.

IMU (generated offline from ground truth):
- true specific force a_m = R^T (a_world - g) and angular rate w_m from GT
  (finite differences or spline derivatives; TODO: check which is accurate enough at GT rate)
- additive white noise (sigma_a, sigma_w) only, no bias (docs/state_definition.md);
  continuous-time densities discretised with the IMU rate: sigma = density / sqrt(dt)
- all 6 axes are written; the filter uses a_x, a_y and w_z

Detected source, open design choices:
- detection method (colour/shape heuristics, template matching, or a detector):
  only detect_candidates changes when this is decided
- pose prior for association: GT + error, previous PnP pose, or the EKF prediction
  (front end inside the filter loop); detect_frame takes it as a plain parameter
- validation against instance segmentation and depth (evaluation only, never filter input)
"""

from collections.abc import Iterable

import numpy as np

GRAVITY_W = np.array([0.0, 0.0, -9.81])  # docs/conventions.md


# ---------------------------------------------------------------- 1. IMU

def angular_rate_from_gt(t: np.ndarray, q_WB: np.ndarray) -> np.ndarray: ...


def specific_force_from_gt(t: np.ndarray, v_W: np.ndarray, q_WB: np.ndarray) -> np.ndarray: ...


def generate_imu(
    t: np.ndarray,
    q_WB: np.ndarray,
    v_W: np.ndarray,
    gyro_noise_density: float,
    accel_noise_density: float,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]: ...


# ---------------------------------------------------------------- 2. camera model

def world_to_camera(
    pts_W: np.ndarray,
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
) -> np.ndarray:
    """Express world points in the camera (optical) frame, for ONE vehicle pose.

    Args:
        pts_W: (M, 3) landmark positions in the world frame W.
        R_WB:  (3, 3) body orientation: rotates body vectors into world, v_W = R_WB v_B.
        t_WB:  (3,) body (IMU) origin in world coordinates [m].
               (R_WB, t_WB) is the vehicle pose: GT, or the planar lift of (x, y, psi).
        R_BC:  (3, 3) camera orientation in body: v_B = R_BC v_C. Includes the fixed
               optical-axis permutation, so it is not identity for a forward camera.
        t_BC:  (3,) camera centre in body coordinates [m] (rig: [1.5, 0, 1.6]).
               
               (R_BC, t_BC) is the extrinsic calibration, constant over the sequence.

    Returns:
        (M, 3) the same points in the camera frame C (x right, y down, z forward) [m].
        z is the depth along the optical axis; z <= 0 means behind the camera.

    T_WB and T_BC map body -> world and camera -> body, so both are applied inverted:
        p_B = R_WB^T (p_W - t_WB)      world -> body
        p_C = R_BC^T (p_B - t_BC)      body  -> camera
    Points are rows, and for a row vector p: (R^T p)^T = p^T R, hence `@ R` below.
    """
    pts_B = (pts_W - t_WB) @ R_WB
    return (pts_B - t_BC) @ R_BC


def project_pinhole(pts_C: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Project camera-frame points to pixels with the pinhole model.

    Args:
        pts_C: (M, 3) points in the camera frame (x right, y down, z forward) [m]
        K:     (3, 3) intrinsics [[fx, 0, cx], [0, fy, cy], [0, 0, 1]] [px].

    Returns:
        (M, 2) pixel coordinates (u, v): u to the right, v down, origin top-left [px].
        NaN for points with z <= 0 (behind the camera), which have no valid pixel.

        u = fx * x/z + cx
        v = fy * y/z + cy
    """
    z = pts_C[:, 2:3]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = (pts_C @ K.T)[:, :2] / z
    uv[z[:, 0] <= 0] = np.nan
    return uv


def visible_mask(
    pts_C: np.ndarray, uv: np.ndarray, width: int, height: int, max_range_m: float
) -> np.ndarray:
    """Which landmarks the camera can see.

    Args:
        pts_C:       (M, 3) points in the camera frame [m] (from world_to_camera).
        uv:          (M, 2) their pixels [px] (from project_pinhole; NaN if behind).
                     uv[:, 0] is the u column (horizontal) and uv[:, 1] is v (vertical)
        width:       image width [px] (rig: 1280).
        height:      image height [px] (rig: 720).
        max_range_m: farthest distance at which a landmark counts as seen [m] (rig: 60).

    Returns:
        (M,) bool, True where the point is in front of the camera, within range
        (straight-line distance from the camera centre) and inside the image.
        No occlusion check (no depth recorded): landmarks behind buildings count as visible.
    """
    in_front = pts_C[:, 2] > 0 # pts_C[:, 2] is the z column
    in_range = np.linalg.norm(pts_C, axis=1) <= max_range_m # computes the length of each row, √(x² + y² + z²), check it against a threshold
    in_image = (uv[:, 0] >= 0) & (uv[:, 0] < width) & (uv[:, 1] >= 0) & (uv[:, 1] < height)
    return in_front & in_range & in_image


def visible_landmarks(
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
    width: int,
    height: int,
    max_range_m: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Which landmarks the camera sees from ONE pose, and their exact (noise-free) pixels.

    Args:
        R_WB, t_WB:   (3, 3), (3,) body pose.
        landmark_map: {id: (3,) position in W [m]}.
        K, R_BC, t_BC, width, height, max_range_m: as in world_to_camera,
                      project_pinhole and visible_mask.

    Returns:
        ids (K,), uv (K, 2): the visible landmarks and where they project.
        Used by the synthetic source (adds noise) and the detected source (predicts
        where to look, for association).
    """
    # What is a landmark? Dictionary of id -> 3D position in world frame. The ids are unique integers, the positions are 3D coordinates in meters.
    ids = np.array(list(landmark_map.keys()))
    pts_W = np.array(list(landmark_map.values())).reshape(-1, 3)
    pts_C = world_to_camera(pts_W, R_WB, t_WB, R_BC, t_BC)
    # world_to_camera -> project_pinhole is *nonlinear* in the pose
    uv = project_pinhole(pts_C, K)
    seen = visible_mask(pts_C, uv, width, height, max_range_m)
    return ids[seen], uv[seen]


# ---------------------------------------------------------------- 3. synthetic source

def generate_synthetic_landmarks(
    t_cam: np.ndarray,
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
    width: int,
    height: int,
    max_range_m: float,
    sigma_px: float,
    rng: np.random.Generator,
) -> list[tuple[float, np.ndarray, np.ndarray]]:
    """Synthetic landmark measurements along a trajectory (the `synthetic` source).

    Args:
        t_cam:        (N,) array of camera timestamps in s, one for each camera frame, this comes from simulator. 
        R_WB, t_WB:   (N, 3, 3), (N, 3) body poses at t_cam: full 3D GT or the planar
                      lift (roll = pitch = 0, z = z0); the caller decides.
        landmark_map: {id: (3,) position in W [m]}.
        K:            (3, 3) intrinsics [px].
        R_BC, t_BC:   (3, 3), (3,) camera pose in body (extrinsics).
        width, height, max_range_m: visibility limits (see visible_mask).
        sigma_px:     pixel noise std, the same on u and v [px].
        rng:          random generator; the caller seeds it (one seed per Monte Carlo run).

    Returns:
        One (t, ids (K,), uv (K, 2)) per camera time, the frame format vision_only.py
        takes. Visibility is decided on noise-free pixels, then N(0, sigma_px^2) is added
        to u and v independently. Frames with nothing visible are kept, with K = 0.
    """
    frames = []
    for t, R, p in zip(t_cam, R_WB, t_WB):
        ids, uv = visible_landmarks(R, p, landmark_map, K, R_BC, t_BC, width, height, max_range_m)
        # Additive Gaussian noise: uv_noisy = project_pinhole(...) + n, n ~ N(0, sigma_px^2 I2).
        # One independent draw for u and one for v, per visible landmark, fresh every frame
        # (zero mean, white).
        # This matches the EKF measurement model with R = sigma_px^2 I2 per observation.
        uv_noisy = uv + rng.normal(0.0, sigma_px, size=uv.shape)
        frames.append((float(t), ids, uv_noisy))
    return frames


# ---------------------------------------------------------------- 4. detected source 

# Candidate objects in one image. The detection method is the open design choice;
# only this function changes when it is decided.
# image (H, W, 3) RGB -> boxes (D, 4) [u_min, v_min, u_max, v_max], classes (D,).
def detect_candidates(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]: ...


# One pixel per detection: the point that matches what map.csv stores
# (e.g. bottom-centre of the box for a pole base). -> uv (D, 2).
def reference_pixels(boxes: np.ndarray, classes: np.ndarray) -> np.ndarray: ...


# Match detections to map ids: nearest predicted pixel (visible_landmarks) of the same
# class within gate_px, each landmark used at most once. -> ids (D,), -1 if unmatched.
def associate(
    uv_det: np.ndarray,
    cls_det: np.ndarray,
    ids_pred: np.ndarray,
    uv_pred: np.ndarray,
    cls_pred: np.ndarray,
    gate_px: float,
) -> np.ndarray: ...


# One frame: detect_candidates -> reference_pixels -> visible_landmarks (from the pose
# prior R_WB, t_WB) -> associate; unmatched detections dropped. -> ids (J,), uv (J, 2).
def detect_frame(
    image: np.ndarray,
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
    width: int,
    height: int,
    max_range_m: float,
    gate_px: float,
) -> tuple[np.ndarray, np.ndarray]: ...


# Detected landmark measurements along a trajectory (the `detected` source): detect_frame
# per image. Same arguments and output as generate_synthetic_landmarks, with images and
# pose priors instead of GT poses and noise.
def generate_detected_landmarks(
    t_cam: np.ndarray,
    images: Iterable[np.ndarray],
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
    width: int,
    height: int,
    max_range_m: float,
    gate_px: float,
) -> list[tuple[float, np.ndarray, np.ndarray]]: ...


# ---------------------------------------------------------------- 5. evaluation

# Detected frames vs the noise-free projection from the GT pose (generate_synthetic_landmarks
# with sigma_px = 0): pixel errors of correct matches, wrong-id, missed and extra counts.
def compare_to_projection(
    detected: list[tuple[float, np.ndarray, np.ndarray]],
    reference: list[tuple[float, np.ndarray, np.ndarray]],
) -> dict[str, np.ndarray]: ...
