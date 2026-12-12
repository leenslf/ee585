"""Vision-only PnP baseline.
The PnP code takes frames (t, ids, uv) and does not care which source produced them, as
long as the ids are in the map. With the detected source, correspondences are NOT known:
detections are labelled with map ids by association (camera.associate), using this
baseline's own prior (constant-velocity extrapolation of its last two poses), see
run_vision_only_detected.
"""

import cv2
import numpy as np

from .camera import associate, detect_landmarks, visible_landmarks
from .quaternion import lift_planar_pose, wrap_angle


def associate_observations(
    ids: np.ndarray, uv: np.ndarray, landmark_map: dict[int, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """Pair each observed pixel with its landmark's 3D position (the input PnP needs).

    Args:
        ids:          (K,) landmark ids observed in this frame.
        uv:           (K, 2) their pixels [px]; row i belongs to ids[i].
        landmark_map: {id: (3,) position in W [m]}.

    Returns:
        World (J, 3) and camera (J, 2) points.
    """
    known = np.array([i in landmark_map for i in ids], dtype=bool)
    pts_W = np.array([landmark_map[i] for i in ids[known]]).reshape(-1, 3)
    return pts_W, uv[known]


def solve_pnp(
    pts_W: np.ndarray,
    pts_px: np.ndarray,
    K: np.ndarray,
    reproj_threshold_px: float = 3.0,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Camera pose from known 3D points and their pixels (PnP with RANSAC).

    Args:
        pts_W:  (J, 3) landmark positions in the world frame [m] (from associate_observations).
        pts_px: (J, 2) where they were seen [px].
        K:      (3, 3) camera intrinsics [px].
        reproj_threshold_px: RANSAC inlier threshold: a point counts as an inlier if,
                under a candidate pose, it reprojects within this many pixels of its
                measurement. ~3 sigma_px; larger accepts more outliers.

    Returns:
        (R_CW, t_CW): (3, 3), (3,) mapping world points into the camera frame,
        p_C = R_CW p_W + t_CW. This is NOT the camera's pose in the world; that is the inverse (done in camera_to_body_pose).
        None if J < 4 (PnP needs at least 4 points), RANSAC fails, or fewer than 4 inliers remain: the frame is a gap.
    """
    if len(pts_W) < 4:
        return None
    # success bool, W-> C rotation vector, W-> C translation vector, inlier indices, 
    found, rotvec_CW, t_CW, inlier_idx = cv2.solvePnPRansac(
        pts_W.astype(np.float64),
        pts_px.astype(np.float64),
        K.astype(np.float64),
        None,
        reprojectionError=reproj_threshold_px,
        flags=cv2.SOLVEPNP_ITERATIVE,
    )
    if not found or inlier_idx is None or len(inlier_idx) < 4:
        return None
    R_CW, _jacobian = cv2.Rodrigues(rotvec_CW)  # axis-angle (3, 1) -> rotation matrix (3, 3)
    return R_CW, t_CW.ravel()                   # (3, 1) column -> (3,)


def camera_to_body_pose(
    R_CW: np.ndarray, t_CW: np.ndarray, R_BC: np.ndarray, t_BC: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Vehicle (body) pose in the world from the PnP result.
        R_CW, t_CW  ──invert──►  R_WC, t_WC  ──remove the mount──►  R_WB, t_WB
    (world → camera)         (camera in world)                 (car in world)
    """
    R_WC = R_CW.T
    t_WC = -R_WC @ t_CW
    R_WB = R_WC @ R_BC.T
    t_WB = t_WC - R_WB @ t_BC
    return R_WB, t_WB


def planarize_pose(R_WB: np.ndarray, t_WB: np.ndarray) -> tuple[float, float, float]:
    """Reduce a 3D body pose to the planar filter states (x, y, psi).

    Args:
        R_WB: (3, 3) body orientation in world (from camera_to_body_pose).
        t_WB: (3,) body position in world [m].

    Returns:
        x, y [m]: the position on the ground plane (z is dropped).
        psi [rad]: heading, from the world x-axis, counter-clockwise, in [-pi, pi].
    """
    psi = np.arctan2(R_WB[1, 0], R_WB[0, 0])
    return float(t_WB[0]), float(t_WB[1]), float(psi)


def estimate_frame(
    ids: np.ndarray,
    uv: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
) -> tuple[float, float, float] | None:
    """Planar vehicle pose (x, y, psi) from ONE camera frame, or None (gap) if PnP fails.

    associate_observations -> solve_pnp -> camera_to_body_pose -> planarize_pose.
    """
    pts_W, pts_px = associate_observations(ids, uv, landmark_map)
    pnp = solve_pnp(pts_W, pts_px, K)
    if pnp is None:
        return None
    R_CW, t_CW = pnp
    R_WB, t_WB = camera_to_body_pose(R_CW, t_CW, R_BC, t_BC)
    return planarize_pose(R_WB, t_WB)


def run_vision_only(
    frames: list[tuple[float, np.ndarray, np.ndarray]],
    landmark_map: dict[int, np.ndarray],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Vision-only trajectory: estimate_frame on every camera frame.

    Args:
        frames: [(t [s], ids (K,), uv (K, 2)), ...], one per camera frame
        landmark_map, K, R_BC, t_BC: as in estimate_frame.

    Returns:
        t (N,) [s] and poses (N, 3) with rows (x, y, psi). A gap frame keeps its
        time and gets a NaN row, so the output lines up with the input frames.
    """
    t = np.array([frame[0] for frame in frames], dtype=float)
    poses = np.full((len(frames), 3), np.nan)
    for k, (_, ids, uv) in enumerate(frames):
        pose = estimate_frame(ids, uv, landmark_map, K, R_BC, t_BC)
        if pose is not None:
            poses[k] = pose
    return t, poses


def extrapolate_pose(
    t: float,
    t_last: float,
    pose_last: np.ndarray,
    t_prev: float | None,
    pose_prev: np.ndarray | None,
) -> np.ndarray:
    """Constant-velocity prior: (x, y, psi) at time t from the last two known poses.

    With only one known pose (t_prev None), the prior is that pose (zero velocity).
    The heading difference is wrapped so a step across +-pi is not read as a full turn.
    """
    if t_prev is None or t_last <= t_prev:
        return pose_last.copy()
    dt = t_last - t_prev
    rate = (pose_last - pose_prev) / dt
    rate[2] = wrap_angle(pose_last[2] - pose_prev[2]) / dt
    pred = pose_last + rate * (t - t_last)
    pred[2] = wrap_angle(pred[2])
    return pred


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
) -> tuple[np.ndarray, np.ndarray]:
    """Find landmark objects in one image AND work out which map landmark each one is.

    Steps:
        1. detect_landmarks:  "traffic light at (110, 70)"
        2. visible_landmarks: from the guessed pose, "#17 should appear at (108, 72)"
        3. associate:         closest same-class prediction within gate_px -> "it is #17"
    Detections that match nothing are dropped.

    Args:
        image:          (H, W, 3) RGB image.
        R_WB, t_WB:     guessed vehicle pose (not ground truth).
        landmark_map:   {id: (3,) position in W [m]}.
        landmark_class: {id: class}.
        K, R_BC, t_BC, width, height, max_range_m: camera, see camera.visible_landmarks.
        gate_px:        max distance between detected and predicted pixel [px].

    Returns:
        ids: (J,) map id of each matched detection.
        uv:  (J, 2) its detected pixel [px].
    """
    uv_det, cls_det = detect_landmarks(image)
    ids_pred, uv_pred = visible_landmarks(
        R_WB, t_WB, landmark_map, K, R_BC, t_BC, width, height, max_range_m
    )
    cls_pred = np.array([landmark_class[i] for i in ids_pred], dtype=str)
    ids = associate(uv_det, cls_det, ids_pred, uv_pred, cls_pred, gate_px)
    matched = ids >= 0
    return ids[matched], uv_det[matched]


def run_vision_only_detected(
    t_cam: np.ndarray,
    images,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    K: np.ndarray,
    R_BC: np.ndarray,
    t_BC: np.ndarray,
    width: int,
    height: int,
    max_range_m: float,
    pose0: np.ndarray,
    z0: float,
    gate_px: float,
    gate_growth_px: float,
    max_gap_frames: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Vision-only trajectory on the detected source, one frame at a time.

    Per frame: extrapolate prior -> detect_frame (detect + associate with a pixel gate)
    -> estimate_frame (PnP).

    Args:
        t_cam:          (N,) camera timestamps [s].
        images:         N RGB images (H, W, 3), in the order of t_cam.
        landmark_map, landmark_class: {id: (3,) position in W [m]}, {id: class}.
        K, R_BC, t_BC, width, height, max_range_m: as in camera.visible_landmarks.
        pose0:          (3,) initial (x, y, psi) from GT at t_cam[0]: the first prior only.
        z0:             body height [m] used to lift planar priors to 3D.
        gate_px:        association gate [px] after a successful frame.
        gate_growth_px: added to the gate for every missed frame in a row, because the
                        prior gets worse the longer there is no fix.
        max_gap_frames: after this many missed frames in a row the baseline is lost and
                        stops; the remaining rows stay NaN.

    Returns:
        t (N,) [s] and poses (N, 3) rows (x, y, psi), NaN for missed and lost frames,
        lined up with the input frames like run_vision_only.
    """
    t_cam = np.asarray(t_cam, dtype=float)
    poses = np.full((len(t_cam), 3), np.nan)

    # last two known poses; the GT seed counts as the first one
    t_last, pose_last = t_cam[0], np.asarray(pose0, dtype=float)
    t_prev, pose_prev = None, None
    missed = 0

    for k, (t, image) in enumerate(zip(t_cam, images)):
        if missed > max_gap_frames:
            break  # lost
        prior = extrapolate_pose(t, t_last, pose_last, t_prev, pose_prev)
        R_WB, t_WB = lift_planar_pose(prior, z0)
        gate = gate_px + gate_growth_px * missed
        ids, uv = detect_frame(
            image, R_WB, t_WB, landmark_map, landmark_class,
            K, R_BC, t_BC, width, height, max_range_m, gate,
        )
        pose = estimate_frame(ids, uv, landmark_map, K, R_BC, t_BC)
        if pose is None:
            missed += 1
            continue
        poses[k] = pose
        if t > t_last:  # a PnP pose at the seed's own time replaces the seed
            t_prev, pose_prev = t_last, pose_last
        t_last, pose_last = t, np.array(pose)
        missed = 0

    return t_cam, poses


# For plots only (PnP sees pose, not velocity): central differences of (x, y, psi) from
# run_vision_only -> (N, 3) rows (vx, vy, w); vx, vy rotated into the body frame by psi,
# w from the wrapped heading difference. NaN at both ends and next to gaps.
def finite_difference_velocity(t: np.ndarray, poses: np.ndarray) -> np.ndarray: ...
# implement later? idk???