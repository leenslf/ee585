"""Vision-only PnP baseline.
All code here is agnostic to the source that produced the data (as long as all landmark ids are known andpresent in the map). 
For our problem we are solving EKF with known correspondences. (maybe relax that assumption to make this project more challenging later.)
"""

import cv2
import numpy as np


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
                (e.g. from sensors.generate_synthetic_landmarks).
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


# For plots only (PnP sees pose, not velocity): central differences of (x, y, psi) from
# run_vision_only -> (N, 3) rows (vx, vy, w); vx, vy rotated into the body frame by psi,
# w from the wrapped heading difference. NaN at both ends and next to gaps.
def finite_difference_velocity(t: np.ndarray, poses: np.ndarray) -> np.ndarray: ...
# implement later? idk???