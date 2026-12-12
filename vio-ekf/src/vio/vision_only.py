"""Vision-only PnP baseline on the detected source.

Correspondences are NOT known: detections are labelled with map ids by association
(camera.associate), using this baseline's own prior. Entry point: run_vision_only_detected.

Per camera frame (sections below follow this order):
1. Prior        constant-velocity extrapolation of the last two accepted poses
2. Association  detect landmarks in the image, match them to map ids near the prior
3. PnP          3D body pose from the matched landmarks
4. Checks       reject poses a car on the road cannot have
5. Run          the loop over all frames; a failed step counts as a missed frame

`camera` dicts follow docs/dataset_format.md: K, R_BC, t_BC, width, height, max_range_m.
`cfg` is config/filter/vision_only_default.yaml.
"""

import cv2
import numpy as np

from .camera import associate, detect_landmarks, visible_landmarks
from .quaternion import lift_planar_pose, wrap_angle


# ---------------------------------------------------------------- 1. prior

def extrapolate_pose(
    t: float,
    t_last: float,
    pose_last: np.ndarray,
    t_prev: float | None,
    pose_prev: np.ndarray | None,
) -> np.ndarray:
    """Constant-velocity prior: (x, y, psi) at time t from the last two known poses.

    With only one known pose (t_prev None), or two at the same time (a PnP pose at the
    GT seed's own time), the prior is the last pose (zero velocity).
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


# ---------------------------------------------------------------- 2. association

def detect_frame(
    image: np.ndarray,
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    camera: dict,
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
        R_WB, t_WB:     guessed vehicle pose (the prior, not ground truth).
        landmark_map:   {id: (3,) position in W [m]}.
        landmark_class: {id: class}.
        camera:         see module docstring.
        gate_px:        max distance between detected and predicted pixel [px].

    Returns:
        ids: (J,) map id of each matched detection.
        uv:  (J, 2) its detected pixel [px].
    """
    c = camera
    uv_det, cls_det = detect_landmarks(image)
    ids_pred, uv_pred = visible_landmarks(
        R_WB, t_WB, landmark_map, c["K"], c["R_BC"], c["t_BC"],
        c["width"], c["height"], c["max_range_m"],
    )
    cls_pred = np.array([landmark_class[i] for i in ids_pred], dtype=str)
    ids = associate(uv_det, cls_det, ids_pred, uv_pred, cls_pred, gate_px)
    matched = ids >= 0
    return ids[matched], uv_det[matched]


# ---------------------------------------------------------------- 3. PnP

def solve_pnp(
    pts_W: np.ndarray,
    pts_px: np.ndarray,
    K: np.ndarray,
    reproj_threshold_px: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Camera pose from known 3D points and their pixels (PnP with RANSAC).

    Args:
        pts_W:  (J, 3) landmark positions in the world frame [m].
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


def estimate_body_pose(
    ids: np.ndarray,
    uv: np.ndarray,
    landmark_map: dict[int, np.ndarray],
    camera: dict,
    reproj_threshold_px: float,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Full 3D body pose (R_WB, t_WB) from ONE camera frame, or None (gap) if PnP fails.

    Pairs each pixel with its landmark's 3D position, then solve_pnp -> camera_to_body_pose.
    Kept 3D (not planarized) so the checks can look at height and tilt before trusting it.

    Args:
        ids: (J,) map ids of the matched detections (from detect_frame, so all in the map).
        uv:  (J, 2) their pixels [px]; row i belongs to ids[i].
    """
    pts_W = np.array([landmark_map[i] for i in ids]).reshape(-1, 3)
    pnp = solve_pnp(pts_W, uv, camera["K"], reproj_threshold_px)
    if pnp is None:
        return None
    return camera_to_body_pose(*pnp, camera["R_BC"], camera["t_BC"])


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


# ---------------------------------------------------------------- 4. checks

def plausible_pose(
    R_WB: np.ndarray,
    t_WB: np.ndarray,
    prior: np.ndarray,
    z_ref: float,
    max_height_change_m: float,
    max_tilt_deg: float,
    max_prior_dist_m: float,
    max_prior_heading_deg: float,
) -> bool:
    """Reject PnP poses that a car on the road cannot have.

    With few points PnP can return a mirrored or otherwise wrong pose that still has
    a small reprojection error. Accepting one corrupts the next prior, the next
    association fails, and the baseline gets lost. We know the car is on the ground
    and moves smoothly, so a pose is accepted only if:
        |z - z_ref| <= max_height_change_m       z_ref: height of the last accepted pose
        tilt <= max_tilt_deg                     tilt: angle between body z and world z
                                                 (roll and pitch together; roads slope)
        |xy - xy_prior| <= max_prior_dist_m
        |wrap(psi - psi_prior)| <= max_prior_heading_deg

    Args:
        R_WB, t_WB: (3, 3), (3,) PnP body pose (from estimate_body_pose).
        prior:      (3,) predicted (x, y, psi) for this frame (extrapolate_pose).
        z_ref:      reference body height [m].
        max_*:      thresholds, see above.
    """
    x, y, psi = planarize_pose(R_WB, t_WB)
    tilt_deg = np.degrees(np.arccos(np.clip(R_WB[2, 2], -1.0, 1.0)))
    return bool(
        abs(t_WB[2] - z_ref) <= max_height_change_m
        and tilt_deg <= max_tilt_deg
        and np.hypot(x - prior[0], y - prior[1]) <= max_prior_dist_m
        and abs(np.degrees(wrap_angle(psi - prior[2]))) <= max_prior_heading_deg
    )


# ---------------------------------------------------------------- 5. run

def run_vision_only_detected(
    t_cam: np.ndarray,
    images,
    landmark_map: dict[int, np.ndarray],
    landmark_class: dict[int, str],
    camera: dict,
    cfg: dict,
    pose0: np.ndarray,
    z0: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Vision-only trajectory on the detected source, one frame at a time (steps 1-4).

    Args:
        t_cam:          (N,) camera timestamps [s].
        images:         N RGB images (H, W, 3), in the order of t_cam.
        landmark_map, landmark_class: {id: (3,) position in W [m]}, {id: class}.
        camera:         see module docstring.
        cfg:            vision_only_default.yaml:
                        association.gate_px, gate_growth_px: pixel gate after a successful
                            frame, widened per missed frame in a row (the prior gets worse);
                        association.max_gap_frames: after this many missed frames in a row
                            the baseline is lost and stops; the remaining rows stay NaN;
                        pnp.reproj_threshold_px: see solve_pnp;
                        checks.*: see plausible_pose; max_prior_dist_m is widened by
                            prior_dist_growth_m per missed frame, like the pixel gate.
        pose0:          (3,) initial (x, y, psi) from GT at t_cam[0]: the first prior only.
        z0:             initial body height [m] from GT. Afterwards the height of the last
                        accepted PnP pose is used (lift of the prior, height check), so
                        slopes do not break the prior.

    Returns:
        t (N,) [s] and poses (N, 3) rows (x, y, psi), NaN for missed and lost frames,
        lined up with the input frames.
    """
    assoc, pnp, chk = cfg["association"], cfg["pnp"], cfg["checks"]
    t_cam = np.asarray(t_cam, dtype=float)
    poses = np.full((len(t_cam), 3), np.nan)

    # State carried between frames: the last two accepted poses (the GT seed counts as
    # the first), the height of the last one, and how many frames in a row failed.
    t_last, pose_last = t_cam[0], np.asarray(pose0, dtype=float)
    t_prev, pose_prev = None, None
    z_last = float(z0)
    missed = 0

    for k, (t, image) in enumerate(zip(t_cam, images)):
        if missed > assoc["max_gap_frames"]:
            break  # lost: the remaining rows stay NaN

        # 1. prior
        prior = extrapolate_pose(t, t_last, pose_last, t_prev, pose_prev)
        R_prior, t_prior = lift_planar_pose(prior, z_last)

        # 2. association (the gate widens while frames keep failing)
        gate = assoc["gate_px"] + assoc["gate_growth_px"] * missed
        ids, uv = detect_frame(image, R_prior, t_prior, landmark_map, landmark_class, camera, gate)

        # 3. PnP
        body = estimate_body_pose(ids, uv, landmark_map, camera, pnp["reproj_threshold_px"])

        # 4. checks
        accepted = body is not None and plausible_pose(
            *body, prior, z_last,
            max_height_change_m=chk["max_height_change_m"],
            max_tilt_deg=chk["max_tilt_deg"],
            max_prior_dist_m=chk["max_prior_dist_m"] + chk["prior_dist_growth_m"] * missed,
            max_prior_heading_deg=chk["max_prior_heading_deg"],
        )
        if not accepted:
            missed += 1
            continue

        # accept: record the pose and shift it into the prior's history
        R_WB, t_WB = body
        poses[k] = planarize_pose(R_WB, t_WB)
        z_last = float(t_WB[2])
        t_prev, pose_prev = t_last, pose_last
        t_last, pose_last = t, poses[k].copy()
        missed = 0

    return t_cam, poses
