"""Camera: everything that produces landmark measurements for the estimators.
(The IMU model is in imu.py.)

Sections:
1. Camera model               pose + map -> visible landmarks and pixels (shared by both sources),
                              and the projection Jacobian (used by the EKF's H). State-agnostic.
2. Synthetic source (UNUSED)  camera model on the GT pose + Gaussian pixel noise   (source: synthetic)
3. Detected source            landmarks found in the CARLA RGB images (front end)  (source: detected)


Detected source:
- detection method: a pretrained object detector (e.g. YOLOv8 trained on COCO) finds candidate objects in the RGB image
- Association labels each detection with a map id: project the map from a pose
  prior (visible_landmarks), take the nearest prediction of the same class within a gate.
  Each estimator associates with its own prior and gate:
  - EKF: prior = EKF prediction at the camera time. 
        Mahalanobis gate:
        d^2 = nu^T S^-1 nu < chi^2_2 threshold,
        S = H P H^T + R. R is set from the measured detector error since detector errors are not exactly Gaussian.
        ekf.py calls detect_landmarks, then associate with S_pred.
  - vision-only (PnP): Prior = constant-velocity extrapolation of the last two PnP poses, seeded with the initial GT pose;
    the gate widens with every missed frame. See vision_only.run_vision_only_detected.

"""

import functools

import numpy as np


# ---------------------------------------------------------------- 1. camera model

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


def projection_jacobian(p_C: np.ndarray, K: np.ndarray) -> np.ndarray:
    """Jacobian of project_pinhole for ONE point: how its pixel moves when the point moves.

    Args:
        p_C: (3,) point in the camera frame (x right, y down, z forward) [m], z > 0.
        K:   (3, 3) intrinsics, as in project_pinhole.

    Returns:
        (2, 3) d(u, v) / d(x, y, z) [px/m]:
            [[fx/z,  0,    -fx x/z^2],
             [0,     fy/z, -fy y/z^2]]
        cx, cy drop out (constant offsets). Grows like 1/z: near points move more.

    State-agnostic: an estimator chains it with d p_C / d state to get its own H
    (ekf.measurement_jacobian).
    """
    x, y, z = p_C
    fx, fy = K[0, 0], K[1, 1]
    return np.array([
        [fx / z, 0.0, -fx * x / z**2],
        [0.0, fy / z, -fy * y / z**2],
    ])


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


# ---------------------------------------------------------------- 2. synthetic source
# UNUSED: the project uses the detected source (section 3). Kept in case it is needed;
# nothing in the pipeline should depend on it.

# def generate_synthetic_landmarks(
#     t_cam: np.ndarray,
#     R_WB: np.ndarray,
#     t_WB: np.ndarray,
#     landmark_map: dict[int, np.ndarray],
#     K: np.ndarray,
#     R_BC: np.ndarray,
#     t_BC: np.ndarray,
#     width: int,
#     height: int,
#     max_range_m: float,
#     sigma_px: float,
#     rng: np.random.Generator,
# ) -> list[tuple[float, np.ndarray, np.ndarray]]:
#     """Synthetic landmark measurements along a trajectory (the `synthetic` source).

#     Args:
#         t_cam:        (N,) array of camera timestamps in s, one for each camera frame, this comes from simulator. 
#         R_WB, t_WB:   (N, 3, 3), (N, 3) body poses at t_cam: full 3D GT or the planar
#                       lift (roll = pitch = 0, z = z0); the caller decides.
#         landmark_map: {id: (3,) position in W [m]}.
#         K:            (3, 3) intrinsics [px].
#         R_BC, t_BC:   (3, 3), (3,) camera pose in body (extrinsics).
#         width, height, max_range_m: visibility limits (see visible_mask).
#         sigma_px:     pixel noise std, the same on u and v [px].
#         rng:          random generator; the caller seeds it (one seed per Monte Carlo run).

#     Returns:
#         One (t, ids (K,), uv (K, 2)) per camera time, the frame format vision_only.py
#         takes. Visibility is decided on noise-free pixels, then N(0, sigma_px^2) is added
#         to u and v independently. Frames with nothing visible are kept, with K = 0.
#     """
#     frames = []
#     for t, R, p in zip(t_cam, R_WB, t_WB):
#         ids, uv = visible_landmarks(R, p, landmark_map, K, R_BC, t_BC, width, height, max_range_m)
#         # Additive Gaussian noise: uv_noisy = project_pinhole(...) + n, n ~ N(0, sigma_px^2 I2).
#         # One independent draw for u and one for v, per visible landmark, fresh every frame
#         # (zero mean, white).
#         # This matches the EKF measurement model with R = sigma_px^2 I2 per observation.
#         uv_noisy = uv + rng.normal(0.0, sigma_px, size=uv.shape)
#         frames.append((float(t), ids, uv_noisy))
#     return frames


# ---------------------------------------------------------------- 3. detected source

# COCO class -> map class (carla.CityObjectLabel names in map.csv, config/trajectories/*.yaml),
# so detections and map landmarks can be compared in associate.
COCO_TO_MAP_CLASS = {"traffic light": "TrafficLight", "stop sign": "TrafficSigns"} # can be extended with more classes

@functools.cache
def _load_detector(weights: str):
    from ultralytics import YOLO

    return YOLO(weights)

def detect_candidates(
    image: np.ndarray,
    weights: str = "yolov8n.pt",
    min_confidence: float = 0.25,
    imgsz: int = 1280,
) -> tuple[np.ndarray, np.ndarray]:
    """Candidate landmark objects in one image, from a pretrained YOLOv8 (COCO).

    Args:
        image:          (H, W, 3) RGB image, uint8.
        weights:        YOLO weights; n is fastest, s/m are more accurate.
        min_confidence: detections below this score are dropped.
        imgsz:          inference size [px]. 1280 keeps the full camera width; the
                        default 640 would halve it and lose small, distant traffic lights.

    Returns:
        boxes (D, 4) [u_min, v_min, u_max, v_max] [px] in the input image, and classes (D,)
        as map class names (COCO_TO_MAP_CLASS). COCO classes that are not landmarks
        (cars, people, ...) are dropped.
    """
    model = _load_detector(weights)
    bgr = np.ascontiguousarray(image[..., ::-1])  # ultralytics reads numpy images as BGR
    result = model.predict(
        bgr, conf=min_confidence, imgsz=imgsz, device=0, verbose=False
    )[0]
    boxes = result.boxes.xyxy.cpu().numpy().astype(float).reshape(-1, 4)
    coco_names = [result.names[int(c)] for c in result.boxes.cls.cpu().numpy()]
    keep = np.array([name in COCO_TO_MAP_CLASS for name in coco_names], dtype=bool)
    classes = np.array([COCO_TO_MAP_CLASS[n] for n, k in zip(coco_names, keep) if k], dtype=str)
    return boxes[keep], classes


# gives a fraction (fu, fv) of the box for each class. (0, 0) is the top-left corner and (1, 1) is the bottom-right
REFERENCE_POINT_IN_BOX = {
    "TrafficLight": (0.5, 0.5),
    "TrafficSigns": (0.5, 0.5),
    "Poles": (0.5, 1.0),
} # can be extended


def reference_pixels(boxes: np.ndarray, classes: np.ndarray) -> np.ndarray:
    """turns each detection's bounding box into one pixel (u, v) to use as that detection's measurement in the filter.
    The pixel it picks is where the 3D point stored in map.csv for that class should appear in the image.
    Example: a traffic light boxed at [100, 50, 120, 90] gives (100 + 0.5·20, 50 + 0.5·40) = (110, 70).

    Args:
        boxes:   (D, 4) [u_min, v_min, u_max, v_max] [px] (from detect_candidates).
        classes: (D,) map class names (keys of REFERENCE_POINT_IN_BOX).

    Returns:
        (D, 2) pixels (u, v) [px]: u = u_min + fu (u_max - u_min), v = v_min + fv (v_max - v_min)
    """
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    frac = np.array([REFERENCE_POINT_IN_BOX[c] for c in classes], dtype=float).reshape(-1, 2)
    top_left = boxes[:, :2] #  # (u_min, v_min)
    size = boxes[:, 2:] - boxes[:, :2] # (width, height)
    return top_left + frac * size


def detect_landmarks(image: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Find landmark objects in one image, without knowing which map landmark each one is.

    Example output: uv_det = [[110, 70]], cls_det = ["TrafficLight"]
    ("there is a traffic light at pixel (110, 70)", but not which one).

    Args:
        image: (H, W, 3) RGB image.

    Returns:
        uv_det:  (D, 2) one pixel per detected object [px].
        cls_det: (D,) the class of each object.
    """
    boxes, cls_det = detect_candidates(image)
    return reference_pixels(boxes, cls_det), cls_det


def associate(
    uv_det: np.ndarray,
    cls_det: np.ndarray,
    ids_pred: np.ndarray,
    uv_pred: np.ndarray,
    cls_pred: np.ndarray,
    gate: float,
    S_pred: np.ndarray | None = None,
) -> np.ndarray:
    """Label detections with map ids.

    Args:
        Detections:
            uv_det:   (D, 2) detection pixels [px] (from reference_pixels).
            cls_det:  (D,) detection classes (map class names).
        Predictions:
            ids_pred: (K,) ids of the landmarks predicted visible from the prior.
            uv_pred:  (K, 2) their predicted pixels [px] (from visible_landmarks).
            cls_pred: (K,) their classes (map.csv `class`).
        gate:     largest accepted cost that still counts as a match: [px] without S_pred, a chi^2_2 value with S_pred.
        S_pred:   None, or (K, 2, 2) innovation covariance of each predicted landmark [px^2].

    Returns:
        (D,) int: the matched landmark id per detection, -1 if unmatched.
    """
    uv_det = np.asarray(uv_det, dtype=float).reshape(-1, 2)
    uv_pred = np.asarray(uv_pred, dtype=float).reshape(-1, 2)
    ids_pred = np.asarray(ids_pred, dtype=int)

    # Start with every detection unmatched (-1)
    ids = np.full(len(uv_det), -1, dtype=int)
    if len(uv_det) == 0 or len(uv_pred) == 0:
        return ids

    # --- 1. Cost matrix: cost[d, k] = how bad it is to label detection d as landmark k ---
    # Innovation nu[d, k] = detected pixel - predicted pixel, for every (d, k) pair.
    nu = uv_det[:, None, :] - uv_pred[None, :, :]               # (D, K, 2) [px]
    if S_pred is None:
        # Vision-only: plain Euclidean pixel distance; gate is in [px].
        cost = np.linalg.norm(nu, axis=2)                        # (D, K) [px]
    else:
        # EKF: squared Mahalanobis distance d^2 = nu^T S_k^-1 nu, which weights the error by
        # landmark k's prediction uncertainty.
        S_inv = np.linalg.inv(np.asarray(S_pred, dtype=float))  # (K, 2, 2)
        cost = np.einsum("dki,kij,dkj->dk", nu, S_inv, nu)       # (D, K), unitless

    # Forbid cross-class matches (e.g. a stop sign can never be a traffic light).
    same_class = np.asarray(cls_det)[:, None] == np.asarray(cls_pred)[None, :]  # (D, K)
    cost[~same_class] = np.inf

    # --- 2. Greedy one-to-one assignment ---
    # Candidate pairs inside the gate, visited cheapest first.
    d_idx, k_idx = np.nonzero(cost < gate)
    order = np.argsort(cost[d_idx, k_idx])
    used_landmark = np.zeros(len(uv_pred), dtype=bool)
    for d, k in zip(d_idx[order], k_idx[order]):
        # Accept only if neither side is taken yet: each detection gets <= 1 landmark and
        # each landmark <= 1 detection (a duplicate box loses to the closer one -> stays -1).
        if ids[d] == -1 and not used_landmark[k]:
            ids[d] = ids_pred[k]
            used_landmark[k] = True
    return ids
