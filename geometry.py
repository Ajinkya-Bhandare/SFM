"""Camera geometry: intrinsics, triangulation, PnP and incremental pose recovery."""
import cv2
import numpy as np

from fund_mat import sampson_distance


def get_pair_points(i, j, kd_dict, match_dict):
    """Pixel coordinates (N,2) of the matches between image i and image j."""
    (kp_i, _), (kp_j, _) = kd_dict[(i, j)]
    matches = match_dict[(i, j)]
    pts_i = np.float64([kp_i[m.queryIdx].pt for m in matches])
    pts_j = np.float64([kp_j[m.trainIdx].pt for m in matches])
    return pts_i, pts_j


# Intrinsics: NOT provided with the datasets, so this is an assumption.
# Principal point at the image center, focal length ~ 1.2 * longer image side.
# Replace with calibrated values if you have them.
def make_K(image, f_scale=1.2):
    h, w = image.shape[:2]
    f = f_scale * max(h, w)
    return np.array([[f, 0, w / 2.0],
                     [0, f, h / 2.0],
                     [0, 0, 1.0]])


def _projection_matrix(R, t):
    return np.hstack((R, np.asarray(t, dtype=np.float64).reshape(3, 1)))


def _camera_center(pose):
    """Camera center in world coordinates for x_cam = R @ X_world + t."""
    R, t = pose
    return -R.T @ t


def _depths(X, pose):
    R, t = pose
    return (X @ R.T + t.reshape(1, 3))[:, 2]


def _reprojection_errors(K, pose, X, uv):
    """Pixel reprojection error of world points X (N,3) against observations uv (N,2)."""
    R, t = pose
    Xc = X @ R.T + t.reshape(1, 3)
    with np.errstate(divide="ignore", invalid="ignore"):
        proj = (Xc @ K.T)
        proj = proj[:, :2] / proj[:, 2:3]
    err = np.linalg.norm(proj - uv, axis=1)
    err[Xc[:, 2] <= 0] = np.inf
    return err

import numpy as np


def triangulate_points_np(proj_matr1, proj_matr2, proj_points1, proj_points2):
  """
    NumPy equivalent of cv2.triangulatePoints using DLT and SVD.
    
    Args:
        proj_matr1: 3x4 projection matrix for camera 1
        proj_matr2: 3x4 projection matrix for camera 2
        proj_points1: 2xN array of 2D points in image 1
        proj_points2: 2xN array of 2D points in image 2
        
    Returns:
        4xN array of homogeneous 3D coordinates (X, Y, Z, W)
    """
  num_points = proj_points1.shape[1]

  # Extract x and y coordinates for all points
  x1, y1 = proj_points1[0], proj_points1[1]
  x2, y2 = proj_points2[0], proj_points2[1]

  # Build a vectorized (N, 4, 4) design matrix A for all point correspondences
  A = np.empty((num_points, 4, 4), dtype=np.float64)
  A[:, 0] = x1[:, None] * proj_matr1[2] - proj_matr1[0]
  A[:, 1] = y1[:, None] * proj_matr1[2] - proj_matr1[1]
  A[:, 2] = x2[:, None] * proj_matr2[2] - proj_matr2[0]
  A[:, 3] = y2[:, None] * proj_matr2[2] - proj_matr2[1]

  # Compute batched SVD across all N matrices simultaneously
  _, _, vh = np.linalg.svd(A)

  # The homogeneous 3D point is the last row of V^T (smallest singular value)
  points_4d = vh[:, -1, :].T

  return points_4d


def _triangulate_pair(K, pose_a, pose_b, uv_a, uv_b, max_error, min_angle_deg):
    """Triangulate matched pixels from two world-to-camera poses.

    Returns (X (N,3), valid (N,) bool). A point is valid if it has positive depth in
    both cameras, reprojects within `max_error` pixels in both, and has enough parallax.
    """
    P_a, P_b = K @ _projection_matrix(*pose_a), K @ _projection_matrix(*pose_b)
    # X_h = cv2.triangulatePoints(P_a, P_b, uv_a.T, uv_b.T).T
    X_h = triangulate_points_np(P_a, P_b, uv_a.T, uv_b.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        X = X_h[:, :3] / X_h[:, 3:4]
    valid = np.all(np.isfinite(X), axis=1)
    X = np.where(valid[:, None], X, 0.0)

    # print(f"Triangulated {len(X)} points; {valid.sum()} are finite.")
    valid &= _reprojection_errors(K, pose_a, X, uv_a) < max_error
    # print(f"Points remaining after reprojection error check: {valid.sum()}.")
    valid &= _reprojection_errors(K, pose_b, X, uv_b) < max_error
    # print(f"Points remaining after reprojection error check for second camera: {valid.sum()}.")
    
    ray_a, ray_b = X - _camera_center(pose_a), X - _camera_center(pose_b)
    cos = np.sum(ray_a * ray_b, axis=1) / (
        np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1) + 1e-12
    )
    valid &= np.degrees(np.arccos(np.clip(cos, -1, 1))) >= min_angle_deg
    # print(f"Points remaining after triangulation angle check: {valid.sum()}.")
    return X, valid


def _solve_pnp(K, X, uv, reprojection_error):
    """World-to-camera pose from 3D-2D correspondences; returns (pose, inlier_idx)."""
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        X, uv, K, None,
        iterationsCount=2000,
        reprojectionError=float(reprojection_error),
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None or len(inliers) < 4:
        raise RuntimeError("PnP did not produce a valid consensus pose.")
    inliers = inliers[:, 0]
    # Refine on inliers only
    rvec, tvec = cv2.solvePnPRefineLM(X[inliers], uv[inliers], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    pose = (R, tvec.reshape(3))
    if np.count_nonzero(_depths(X[inliers], pose) > 0) < 4:
        raise RuntimeError("PnP pose failed the cheirality check.")
    return pose, inliers


def recover_global_poses(
    graph,
    K,
    landmarks,
    root=0,
    scale=1.0,
    reprojection_error=4.0,
    min_pnp_points=6,
    min_triangulation_angle_deg=1.0,
):
    """
    Incrementally recover global camera poses and sparse 3D points.

    Inputs (the structures already used in this notebook):
      graph     : nx.DiGraph whose nodes are image indices. Each edge (i, j) has
                  attributes R, t, weight with x_j = R @ x_i + t (both directions are
                  stored, so no inversion is needed).
      K         : (3, 3) intrinsics.
      landmarks : list[Landmark]; landmark.id is the track id and
                  landmark.keypoints[img_id] = (x, y) pixel coordinates.

    Returns a dict:
      "poses"     : {img_id: (R, t)} world-to-camera, x_cam = R @ X_world + t. The root
                    camera is the world origin; the root->second-camera baseline has
                    length `scale` (the unavoidable monocular scale choice).
      "points"    : {landmark_id: (3,) array} triangulated landmarks.
      "unposed"   : camera ids that could not be registered.
    """
    K = np.asarray(K, dtype=np.float64).reshape(3, 3)

    # camera -> {landmark_id: pixel (2,)}
    obs = {}
    for lm in landmarks:
        for img_id, xy in lm.keypoints.items():
            obs.setdefault(img_id, {})[lm.id] = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]

    if root not in graph:
        raise KeyError(f"root camera {root!r} is not a node of the graph.")

    poses = {root: (np.eye(3), np.zeros(3))}
    points = {}

    def triangulate_new(a, b):
        """Triangulate landmarks seen by posed cameras a and b that have no 3D point yet."""
        ids = [i for i in obs[a].keys() & obs[b].keys() if i not in points]
        if not ids:
            return 0
        uv_a = np.array([obs[a][i] for i in ids])
        uv_b = np.array([obs[b][i] for i in ids])
        X, valid = _triangulate_pair(
            K, poses[a], poses[b], uv_a, uv_b, reprojection_error, min_triangulation_angle_deg
        )
        for i, x, ok in zip(ids, X, valid):
            if ok:
                points[i] = x
        return int(valid.sum())

    # ---- Initialization: root + the neighbour with the most shared landmarks ----
    neighbours = sorted(
        (n for n in graph.successors(root) if n in obs and root in obs),
        key=lambda n: len(obs[root].keys() & obs[n].keys()),
        reverse=True,
    )
    initialized = False
    for dst in neighbours:
        edge = graph[root][dst]
        R = np.asarray(edge["R"], dtype=np.float64).reshape(3, 3)
        t = np.asarray(edge["t"], dtype=np.float64).reshape(3)
        norm = np.linalg.norm(t)
        if norm < 1e-12:
            # print(f"Skipping neighbour {dst}: translation vector is too small (norm={norm}).")
            continue
        poses[dst] = (R, t * (float(scale) / norm))
        pnp_points = triangulate_new(root, dst)
        if pnp_points >= min_pnp_points:
            initialized = True
            break
        # else:
            # print(f"Skipping neighbour {dst}: triangulated {pnp_points} points, less than {min_pnp_points}.")
        del poses[dst]
        points.clear()

    if not initialized:
        raise RuntimeError(
            f"Could not initialize: no neighbour of camera {root!r} yields at least "
            f"{min_pnp_points} triangulated landmarks."
        )

    # ---- Incremental registration via PnP ----
    failed = set()
    while True:
        best, best_ids = None, []
        for cam in obs:
            if cam in poses or cam in failed or cam not in graph:
                continue
            ids = [i for i in obs[cam] if i in points]
            if len(ids) > len(best_ids):
                best, best_ids = cam, ids
        if best is None or len(best_ids) < min_pnp_points:
            break

        X = np.array([points[i] for i in best_ids])
        uv = np.array([obs[best][i] for i in best_ids])
        try:
            pose, _ = _solve_pnp(K, X, uv, reprojection_error)
        except (RuntimeError, cv2.error):
            failed.add(best)
            continue
        poses[best] = pose
        for other in list(poses):
            if other != best:
                triangulate_new(other, best)

    unposed = sorted(c for c in graph.nodes if c not in poses)
    if unposed:
        print(f"Warning: could not register cameras {unposed}")
    print(f"Registered {len(poses)}/{graph.number_of_nodes()} cameras, triangulated {len(points)} landmarks.")
    return {"poses": poses, "points": points, "unposed": unposed}


def epipolar_error_px(F, pts1, pts2):
    return np.sqrt(sampson_distance(F, pts1, pts2))


def rot_angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
