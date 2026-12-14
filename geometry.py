"""Camera geometry: intrinsics, triangulation, PnP and incremental pose recovery."""
import logging

import cv2
import numpy as np

from fund_mat import sampson_distance

log = logging.getLogger("sfm.poses")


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


def _K_of(K, cam):
    """K may be one (3, 3) matrix for every camera or a {cam: (3, 3)} dict."""
    return K[cam] if isinstance(K, dict) else K


def _triangulate_pair(K, pose_a, pose_b, uv_a, uv_b, max_error, min_angle_deg, K_b=None):
    """Triangulate matched pixels from two world-to-camera poses.

    K is camera a's intrinsics; K_b is camera b's (defaults to K).
    Returns (X (N,3), valid (N,) bool). A point is valid if it has positive depth in
    both cameras, reprojects within `max_error` pixels in both, and has enough parallax.
    """
    K_b = K if K_b is None else K_b
    P_a, P_b = K @ _projection_matrix(*pose_a), K_b @ _projection_matrix(*pose_b)
    # X_h = cv2.triangulatePoints(P_a, P_b, uv_a.T, uv_b.T).T
    X_h = triangulate_points_np(P_a, P_b, uv_a.T, uv_b.T).T
    with np.errstate(divide="ignore", invalid="ignore"):
        X = X_h[:, :3] / X_h[:, 3:4]
    valid = np.all(np.isfinite(X), axis=1)
    X = np.where(valid[:, None], X, 0.0)

    # print(f"Triangulated {len(X)} points; {valid.sum()} are finite.")
    valid &= _reprojection_errors(K, pose_a, X, uv_a) < max_error
    # print(f"Points remaining after reprojection error check: {valid.sum()}.")
    valid &= _reprojection_errors(K_b, pose_b, X, uv_b) < max_error
    # print(f"Points remaining after reprojection error check for second camera: {valid.sum()}.")
    
    ray_a, ray_b = X - _camera_center(pose_a), X - _camera_center(pose_b)
    cos = np.sum(ray_a * ray_b, axis=1) / (
        np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1) + 1e-12
    )
    valid &= np.degrees(np.arccos(np.clip(cos, -1, 1))) >= min_angle_deg
    # print(f"Points remaining after triangulation angle check: {valid.sum()}.")
    return X, valid


def _solve_pnp(K, X, uv, reprojection_error, min_inliers=6, min_inlier_ratio=0.0):
    """World-to-camera pose from 3D-2D correspondences; returns (pose, inlier_idx)."""
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        X, uv, K, None,
        iterationsCount=2000,
        reprojectionError=float(reprojection_error),
        confidence=0.999,
        flags=cv2.SOLVEPNP_EPNP,
    )
    if not ok or inliers is None:
        raise RuntimeError(f"PnP RANSAC found no consensus ({len(X)} correspondences).")
    if len(inliers) < max(4, min_inliers):
        raise RuntimeError(f"PnP RANSAC kept only {len(inliers)}/{len(X)} inliers (< {max(4, min_inliers)}).")
    if len(inliers) < min_inlier_ratio * len(X):
        raise RuntimeError(f"PnP RANSAC inlier ratio too low: {len(inliers)}/{len(X)} "
                           f"({100.0 * len(inliers) / len(X):.0f}% < {100.0 * min_inlier_ratio:.0f}%).")
    inliers = inliers[:, 0]
    # Refine on inliers only
    rvec, tvec = cv2.solvePnPRefineLM(X[inliers], uv[inliers], K, None, rvec, tvec)
    R, _ = cv2.Rodrigues(rvec)
    pose = (R, tvec.reshape(3))
    n_front = np.count_nonzero(_depths(X[inliers], pose) > 0)
    if n_front < max(4, min_inliers):
        raise RuntimeError(f"PnP pose failed the cheirality check ({n_front}/{len(inliers)} inliers in front).")
    return pose, inliers


def _triangulation_angles_deg(pose_a, pose_b, X):
    ray_a, ray_b = X - _camera_center(pose_a), X - _camera_center(pose_b)
    cos = np.sum(ray_a * ray_b, axis=1) / (
        np.linalg.norm(ray_a, axis=1) * np.linalg.norm(ray_b, axis=1) + 1e-12
    )
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def _edge_pose(graph, a, b, scale):
    """Pose of b relative to a (a = identity) from the view-graph edge, baseline = scale."""
    edge = graph[a][b]
    R = np.asarray(edge["R"], dtype=np.float64).reshape(3, 3)
    t = np.asarray(edge["t"], dtype=np.float64).reshape(3)
    norm = np.linalg.norm(t)
    if norm < 1e-12:
        return None
    return R, t * (float(scale) / norm)


def select_seed_pair(
    graph,
    K,
    obs,
    candidates=30,
    min_angle_deg=3.0,
    min_points=50,
    reprojection_error=4.0,
    min_triangulation_angle_deg=1.0,
    root=None,
):
    """Choose the two-view seed for incremental SfM.

    Candidates are the view-graph edges with the most shared tracks (only edges touching
    `root` if it is given). Each is triangulated from its relative pose, and the pair with
    the most valid points whose median triangulation angle is at least `min_angle_deg`
    wins. A wide angle means a real baseline, so depth is well constrained. If no candidate
    has a wide enough angle, the one with the most valid points is used and a warning is
    logged.

    Returns (a, b, pose_b, ids, X, valid) with pose_a = identity.
    """
    edges = set()
    for a, b in graph.edges():
        if a == b or a not in obs or b not in obs:
            continue
        if root is not None and root not in (a, b):
            continue
        edges.add((min(a, b), max(a, b)))
    if not edges:
        raise RuntimeError("No view-graph edge is available to seed the reconstruction.")

    shared = {e: len(obs[e[0]].keys() & obs[e[1]].keys()) for e in edges}
    ranked = sorted(edges, key=lambda e: shared[e], reverse=True)[:candidates]
    log.info("Seed selection: scoring %d of %d candidate pairs (min median angle %.1f deg, min points %d)",
             len(ranked), len(edges), min_angle_deg, min_points)

    best, fallback = None, None
    for a, b in ranked:
        pose_b = _edge_pose(graph, a, b, 1.0)
        if pose_b is None:
            log.debug("  seed (%d, %d): zero translation, skipped", a, b)
            continue
        ids = list(obs[a].keys() & obs[b].keys())
        uv_a = np.array([obs[a][i] for i in ids])
        uv_b = np.array([obs[b][i] for i in ids])
        pose_a = (np.eye(3), np.zeros(3))
        X, valid = _triangulate_pair(_K_of(K, a), pose_a, pose_b, uv_a, uv_b, reprojection_error,
                                     min_triangulation_angle_deg, K_b=_K_of(K, b))
        n_valid = int(valid.sum())
        med_angle = float(np.median(_triangulation_angles_deg(pose_a, pose_b, X[valid]))) if n_valid else 0.0
        accepted = n_valid >= min_points and med_angle >= min_angle_deg
        log.info("  seed (%2d, %2d): shared tracks %4d, valid points %4d, median angle %5.2f deg%s",
                 a, b, shared[(a, b)], n_valid, med_angle, "" if accepted else "  (rejected)")
        entry = (n_valid, (a, b, pose_b, ids, X, valid), med_angle)
        if accepted and (best is None or n_valid > best[0]):
            best = entry
        if fallback is None or n_valid > fallback[0]:
            fallback = entry

    if best is None:
        if fallback is None or fallback[0] < 2:
            raise RuntimeError("No candidate seed pair triangulates any valid points.")
        log.warning("No seed pair passed the angle/point thresholds; using (%d, %d) with %d points, "
                    "median angle %.2f deg.", fallback[1][0], fallback[1][1], fallback[0], fallback[2])
        best = fallback
    a, b = best[1][:2]
    log.info("Seed pair: (%d, %d) with %d triangulated points, median angle %.2f deg", a, b, best[0], best[2])
    return best[1]


class _PointSet(dict):
    """{landmark_id: (3,) point} that keeps n_vis[cam] = number of cam's landmarks with a point.

    Registration needs "how many 3D points does every unposed camera see" each round;
    keeping the count up to date on insert/delete avoids rescanning every observation.
    """

    def __init__(self, lm_obs):
        super().__init__()
        self.lm_obs = lm_obs
        self.n_vis = {}

    def __setitem__(self, k, v):
        if k not in self:
            for cam in self.lm_obs.get(k, ()):
                self.n_vis[cam] = self.n_vis.get(cam, 0) + 1
        super().__setitem__(k, v)

    def __delitem__(self, k):
        super().__delitem__(k)
        for cam in self.lm_obs.get(k, ()):
            self.n_vis[cam] -= 1

    def update(self, other=(), **kw):
        for k, v in dict(other, **kw).items():
            self[k] = v


def recover_global_poses(
    graph,
    K,
    landmarks,
    root=None,
    seed_pair=None,
    scale=1.0,
    reprojection_error=4.0,
    min_pnp_points=6,
    min_triangulation_angle_deg=1.0,
    min_pnp_inlier_ratio=0.1,
    seed_candidates=30,
    seed_min_angle_deg=3.0,
    seed_min_points=50,
    max_retries=3,
    retry_min_new_points=10,
    local_ba=False,
    local_ba_window=8,
    local_ba_iterations=20,
    global_ba_every=0,
    global_ba_growth=None,
    global_ba_final=False,
    global_ba_iterations=50,
    ba_huber=1.345,
    camera_of=None,
    K_sigmas=None,
    refine_K_in_global_ba=False,
):
    """
    Incrementally recover global camera poses and sparse 3D points.

    Inputs:
      graph     : nx.DiGraph whose nodes are image indices. Each edge (i, j) has
                  attributes R, t, weight with x_j = R @ x_i + t (both directions are
                  stored, so no inversion is needed).
      K         : (3, 3) intrinsics shared by all cameras, or {img_id: (3, 3)} per camera.
      landmarks : list[Landmark]; landmark.id is the track id and
                  landmark.keypoints[img_id] = (x, y) pixel coordinates.

    Seeding:
      seed_pair : (a, b) to force the seed pair. Otherwise it is chosen by
                  `select_seed_pair` (restricted to edges touching `root` if given).

    Registration:
      Each round registers the unposed camera that sees the most triangulated points
      (PnP + RANSAC, at least `min_pnp_inlier_ratio` of the 2D-3D matches must be
      inliers; with contaminated tracks a handful of random inliers is not a pose).
      A camera that fails is retried later, at most `max_retries`
      times, and only once it sees at least `retry_min_new_points` more 3D points
      than at its last attempt.

    Optional bundle adjustment (GTSAM, see incremental_ba.py):
      local_ba        : after each registration, optimize the new camera, its
                        `local_ba_window` best-connected posed neighbours and their points.
      global_ba_every : run a full BA every N registrations (0 = never).
      global_ba_growth: instead, run a full BA whenever the model has grown by this factor
                        since the last one (e.g. 1.2, as COLMAP does). Far fewer global BAs
                        for large scenes; overrides global_ba_every when set.
      global_ba_final : run a full BA once at the end.
      refine_K_in_global_ba : also refine K (one per group in camera_of {img: group}, prior
                        std K_sigmas {group: [fx, fy, skew, cx, cy]}) in the global BAs.
      After any BA, points whose reprojection error is too large are dropped. After a
      global BA, missing points are re-triangulated.

    Returns a dict:
      "poses"   : {img_id: (R, t)} world-to-camera, x_cam = R @ X_world + t. The seed
                  camera a is the world origin; the a->b baseline has length `scale`.
      "points"  : {landmark_id: (3,) array} triangulated landmarks.
      "K"       : {img_id: (3, 3)} intrinsics at the end (refined if refine_K_in_global_ba).
      "unposed" : camera ids that could not be registered.
      "seed"    : (a, b) the seed pair; a is the gauge (identity) camera.
      "history" : list of per-registration dicts for debugging.
    """
    ba_enabled = local_ba or global_ba_every > 0 or bool(global_ba_growth) or global_ba_final
    if ba_enabled:
        from incremental_ba import bundle_adjust  # GTSAM only needed when BA is on

    # camera -> {landmark_id: pixel (2,)} and landmark -> [cameras]
    obs, lm_obs = {}, {}
    for lm in landmarks:
        for img_id, xy in lm.keypoints.items():
            obs.setdefault(img_id, {})[lm.id] = np.asarray(xy, dtype=np.float64).reshape(-1)[:2]
            lm_obs.setdefault(lm.id, []).append(img_id)

    cams_all = set(obs) | set(graph.nodes)
    if isinstance(K, dict):
        Kmap = {c: np.asarray(K[c], dtype=np.float64).reshape(3, 3) for c in cams_all}
    else:
        K0 = np.asarray(K, dtype=np.float64).reshape(3, 3)
        Kmap = {c: K0 for c in cams_all}
    if camera_of is None:   # one group per distinct K
        keys = {}
        camera_of = {c: keys.setdefault(Kmap[c].round(6).tobytes(), len(keys)) for c in sorted(cams_all)}
    refine_K = bool(refine_K_in_global_ba) and ba_enabled

    if root is not None and root not in graph:
        raise KeyError(f"root camera {root!r} is not a node of the graph.")

    log.info("Pose recovery: %d cameras, %d landmarks, reproj limit %.1f px, min PnP points %d, "
             "min tri angle %.1f deg, min PnP inlier ratio %.2f, retries %d, local BA %s, global BA %s, "
             "final global BA %s, refine K in global BA %s",
             graph.number_of_nodes(), len(landmarks), reprojection_error, min_pnp_points,
             min_triangulation_angle_deg, min_pnp_inlier_ratio, max_retries, local_ba,
             f"at x{global_ba_growth} growth" if global_ba_growth else (f"every {global_ba_every}" if global_ba_every else "off"),
             global_ba_final, refine_K)

    poses = {}
    points = _PointSet(lm_obs)
    history = []

    def triangulate_new(a, b, ids=None):
        """Triangulate landmarks seen by posed cameras a and b that have no 3D point yet."""
        if ids is None:
            ids = [i for i in obs[a].keys() & obs[b].keys() if i not in points]
        else:
            ids = [i for i in ids if i not in points]
        if not ids:
            return 0
        uv_a = np.array([obs[a][i] for i in ids])
        uv_b = np.array([obs[b][i] for i in ids])
        X, valid = _triangulate_pair(
            Kmap[a], poses[a], poses[b], uv_a, uv_b, reprojection_error, min_triangulation_angle_deg, K_b=Kmap[b]
        )
        for i, x, ok in zip(ids, X, valid):
            if ok:
                points[i] = x
        return int(valid.sum())

    def triangulate_with_posed(cam):
        """Triangulate cam's point-less landmarks against every posed camera that shares them,
        most shared first (only cameras that actually co-observe them are visited)."""
        shared = {}
        for i in obs[cam]:
            if i in points:
                continue
            for c in lm_obs[i]:
                if c != cam and c in poses:
                    shared.setdefault(c, []).append(i)
        n = 0
        for c in sorted(shared, key=lambda c: len(shared[c]), reverse=True):
            n += triangulate_new(c, cam, shared[c])
        return n

    def triangulate_all_missing():
        """Try every posed pair that co-observes landmarks which still have no 3D point."""
        pair_ids = {}
        for i, cams in lm_obs.items():
            if i in points:
                continue
            posed = [c for c in cams if c in poses]
            for ia in range(len(posed)):
                for ib in range(ia + 1, len(posed)):
                    a, b = sorted((posed[ia], posed[ib]))
                    pair_ids.setdefault((a, b), []).append(i)
        before = len(points)
        for (a, b) in sorted(pair_ids, key=lambda p: len(pair_ids[p]), reverse=True):
            triangulate_new(a, b, pair_ids[(a, b)])
        return len(points) - before

    def reproj_stats():
        """Median / 90th-percentile reprojection error (px) and % of observations over the limit."""
        errs = []
        for cam, pose in poses.items():
            ids = [i for i in obs.get(cam, {}) if i in points]
            if ids:
                errs.append(_reprojection_errors(
                    Kmap[cam], pose, np.array([points[i] for i in ids]), np.array([obs[cam][i] for i in ids])))
        if not errs:
            return "n/a"
        e = np.concatenate(errs)
        over = 100.0 * np.mean(~(e < reprojection_error))  # inf (behind camera) counts as over
        e = e[np.isfinite(e)]
        return f"median {np.median(e):.2f} / p90 {np.percentile(e, 90):.2f} px, {over:.1f}% obs over limit"

    def filter_points(ids=None):
        """Drop points with fewer than two posed observations within the reprojection limit."""
        ids = list(points) if ids is None else [i for i in ids if i in points]
        per_cam = {}
        for i in ids:
            for cam in lm_obs[i]:
                if cam in poses:
                    per_cam.setdefault(cam, []).append(i)
        good = dict.fromkeys(ids, 0)
        for cam, lms in per_cam.items():
            e = _reprojection_errors(Kmap[cam], poses[cam], np.array([points[i] for i in lms]),
                                     np.array([obs[cam][i] for i in lms]))
            for i, ok in zip(lms, e < reprojection_error):
                if ok:
                    good[i] += 1
        removed = 0
        for i, g in good.items():
            if g < 2:
                del points[i]
                removed += 1
        return removed

    def apply_ba(result):
        new_poses, new_points, stats = result
        poses.update(new_poses)
        points.update(new_points)
        for g, Kg in (stats.get("K") or {}).items():
            for c in cams_all:
                if camera_of[c] == g:
                    Kmap[c] = Kg
        return list(new_points)

    def run_global_ba(label):
        before = reproj_stats()
        variable = [c for c in poses if c != seed_a]
        result = bundle_adjust(Kmap, poses, points, obs, variable, [seed_a], range_pair=(seed_a, seed_b),
                               max_iterations=global_ba_iterations, max_obs_error=reprojection_error,
                               huber_k=ba_huber, label=label, lm_obs=lm_obs,
                               optimize_K=refine_K, camera_of=camera_of, K_sigmas=K_sigmas)
        if result is None:
            return
        changed = apply_ba(result)
        removed = filter_points(changed)
        added = triangulate_all_missing()
        log.info("%s: reproj [%s] -> [%s], dropped %d points, re-triangulated %d, %d points total",
                 label, before, reproj_stats(), removed, added, len(points))

    def run_local_ba(new_cam):
        counts = {}
        for i in obs[new_cam]:
            if i in points:
                for c in lm_obs[i]:
                    if c != new_cam and c in poses:
                        counts[c] = counts.get(c, 0) + 1
        shared = sorted(((n, c) for c, n in counts.items()), reverse=True)
        window = [new_cam] + [c for n, c in shared[:local_ba_window] if n > 0]
        # The seed cameras define the gauge, so they are never moved by a local BA.
        variable = [c for c in window if c not in (seed_a, seed_b)]
        fixed = [c for c in (seed_a, seed_b) if c in window]
        # Need two fixed cameras (rotation + translation + scale); borrow from the window if short.
        for _, c in shared:
            if len(fixed) >= 2:
                break
            if c in variable and c != new_cam:
                variable.remove(c)
                fixed.append(c)
        result = bundle_adjust(Kmap, poses, points, obs, variable, fixed,
                               max_iterations=local_ba_iterations, max_obs_error=reprojection_error,
                               huber_k=ba_huber, lm_obs=lm_obs,
                               label=f"Local BA (cam {new_cam}, window {sorted(window)})")
        if result is None:
            return
        changed = apply_ba(result)
        removed = filter_points(changed)
        if removed:
            log.info("  local BA dropped %d points over the reprojection limit", removed)

    # ---- Initialization: seed pair ----
    if seed_pair is not None:
        seed_a, seed_b = int(seed_pair[0]), int(seed_pair[1])
        if not graph.has_edge(seed_a, seed_b):
            raise RuntimeError(f"Requested seed pair ({seed_a}, {seed_b}) is not a view-graph edge.")
        pose_b = _edge_pose(graph, seed_a, seed_b, scale)
        if pose_b is None:
            raise RuntimeError(f"Seed pair ({seed_a}, {seed_b}) has zero translation.")
        log.info("Using requested seed pair (%d, %d)", seed_a, seed_b)
    else:
        seed_a, seed_b, pose_b, _, _, _ = select_seed_pair(
            graph, Kmap, obs,
            candidates=seed_candidates,
            min_angle_deg=seed_min_angle_deg,
            min_points=seed_min_points,
            reprojection_error=reprojection_error,
            min_triangulation_angle_deg=min_triangulation_angle_deg,
            root=root,
        )
        pose_b = (pose_b[0], pose_b[1] * float(scale))

    poses[seed_a] = (np.eye(3), np.zeros(3))
    poses[seed_b] = pose_b
    n_seed = triangulate_new(seed_a, seed_b)
    if n_seed < min_pnp_points:
        raise RuntimeError(
            f"Could not initialize: seed pair ({seed_a}, {seed_b}) yields only {n_seed} "
            f"triangulated landmarks (< {min_pnp_points})."
        )
    log.info("Initialized from seed (%d, %d): %d points", seed_a, seed_b, n_seed)
    history.append({"cam": seed_a, "status": "seed"})
    history.append({"cam": seed_b, "status": "seed", "points": n_seed})

    # ---- Incremental registration via PnP, with retries ----
    # cam -> {"attempts": int, "seen": #3D points visible at the last attempt, "reason": str}
    failed = {}
    registered_since_global = 0
    size_at_global = len(poses)
    unposed_candidates = {c for c in obs if c in graph}
    round_idx = 0
    while True:
        round_idx += 1
        nv = points.n_vis

        def eligible(cam):
            f = failed.get(cam)
            if f is None:
                return True
            return f["attempts"] < 1 + max_retries and nv.get(cam, 0) >= f["seen"] + retry_min_new_points

        unposed_candidates -= poses.keys()
        candidates = [c for c in unposed_candidates if eligible(c)]
        best = max(candidates, key=lambda c: (nv.get(c, 0), -c)) if candidates else None
        if best is None or nv.get(best, 0) < min_pnp_points:
            if best is not None:
                log.info("Stopping: best remaining camera %d sees only %d 3D points (< %d).",
                         best, nv.get(best, 0), min_pnp_points)
            else:
                log.info("Stopping: no unposed camera is eligible for another attempt.")
            break

        best_ids = [i for i in obs[best] if i in points]
        attempt = failed.get(best, {}).get("attempts", 0) + 1
        X = np.array([points[i] for i in best_ids])
        uv = np.array([obs[best][i] for i in best_ids])
        try:
            pose, inl = _solve_pnp(Kmap[best], X, uv, reprojection_error, min_inliers=min_pnp_points,
                                   min_inlier_ratio=min_pnp_inlier_ratio)
        except (RuntimeError, cv2.error) as e:
            failed[best] = {"attempts": attempt, "seen": len(best_ids), "reason": str(e).strip()}
            left = 1 + max_retries - attempt
            log.info("[round %d] cam %2d FAILED (attempt %d, %d 2D-3D): %s%s", round_idx, best, attempt,
                     len(best_ids), str(e).strip(),
                     f" -> retry after +{retry_min_new_points} points ({left} left)" if left > 0 else " -> giving up")
            history.append({"cam": best, "status": "failed", "attempt": attempt,
                            "correspondences": len(best_ids), "reason": str(e).strip()})
            continue

        poses[best] = pose
        failed.pop(best, None)
        errs = _reprojection_errors(Kmap[best], pose, X[inl], uv[inl])
        n_new = triangulate_with_posed(best)
        log.info("[round %d] cam %2d registered (attempt %d): %d/%d PnP inliers (%.0f%%), "
                 "median reproj %.2f px, +%d new points, %d cams / %d points",
                 round_idx, best, attempt, len(inl), len(best_ids), 100.0 * len(inl) / len(best_ids),
                 float(np.median(errs)), n_new, len(poses), len(points))
        history.append({"cam": best, "status": "registered", "attempt": attempt,
                        "correspondences": len(best_ids), "inliers": int(len(inl)),
                        "median_reproj_px": float(np.median(errs)), "new_points": n_new})

        if local_ba:
            run_local_ba(best)
        registered_since_global += 1
        if global_ba_growth:
            if len(poses) >= float(global_ba_growth) * size_at_global:
                run_global_ba(f"Global BA after {len(poses)} cams")
                size_at_global = len(poses)
        elif global_ba_every > 0 and registered_since_global >= global_ba_every:
            run_global_ba(f"Global BA after {len(poses)} cams")
            registered_since_global = 0

    if global_ba_final and len(poses) > 2:
        run_global_ba("Final global BA")

    # ---- Summary ----
    unposed = sorted(c for c in graph.nodes if c not in poses)
    log.info("Registered %d/%d cameras, triangulated %d landmarks, reproj [%s]. Seed (%d, %d).",
             len(poses), graph.number_of_nodes(), len(points), reproj_stats(), seed_a, seed_b)
    log.info("Registration order: %s", [h["cam"] for h in history if h["status"] in ("seed", "registered")])
    if unposed:
        log.warning("Could not register %d cameras: %s", len(unposed), unposed if len(unposed) <= 50 else
                    f"{unposed[:50]} ...")
        for cam in unposed[:50]:
            seen3d = points.n_vis.get(cam, 0)
            shared_posed = sum(1 for i in obs.get(cam, {}) if any(c in poses for c in lm_obs[i]))
            nbrs = sorted(((graph[cam][n].get("weight", 0), n) for n in graph.successors(cam) if n in poses),
                          reverse=True)[:3]
            f = failed.get(cam)
            reason = f"{f['attempts']} attempt(s), last: {f['reason']}" if f else "never attempted"
            log.info("  unposed cam %2d: %d tracks, %d shared with posed cams, %d with a 3D point; "
                     "strongest posed neighbours (inliers, cam) %s; %s",
                     cam, len(obs.get(cam, {})), shared_posed, seen3d, nbrs, reason)
    return {"poses": poses, "points": dict(points), "K": Kmap, "unposed": unposed,
            "seed": (seed_a, seed_b), "history": history}


def epipolar_error_px(F, pts1, pts2):
    return np.sqrt(sampson_distance(F, pts1, pts2))


def rot_angle_deg(Ra, Rb):
    return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))
