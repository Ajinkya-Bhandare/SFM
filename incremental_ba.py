"""Bundle adjustment used *during* incremental pose recovery (GTSAM).

Only imported when local or global BA is switched on, so the pose recovery in
geometry.py still runs without GTSAM when both are off.

Conventions (same as geometry.py):
    poses[cam]  = (R, t) world-to-camera, x_cam = R @ X_world + t
    points[lm]  = (3,) world point
    obs[cam]    = {lm: (2,) pixel}
GTSAM Pose3 is camera-to-world, so poses are converted on the way in and out.
"""
from __future__ import annotations

import logging
import time

import gtsam
import numpy as np

from geometry import _reprojection_errors

log = logging.getLogger("sfm.ba")

X = lambda cam: gtsam.symbol("x", int(cam))  # noqa: E731
L = lambda lm: gtsam.symbol("l", int(lm))  # noqa: E731
Kk = lambda group: gtsam.symbol("k", int(group))  # noqa: E731  (one calibration per camera group)


def _to_gtsam(pose):
    R, t = pose
    R = np.asarray(R, dtype=np.float64)
    t = np.asarray(t, dtype=np.float64).reshape(3)
    return gtsam.Pose3(gtsam.Rot3(R.T), gtsam.Point3(*(-R.T @ t)))


def _from_gtsam(p):
    Rcw = p.rotation().matrix()
    C = np.asarray(p.translation()).reshape(3)
    return Rcw.T, -Rcw.T @ C


def _K_of(K, cam):
    """K may be one (3, 3) matrix for every camera or a {cam: (3, 3)} dict."""
    return np.asarray(K[cam] if isinstance(K, dict) else K, dtype=np.float64)


def _cal(K):
    return gtsam.Cal3_S2(K[0, 0], K[1, 1], K[0, 1], K[0, 2], K[1, 2])


def _K_from_cal(c):
    return np.array([[c.fx(), c.skew(), c.px()], [0, c.fy(), c.py()], [0, 0, 1.0]])


def bundle_adjust(
    K,
    poses,
    points,
    obs,
    variable_cams,
    fixed_cams,
    range_pair=None,
    max_iterations=20,
    max_obs_error=None,
    huber_k=1.345,
    sigma_px=1.0,
    label="BA",
    relative_tol=1e-5,
    absolute_tol=1e-5,
    lm_obs=None,
    optimize_K=False,
    camera_of=None,
    K_sigmas=None,
):
    """Optimize `variable_cams` and every 3D point they observe.

    K             : (3, 3) shared by all cameras, or {cam: (3, 3)}.
    variable_cams : cameras whose poses are optimized.
    fixed_cams    : posed cameras held at their current pose (tight prior). Any other
                    posed camera that observes an optimized point is added here too,
                    so the window stays anchored to the rest of the model.
    range_pair    : optional (a, b) whose camera-centre distance is held at its current
                    value. Use it when only one camera is fixed, to pin the scale.
    max_obs_error : observations that currently reproject worse than this many pixels
                    (or lie behind the camera) are left out. Huber only down-weights
                    outliers, and wrong track members can be hundreds of px off.
    lm_obs        : optional {landmark: [cams]} index; avoids scanning every posed camera.
    optimize_K    : also refine intrinsics, one Cal3_S2 per camera group (camera_of: {cam: group},
                    default one group per distinct K), each with a prior of std K_sigmas[group]
                    = [fx, fy, skew, cx, cy] px around its current value.

    Returns (new_poses, new_points, stats) with only the optimized entries, or None if
    the optimization failed or made things worse (the caller keeps its old values).
    With optimize_K, stats["K"] = {group: refined (3, 3)}.
    """
    t0 = time.perf_counter()
    variable_cams = [c for c in variable_cams if c in poses]
    if not variable_cams:
        return None
    var_set = set(variable_cams)

    # Points seen by at least one variable camera.
    lm_ids = set()
    for cam in variable_cams:
        lm_ids.update(i for i in obs.get(cam, {}) if i in points)

    # Everything posed that observes those points; non-variable ones become anchors.
    observers = {}
    if lm_obs is not None:
        for i in lm_ids:
            for cam in lm_obs.get(i, ()):
                if cam in poses:
                    observers.setdefault(cam, set()).add(i)
    else:
        for cam in poses:
            seen = lm_ids & obs.get(cam, {}).keys()
            if seen:
                observers[cam] = seen
    fixed = (set(fixed_cams) | set(observers)) - var_set
    fixed = {c for c in fixed if c in poses}

    # Leave out observations that are already gross outliers.
    n_outlier_obs = 0
    if max_obs_error is not None:
        for cam in list(observers):
            ids = list(observers[cam])
            err = _reprojection_errors(_K_of(K, cam), poses[cam], np.array([points[i] for i in ids]),
                                       np.array([obs[cam][i] for i in ids]))
            keep = err < max_obs_error
            n_outlier_obs += int((~keep).sum())
            observers[cam] = {i for i, k in zip(ids, keep) if k}
            if not observers[cam]:
                del observers[cam]

    # Drop points with fewer than two posed observations (unconstrained).
    count = {}
    for seen in observers.values():
        for i in seen:
            count[i] = count.get(i, 0) + 1
    lm_ids = {i for i in lm_ids if count.get(i, 0) >= 2}
    if not lm_ids:
        log.warning("%s skipped: no point with two or more posed observations.", label)
        return None

    pix_noise = gtsam.noiseModel.Robust.Create(
        gtsam.noiseModel.mEstimator.Huber.Create(huber_k),
        gtsam.noiseModel.Isotropic.Sigma(2, sigma_px),
    )
    fix_noise = gtsam.noiseModel.Isotropic.Sigma(6, 1e-6)

    graph = gtsam.NonlinearFactorGraph()
    values = gtsam.Values()
    cams_in_graph = var_set | fixed
    for cam in cams_in_graph:
        values.insert(X(cam), _to_gtsam(poses[cam]))
        if cam in fixed:
            graph.add(gtsam.PriorFactorPose3(X(cam), _to_gtsam(poses[cam]), fix_noise))
    for i in lm_ids:
        values.insert(L(i), gtsam.Point3(*np.asarray(points[i], dtype=np.float64)))

    # Intrinsics: constant per camera, or one variable per camera group.
    group_of, cal_const = {}, {}
    if optimize_K:
        if camera_of is None:   # one group per distinct K
            seen = {}
            for cam in sorted(cams_in_graph):
                key = _K_of(K, cam).round(6).tobytes()
                group_of[cam] = seen.setdefault(key, len(seen))
        else:
            group_of = {cam: camera_of[cam] for cam in cams_in_graph}
        for cam in cams_in_graph:
            g = group_of[cam]
            if not values.exists(Kk(g)):
                Kg = _K_of(K, cam)
                values.insert(Kk(g), _cal(Kg))
                sig = (K_sigmas or {}).get(g)
                if sig is None:
                    f = 0.5 * (Kg[0, 0] + Kg[1, 1])
                    sig = [0.25 * f, 0.25 * f, 1e-3, 0.05 * 2 * Kg[0, 2], 0.05 * 2 * Kg[1, 2]]
                graph.add(gtsam.PriorFactorCal3_S2(Kk(g), _cal(Kg),
                                                   gtsam.noiseModel.Diagonal.Sigmas(np.asarray(sig, float))))
    else:
        for cam in cams_in_graph:
            cal_const[cam] = _cal(_K_of(K, cam))

    n_obs = 0
    for cam in cams_in_graph:
        for i in observers.get(cam, ()):
            if i in lm_ids:
                u, v = obs[cam][i]
                meas = gtsam.Point2(float(u), float(v))
                if optimize_K:
                    graph.add(gtsam.GeneralSFMFactor2Cal3_S2(meas, pix_noise, X(cam), L(i), Kk(group_of[cam])))
                else:
                    graph.add(gtsam.GenericProjectionFactorCal3_S2(meas, pix_noise, X(cam), L(i), cal_const[cam]))
                n_obs += 1

    if range_pair is not None:
        a, b = range_pair
        if a in cams_in_graph and b in cams_in_graph:
            d = float(np.linalg.norm(
                values.atPose3(X(a)).translation() - values.atPose3(X(b)).translation()))
            # Soft scale gauge (sigma 0.1% of the baseline). A near-hard 1e-6 constraint is so stiff
            # that the second-order distance change of any sideways step makes LM reject every step.
            graph.add(gtsam.RangeFactorPose3(X(a), X(b), d, gtsam.noiseModel.Isotropic.Sigma(1, max(1e-3 * d, 1e-9))))

    if len(fixed) == 0 and range_pair is None:
        log.warning("%s has no fixed camera; the gauge is free and the result may drift.", label)

    params = gtsam.LevenbergMarquardtParams()
    params.setMaxIterations(int(max_iterations))
    params.setRelativeErrorTol(float(relative_tol))
    params.setAbsoluteErrorTol(float(absolute_tol))
    # Poses (radians, scene units) and points are on very different scales, so plain lambda*I
    # damping needs lambda > 1e5 before a step is accepted, which is GTSAM's default upper bound:
    # LM then gave up with 0 iterations. Marquardt (diagonal) damping is scale-invariant, as in
    # Ceres/COLMAP; the higher bound is a safety margin.
    params.setDiagonalDamping(True)
    params.setlambdaUpperBound(1e10)
    try:
        initial_error = graph.error(values)
        optimizer = gtsam.LevenbergMarquardtOptimizer(graph, values, params)
        result = optimizer.optimize()
        final_error = graph.error(result)
    except RuntimeError as e:  # GTSAM raises RuntimeError subclasses (e.g. IndeterminantLinearSystem)
        log.warning("%s failed (%s); keeping the previous estimate.", label, e)
        return None

    stats = {
        "label": label,
        "variable_cams": len(var_set),
        "fixed_cams": len(fixed),
        "points": len(lm_ids),
        "observations": n_obs,
        "outlier_obs_skipped": n_outlier_obs,
        "iterations": optimizer.iterations(),
        "initial_error": initial_error,
        "final_error": final_error,
        "seconds": time.perf_counter() - t0,
    }
    if not np.isfinite(final_error) or final_error > initial_error:
        log.warning("%s did not reduce the error (%.4g -> %.4g); keeping the previous estimate.",
                    label, initial_error, final_error)
        return None

    new_poses = {c: _from_gtsam(result.atPose3(X(c))) for c in var_set}
    new_points = {i: np.asarray(result.atPoint3(L(i))).reshape(3) for i in lm_ids}
    if optimize_K:
        stats["K"] = {g: _K_from_cal(result.atCal3_S2(Kk(g))) for g in sorted(set(group_of.values()))}
    log.info("%s: %d variable + %d fixed cams, %d points, %d obs (%d outlier obs skipped), %d iters, "
             "error %.4g -> %.4g (%.1fs)%s",
             label, stats["variable_cams"], stats["fixed_cams"], stats["points"], n_obs, n_outlier_obs,
             stats["iterations"], initial_error, final_error, stats["seconds"],
             f", refined {len(stats['K'])} K" if optimize_K else "")
    return new_poses, new_points, stats
