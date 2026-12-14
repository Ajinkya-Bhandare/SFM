"""Save reconstructed cameras (poses + intrinsics) and evaluate them against ground truth.

Writes the same layout as dvlt.py, so every method's output can be read the same way:

    cameras_<seq>_<method>.json   per image: name, camera group, registered, K (refined), K_initial,
                                  R, t (x_cam = R @ X + t), c2w, centre; per group: K initial / final;
                                  ground-truth evaluation (Sim(3) alignment, ATE, relative errors, AUC)
    cameras_<seq>_<method>.npz    the same as arrays (unregistered images have NaN poses)
    colmap/                       cameras.txt (one PINHOLE camera per group), images.txt with 2D
                                  points, points3D.txt with tracks; loadable by COLMAP / pycolmap

Only numpy is needed (no GTSAM / torch), so other scripts can import it too.
"""
from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

log = logging.getLogger("sfm.camera_io")


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """Rotation matrix -> COLMAP quaternion (w, x, y, z)."""
    M = np.array([
        [R[0, 0] - R[1, 1] - R[2, 2], 0, 0, 0],
        [R[1, 0] + R[0, 1], R[1, 1] - R[0, 0] - R[2, 2], 0, 0],
        [R[2, 0] + R[0, 2], R[2, 1] + R[1, 2], R[2, 2] - R[0, 0] - R[1, 1], 0],
        [R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1], R[0, 0] + R[1, 1] + R[2, 2]],
    ]) / 3.0
    w, V = np.linalg.eigh(M)
    q = V[[3, 0, 1, 2], np.argmax(w)]
    return -q if q[0] < 0 else q


def umeyama_sim3(src: np.ndarray, dst: np.ndarray):
    """s, R, t minimising || s R src + t - dst ||."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / xs.var(0).sum()
    return s, R, mu_d - s * R @ mu_s


def _rot_err_deg(Ra, Rb):
    return float(np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1))))


def evaluate_against_gt(names: list, c2w: dict, gt_poses: dict, max_pairs: int = 200_000) -> dict | None:
    """Sim(3)-align predicted camera centres to ground truth and report pose errors.

    names: image names; c2w: {image index: (4, 4)} for registered images only.
    Relative errors use at most `max_pairs` random image pairs (all pairs when fewer).
    """
    have = [i for i in sorted(c2w) if names[i] in gt_poses]
    if len(have) < 3:
        log.info("Not enough registered images with ground truth (%d) to evaluate.", len(have))
        return None
    gt_w2c = {}
    for i in have:
        g = gt_poses[names[i]]
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = np.asarray(g["R"], float).reshape(3, 3), np.asarray(g["t"], float).reshape(3)
        gt_w2c[i] = T
    gt_c = np.array([-gt_w2c[i][:3, :3].T @ gt_w2c[i][:3, 3] for i in have])
    pr_c = np.array([c2w[i][:3, 3] for i in have])
    s, R, t = umeyama_sim3(pr_c, gt_c)
    ate = np.linalg.norm((s * (R @ pr_c.T)).T + t - gt_c, axis=1)

    pairs = [(a, b) for a in range(len(have)) for b in range(a + 1, len(have))]
    if len(pairs) > max_pairs:
        sel = np.random.default_rng(0).choice(len(pairs), max_pairs, replace=False)
        pairs = [pairs[k] for k in sel]
    rre, rte = [], []
    for a, b in pairs:
        ia, ib = have[a], have[b]
        rel_gt = gt_w2c[ib] @ np.linalg.inv(gt_w2c[ia])
        rel_pr = np.linalg.inv(c2w[ib]) @ c2w[ia]
        rre.append(_rot_err_deg(rel_gt[:3, :3], rel_pr[:3, :3]))
        tg, tp = rel_gt[:3, 3], rel_pr[:3, 3]
        cosang = abs(tg @ tp) / max(np.linalg.norm(tg) * np.linalg.norm(tp), 1e-12)
        rte.append(float(np.degrees(np.arccos(np.clip(cosang, -1, 1)))))
    rre, rte = np.array(rre), np.array(rte)
    err = np.maximum(rre, rte)
    auc = {th: float(np.mean([np.mean(err <= x) for x in np.linspace(0, th, 101)[1:]])) for th in (3, 5, 15, 30)}
    # Same AUC over every pair of GT images, a pair with an unregistered image counting as a failure.
    # Comparable across methods that register different numbers of images.
    n_gt = sum(1 for nm in names if nm in gt_poses)
    frac = (len(have) * (len(have) - 1)) / max(n_gt * (n_gt - 1), 1)
    auc_all = {th: v * frac for th, v in auc.items()}

    gt_extent = np.linalg.norm(gt_c - gt_c.mean(0), axis=1).mean()
    log.info("--- vs ground truth (%d registered images of %d with GT) ---", len(have), len(gt_poses))
    log.info("Sim(3) scale = %.5f", s)
    log.info("ATE (camera centres): RMSE %.4f, median %.4f, max %.4f (GT units; mean GT radius %.4f)",
             np.sqrt(np.mean(ate ** 2)), np.median(ate), ate.max(), gt_extent)
    log.info("Relative rotation error [deg]: mean %.3f, median %.3f", rre.mean(), np.median(rre))
    log.info("Relative translation angle [deg]: mean %.3f, median %.3f", rte.mean(), np.median(rte))
    log.info("Pose AUC (registered pairs): %s", ", ".join(f"@{k}={v:.4f}" for k, v in auc.items()))
    log.info("Pose AUC (all GT pairs, unregistered = fail): %s", ", ".join(f"@{k}={v:.4f}" for k, v in auc_all.items()))
    sim3 = np.eye(4)
    sim3[:3, :3], sim3[:3, 3] = s * R, t
    return {"num_images": len(have), "num_gt_images": len(gt_poses), "sim3_pred_to_gt": sim3.tolist(),
            "scale": float(s), "ate_rmse": float(np.sqrt(np.mean(ate ** 2))), "ate_median": float(np.median(ate)),
            "rre_mean_deg": float(rre.mean()), "rre_median_deg": float(np.median(rre)),
            "rte_mean_deg": float(rte.mean()), "rte_median_deg": float(np.median(rte)),
            "auc": {str(k): v for k, v in auc.items()},
            "auc_all": {str(k): v for k, v in auc_all.items()},
            "registration_rate": len(have) / max(n_gt, 1),
            "ate_per_image": {names[i]: float(e) for i, e in zip(have, ate)}}


def _w2c(pose):
    R, t = pose
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.asarray(R, float).reshape(3, 3), np.asarray(t, float).reshape(3)
    return T


def save_reconstruction(out_dir, seq_name: str, method: str, rig, paths: list, poses: dict,
                        landmarks: list | None = None, gt_poses: dict | None = None,
                        gt_K: dict | None = None, extra: dict | None = None) -> dict:
    """Save cameras (JSON + NPZ + COLMAP text) for one reconstruction. Returns the JSON payload.

    rig       : cameras.CameraRig (group K's should already hold the refined values)
    poses     : {image index: (R, t)} world -> camera, registered images only
    landmarks : Tiepoint list (position, keypoints, color) for the COLMAP points/tracks
    gt_poses  : {name: {"R", "t"}} to evaluate against, if the scene has ground truth
    gt_K      : {name: (3, 3)} ground-truth intrinsics, to report the focal-length error
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names, n = rig.names, len(rig.names)
    c2w = {i: np.linalg.inv(_w2c(p)) for i, p in poses.items()}
    gt_eval = evaluate_against_gt(names, c2w, gt_poses) if gt_poses else None

    # Intrinsics vs ground truth (when known).
    k_eval = None
    if gt_K:
        rel = [abs(rig.K(i)[0, 0] / gt_K[nm][0, 0] - 1) for i, nm in enumerate(names) if nm in gt_K]
        rel0 = [abs(rig.groups[rig.camera_of[i]].K_initial[0, 0] / gt_K[nm][0, 0] - 1)
                for i, nm in enumerate(names) if nm in gt_K]
        if rel:
            k_eval = {"focal_rel_error_initial": float(np.mean(rel0)), "focal_rel_error_final": float(np.mean(rel))}
            log.info("Focal length vs ground truth: mean relative error %.2f%% initial -> %.2f%% final",
                     100 * k_eval["focal_rel_error_initial"], 100 * k_eval["focal_rel_error_final"])

    groups = []
    for gi, g in enumerate(rig.groups):
        groups.append({"index": gi, "name": g.name, "width": g.size[0], "height": g.size[1],
                       "num_images": len(g.images), "K_source": g.source, "optimized": bool(rig.optimize),
                       "K_initial": np.asarray(g.K_initial).tolist(), "K": np.asarray(g.K).tolist()})
    cams = []
    for i, nm in enumerate(names):
        gi = rig.camera_of[i]
        entry = {"index": i, "name": nm, "path": str(paths[i]), "width": rig.sizes[i][0], "height": rig.sizes[i][1],
                 "camera": rig.groups[gi].name, "camera_index": gi, "registered": i in poses,
                 "K": np.asarray(rig.K(i)).tolist(), "K_initial": np.asarray(rig.groups[gi].K_initial).tolist()}
        if i in poses:
            w2c = _w2c(poses[i])
            entry.update({"R": w2c[:3, :3].tolist(), "t": w2c[:3, 3].tolist(), "c2w": c2w[i].tolist(),
                          "center": c2w[i][:3, 3].tolist()})
        cams.append(entry)
    payload = {"sequence": seq_name, "method": method, "convention": "OpenCV; w2c: x_cam = R @ X + t",
               "num_images": n, "num_registered": len(poses), "intrinsics": groups, "cameras": cams,
               "gt_eval": gt_eval, "intrinsics_eval": k_eval}
    if extra:
        payload.update(extra)
    json_path = out_dir / f"cameras_{seq_name}_{method}.json"
    json_path.write_text(json.dumps(payload, indent=2))

    nan44 = np.full((4, 4), np.nan)
    c2w_arr = np.stack([c2w.get(i, nan44) for i in range(n)])
    w2c_arr = np.stack([_w2c(poses[i]) if i in poses else nan44 for i in range(n)])
    npz = {"names": np.array(names), "registered": np.array([i in poses for i in range(n)]),
           "c2w": c2w_arr, "w2c": w2c_arr, "K": np.stack([rig.K(i) for i in range(n)]),
           "K_initial": np.stack([rig.groups[rig.camera_of[i]].K_initial for i in range(n)]),
           "camera_index": np.array(rig.camera_of), "image_size": np.array(rig.sizes)}
    if gt_eval is not None:
        sim3 = np.array(gt_eval["sim3_pred_to_gt"])
        s = np.cbrt(np.linalg.det(sim3[:3, :3]))
        c2w_gt = sim3 @ c2w_arr
        c2w_gt[:, :3, :3] /= s
        npz.update(sim3_pred_to_gt=sim3, c2w_aligned_to_gt=c2w_gt)
    np.savez(out_dir / f"cameras_{seq_name}_{method}.npz", **npz)

    write_colmap(out_dir / "colmap", rig, poses, landmarks or [])
    log.info("Saved cameras (%d/%d registered, %d intrinsics group(s)) to %s (+ .npz, colmap/)",
             len(poses), n, len(rig.groups), json_path)
    return payload


def write_colmap(out_dir: Path, rig, poses: dict, landmarks: list) -> None:
    """COLMAP text model with one PINHOLE camera per group, registered images with their 2D
    observations, and 3D points with tracks."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "cameras.txt").open("w") as f:
        f.write("# Camera list with one line of data per camera:\n#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n")
        f.write(f"# Number of cameras: {len(rig.groups)}\n")
        for gi, g in enumerate(rig.groups, start=1):
            K = g.K
            f.write(f"{gi} PINHOLE {g.size[0]} {g.size[1]} {K[0, 0]:.6f} {K[1, 1]:.6f} {K[0, 2]:.6f} {K[1, 2]:.6f}\n")

    # 2D points per image, and tracks per 3D point (1-based ids).
    pts2d = {i: [] for i in poses}
    tracks = []
    for pid, lm in enumerate((lm for lm in landmarks if lm.position is not None), start=1):
        track = []
        for cam, (x, y) in lm.keypoints.items():
            if cam in pts2d:
                track.append((cam + 1, len(pts2d[cam])))
                pts2d[cam].append((x, y, pid))
        tracks.append((pid, lm, track))

    with (out_dir / "images.txt").open("w") as f:
        f.write("# Image list with two lines of data per image:\n"
                "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n#   POINTS2D[] as (X, Y, POINT3D_ID)\n")
        f.write(f"# Number of images: {len(poses)}\n")
        for i in sorted(poses):
            R, t = poses[i]
            q, t = rotmat_to_qvec(np.asarray(R, float)), np.asarray(t, float).reshape(3)
            f.write(f"{i + 1} {' '.join(f'{v:.9f}' for v in q)} {' '.join(f'{v:.9f}' for v in t)} "
                    f"{rig.camera_of[i] + 1} {rig.names[i]}\n")
            f.write(" ".join(f"{x:.3f} {y:.3f} {pid}" for x, y, pid in pts2d[i]) + "\n")
    with (out_dir / "points3D.txt").open("w") as f:
        f.write("# 3D point list with one line of data per point:\n"
                "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n")
        f.write(f"# Number of points: {len(tracks)}\n")
        for pid, lm, track in tracks:
            p = np.asarray(lm.position, float).reshape(3)
            b, g, r = (int(c) for c in lm.color)           # landmark colours are BGR (OpenCV images)
            f.write(f"{pid} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {r} {g} {b} 0 "
                    + " ".join(f"{img} {idx}" for img, idx in track) + "\n")
