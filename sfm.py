"""Structure-from-Motion pipeline (script version of v0.ipynb).

Pipeline:
    1. Load config + images
    2. Detect / match features for every image pair (cached)
    3. Estimate F / E / relative pose per pair with RANSAC, drop epipolar outliers (cached)
    4. Build feature tracks -> landmarks
    5. Incremental global pose recovery (PnP + triangulation)
    6. Bundle adjustment with GTSAM
    7. Save point cloud (.ply), debug plots and a timestamped log to the output directory

Usage:
    python sfm.py --config config/buddha_loftr.yaml
"""
from __future__ import annotations

import argparse
import copy
import itertools
import logging
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from io import StringIO
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # never open windows; every figure is saved to disk

import cv2
import gtsam
import networkx as nx
import numpy as np
from joblib import Parallel, delayed
from matplotlib import pyplot as plt
from tqdm import tqdm

import fund_mat_xp as fx
from cache import load_cache_EFmatrix, load_cache_optimized, save_cache_EFmatrix, save_cache_optimized
from detectors.presets import DETECTOR_SECTIONS
from config_io import hash_config, load_config, load_images_from_sequence, output_path
from fund_mat import essential_from_fundamental, recover_pose
from fund_mat_xp import estimate_F_ransac
from geometry import _reprojection_errors, epipolar_error_px, get_pair_points, recover_global_poses, rot_angle_deg
from gtsam_graph_builder import build_gtsam_graph_for_calibration, build_gtsam_graph_precalibrated, filter_graph
from landmarks import assign_landmark_colors
from point_tracker import PointTracker
from sfm_utils import Tiepoint, save_ply_point_cloud, save_tracks
from visualization import (
    draw_epipolar_lines,
    draw_keypoints_on_image,
    draw_matches,
    plot_cameras_and_points,
    plot_matrix_and_histogram,
    plot_point_cloud,
    plot_reprojection_errors,
)

log = logging.getLogger("sfm")

# Calibrated intrinsics used in the notebook (override with a `K` entry in the config).
DEFAULT_K = [
    [1661.17234, 0.0, 540.0],
    [0.0, 1661.17234, 960.0],
    [0.0, 0.0, 1.0],
]


# --------------------------------------------------------------------------------------
# Logging
# --------------------------------------------------------------------------------------
class _StreamToLogger:
    """File-like object that forwards writes (e.g. print() inside helper modules) to a logger."""

    def __init__(self, logger: logging.Logger, level: int):
        self.logger, self.level, self._buf = logger, level, ""

    def write(self, text: str) -> int:
        self._buf += text
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            if line.strip():
                self.logger.log(self.level, line.rstrip())
        return len(text)

    def flush(self) -> None:
        if self._buf.strip():
            self.logger.log(self.level, self._buf.rstrip())
        self._buf = ""


_FORMATTER = logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s", "%Y-%m-%d %H:%M:%S")


def setup_logging(level: int = logging.INFO) -> StringIO:
    """Log to the console and to an in-memory buffer until the output directory is known."""
    root = logging.getLogger()
    root.setLevel(level)
    for h in list(root.handlers):
        root.removeHandler(h)

    console = logging.StreamHandler(sys.__stderr__)
    console.setFormatter(_FORMATTER)
    root.addHandler(console)

    buffer = StringIO()
    buffered = logging.StreamHandler(buffer)
    buffered.setFormatter(_FORMATTER)
    buffered.set_name("buffer")
    root.addHandler(buffered)

    # Capture print() calls made by helper modules (cache.py, geometry.py, ...).
    sys.stdout = _StreamToLogger(logging.getLogger("sfm.stdout"), logging.INFO)
    logging.captureWarnings(True)
    return buffer


def attach_log_file(log_path: Path, buffer: StringIO) -> None:
    """Switch from the in-memory buffer to a log file, keeping everything logged so far."""
    root = logging.getLogger()
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "w", encoding="utf-8") as f:
        f.write(buffer.getvalue())
    for h in list(root.handlers):
        if h.get_name() == "buffer":
            root.removeHandler(h)
    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setFormatter(_FORMATTER)
    root.addHandler(fh)


@contextmanager
def capture_native_stdout(logger: logging.Logger, level: int = logging.INFO):
    """Capture stdout written by C/C++ code (e.g. GTSAM verbose output) and log it."""
    sys.stdout.flush()
    fd = sys.__stdout__.fileno()
    saved = os.dup(fd)
    with tempfile.TemporaryFile(mode="w+b") as tmp:
        os.dup2(tmp.fileno(), fd)
        try:
            yield
        finally:
            try:  # flush C stdio buffers (std::cout is synced with stdio)
                import ctypes

                ctypes.CDLL(None).fflush(None)
            except Exception:
                pass
            sys.__stdout__.flush()
            os.dup2(saved, fd)
            os.close(saved)
            tmp.seek(0)
            for line in tmp.read().decode(errors="replace").splitlines():
                if line.strip():
                    logger.log(level, line.rstrip())


# --------------------------------------------------------------------------------------
# Plot helpers
# --------------------------------------------------------------------------------------
class PlotSaver:
    """Hands out numbered file paths in the output directory so plots sort in pipeline order."""

    def __init__(self, out_dir: Path):
        self.out_dir, self.count = Path(out_dir), 0

    def path(self, name: str, ext: str = "png") -> Path:
        self.count += 1
        p = self.out_dir / f"{self.count:02d}_{name}.{ext}"
        log.info("Saving plot: %s", p)
        return p

    def save(self, fig, name: str) -> None:
        fig.savefig(self.path(name), dpi=150, bbox_inches="tight")
        plt.close(fig)


def show_image(ax, image_bgr, title):
    ax.imshow(cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB))
    ax.set_title(title)
    ax.set_xlabel("x (px)")
    ax.set_ylabel("y (px)")


# --------------------------------------------------------------------------------------
# Pipeline stages
# --------------------------------------------------------------------------------------
def build_detector(config: dict, detector_type: str):
    if detector_type == "SIFT":
        from detectors.sift_detector import SIFTDetector

        matcher_type = config["sift"].get("matcher_type", "flann")
        return SIFTDetector(
            nfeatures=config["sift"]["nfeatures"],
            nOctaveLayers=config["sift"]["nOctaveLayers"],
            contrastThreshold=config["sift"]["contrastThreshold"],
            edgeThreshold=config["sift"]["edgeThreshold"],
            sigma=config["sift"]["sigma"],
            matcher_type=config["sift"]["matcher_type"],
            matcher_params=config.get(matcher_type, None),
        )
    if detector_type == "ORB":
        from detectors.orb_detector import ORBDetector

        o = config["orb"]
        return ORBDetector(
            nfeatures=o["nfeatures"],
            scaleFactor=o["scaleFactor"],
            nlevels=o["nlevels"],
            edgeThreshold=o["edgeThreshold"],
            firstLevel=o["firstLevel"],
            WTA_K=o["WTA_K"],
            scoreType=o["scoreType"],
            patchSize=o["patchSize"],
            fastThreshold=o["fastThreshold"],
        )
    if detector_type == "LOFTR":
        from detectors.loftr_detector import LOFTRDetector

        return LOFTRDetector(
            confidence_threshold=config["loftr"]["confidence_threshold"],
            scale_factor=config["loftr"]["scale_factor"],
        )
    if detector_type == "SuperPoint":
        from detectors.superpoint_detector import SuperPointDetector

        sp = config.get("superpoint") or {}
        return SuperPointDetector(
            max_keypoints=sp.get("max_keypoints", -1),
            keypoint_threshold=sp.get("keypoint_threshold", 0.005),
        )
    raise ValueError(f"Unknown detector type: {detector_type}")


def process_pair(i, j, p1, p2, K, backend, thresh, min_inliers):
    """Estimate F, E, (R, t) for one pair. Runs in a worker process."""
    fx.set_backend(backend)
    F_ij, mask = fx.estimate_F_ransac(p1, p2, thresh=thresh)
    if F_ij is None or mask.sum() < min_inliers:
        return (i, j), None
    E_ij = essential_from_fundamental(F_ij, K)
    R_ij, t_ij, _ = recover_pose(E_ij, p1[mask], p2[mask], K)
    return (i, j), (F_ij, E_ij, (R_ij, t_ij), mask)


def valid_pair(pair, num_images, fallback):
    i, j = pair
    if 0 <= i < j < num_images:
        return i, j
    log.warning("Debug pair %s is out of range for %d images; using %s instead.", pair, num_images, fallback)
    return fallback


def run(args) -> None:
    # ---------------------------------------------------------------- configuration
    config = load_config(args.config)
    seq_name = config["sequence_name"]
    detector_type = config["detector"]
    detector_section = DETECTOR_SECTIONS[detector_type]
    base_cache_dir = args.cache_dir or config.get("cache_dir", "cache")

    cache_dir, config_hash = hash_config(config, base_cache_dir)
    config["output_dir"] = config["output_dir"] / config_hash
    os.makedirs(config["output_dir"], exist_ok=True)
    out_dir = Path(config["output_dir"])

    log_path = out_dir / f"sfm_{args.run_timestamp}.log"
    attach_log_file(log_path, args.log_buffer)
    log.info("Run started with config %s", Path(args.config).resolve())
    log.info("Log file: %s", log_path)
    log.info("Feature quality: %s -> %s settings: %s",
             config["feature_quality"], detector_section, config[detector_section])

    tracks_file_path = output_path(config, "feature_tracks", seq_name, detector_type)
    ply_file_path = output_path(config, "point_cloud", seq_name, detector_type)
    matches_cache_name = f"matches_{detector_type}_{seq_name}.npz"
    plots = PlotSaver(out_dir)

    log.info("Output directory: %s", out_dir)
    log.info("Cache directory: %s", cache_dir)
    log.info("Tracks file path: %s", tracks_file_path)
    log.info("PLY file path: %s", ply_file_path)
    log.info("Matches cache name: %s", matches_cache_name)

    # ---------------------------------------------------------------- images
    imgs_dir = config["data_root"] / config["dataset_name"]
    log.info("Reading sequence from %s", imgs_dir)
    log.info("Found %d sequences", len(os.listdir(imgs_dir)))
    image_dir = imgs_dir / seq_name / config["paths"]["image_subdirectory"]
    images = load_images_from_sequence(image_dir, config)
    num_images = len(images)
    if num_images < 2:
        raise RuntimeError(f"Need at least 2 images, found {num_images} in {image_dir}")

    sample_idx = min(4, num_images - 1)
    fig, ax = plt.subplots(figsize=(8, 8))
    show_image(ax, images[sample_idx], f"Sample input image {sample_idx} ({seq_name})")
    plots.save(fig, "sample_image")

    # ---------------------------------------------------------------- feature matching
    log.info("Using detector type: %s", detector_type)
    detector = build_detector(config, detector_type)

    kd_dict, match_dict = {}, {}
    try:
        kd_dict, match_dict = load_cache_optimized(matches_cache_name, cache_dir)
        log.info("Cache found. Loaded matches for %d images using %s detector.", num_images, detector_type)
    except Exception as e:
        log.info("Cache not found (%s). Computing matches for %d images using %s detector...",
                 e, num_images, detector_type)
        combinations = [(i, j) for i in range(num_images) for j in range(i + 1, num_images)]
        for i, j in tqdm(combinations, desc="Matching pairs"):
            kp1, kp2, des1, des2, matches = detector.match_images(images[i], images[j])
            kd_dict[(i, j)] = ((kp1, des1), (kp2, des2))
            match_dict[(i, j)] = matches
        try:
            save_cache_optimized(kd_dict, match_dict, matches_cache_name, cache_dir)
        except Exception as e:
            log.error("Error saving cache: %s", e)
    log.info("Total matches across all image pairs: %d", sum(len(v) for v in match_dict.values()))

    idx1, idx2 = valid_pair(tuple(args.debug_pair), num_images, (0, 1))
    kp_a, kp_b = kd_dict[(idx1, idx2)][0][0], kd_dict[(idx1, idx2)][1][0]
    log.info("Debug pair (%d, %d): %d / %d keypoints, %d matches",
             idx1, idx2, len(kp_a), len(kp_b), len(match_dict[(idx1, idx2)]))

    fig, ax = plt.subplots(figsize=(10, 10))
    show_image(ax, draw_keypoints_on_image(images[idx1], kp_a, color=(255, 0, 0)),
               f"{detector_type} keypoints on image {idx1} (pair {idx1}-{idx2}, {len(kp_a)} keypoints)")
    plots.save(fig, f"keypoints_img{idx1}")

    draw_matches(images[idx1], kp_a, images[idx2], kp_b, match_dict[(idx1, idx2)], showKeypoints=True,
                 title=f"Raw {detector_type} matches: image {idx1} (left) vs image {idx2} (right)",
                 save_path=plots.path(f"raw_matches_{idx1}_{idx2}"), show=False)

    keypoint_count_matrix = np.zeros((num_images, num_images), dtype=float)
    for (i, j), matches in match_dict.items():
        if i < num_images and j < num_images:
            keypoint_count_matrix[i, j] = keypoint_count_matrix[j, i] = np.log10(len(matches) + 1)
    plot_matrix_and_histogram(
        keypoint_count_matrix,
        title="Raw Match Count Matrix",
        scale_label="log10(Match Count + 1)",
        xlabel="Image Index (Column)",
        ylabel="Image Index (Row)",
        save_path=plots.path("raw_match_count_matrix"),
        show=False,
    )

    # ---------------------------------------------------------------- F / E estimation
    K = np.array(config.get("K", DEFAULT_K), dtype=float)
    log.info("K =\n%s", K)

    backend = args.backend
    fx.set_backend(backend)
    F_dict, E_dict, pose_dict, inlier_dict = {}, {}, {}, {}
    min_inliers = config.get("min_F_inliers", 10)
    f_thresh = config.get("F_ransac_threshold", 3.0)
    # jax already vectorizes over hypotheses, so don't also fan out to many processes
    n_jobs = -1 if backend == "numpy" else 1
    fe_cache_name = f"F_E_pose_inliers_{detector_type}_{seq_name}.npz"

    try:
        F_dict, E_dict, pose_dict, inlier_dict = load_cache_EFmatrix(fe_cache_name, cache_dir)
    except Exception as e:
        log.info("Failed to load cached F/E matrices and poses (%s). Computing (%s, n_jobs=%d)...",
                 e, backend, n_jobs)
        pairs = sorted(match_dict.keys())
        jobs = (
            delayed(process_pair)(i, j, *get_pair_points(i, j, kd_dict, match_dict),
                                  K, backend, f_thresh, min_inliers)
            for (i, j) in pairs
        )
        results = Parallel(n_jobs=n_jobs, return_as="generator")(jobs)
        for key, out in tqdm(results, total=len(pairs), desc="F/E estimation"):
            if out is None:
                continue
            F_dict[key], E_dict[key], pose_dict[key], inlier_dict[key] = out  # pose: x_j = R x_i + t
        save_cache_EFmatrix(F_dict, E_dict, pose_dict, inlier_dict, fe_cache_name, cache_dir)

    log.info("%d / %d pairs have a valid F/E", len(F_dict), len(match_dict))

    inlier_matrix = np.zeros((num_images, num_images))
    for (i, j), m in inlier_dict.items():
        if i < num_images and j < num_images:
            inlier_matrix[i, j] = inlier_matrix[j, i] = np.log10(m.sum() + 1)
    plot_matrix_and_histogram(inlier_matrix, "F-RANSAC Inlier Count Matrix", "log10(Inlier Count + 1)",
                              "Image Index (Column)", "Image Index (Row)",
                              save_path=plots.path("F_inlier_count_matrix"), show=False)

    for k, matches in match_dict.items():
        mask = inlier_dict.get(k)
        if mask is None or mask.shape[0] != len(matches):
            log.warning("Inlier mask length %s does not match number of matches %d for pair %s.",
                        mask.shape[0] if mask is not None else "N/A", len(matches), k)

    removed_matches = 0
    verified_match_dict = {}
    for k, matches in match_dict.items():
        mask = inlier_dict.get(k)
        good = [m for i, m in enumerate(matches) if mask is not None and mask[i]]
        removed_matches += len(matches) - len(good)
        verified_match_dict[k] = good
    match_dict = verified_match_dict
    total_matches = sum(len(v) for v in match_dict.values())
    log.info("Removed %d matches that were not inliers according to F estimation.", removed_matches)
    log.info("Remaining matches: %d / %d", total_matches, total_matches + removed_matches)

    # ---------------------------------------------------------------- single-pair sanity check vs OpenCV
    try:
        c1, c2 = valid_pair(tuple(args.check_pair), num_images, (0, 1))
        pts1, pts2 = get_pair_points(c1, c2, kd_dict, match_dict)
        F, inliers = estimate_F_ransac(pts1, pts2, thresh=1.0)
        E = essential_from_fundamental(F, K)
        R, t, n_front = recover_pose(E, pts1[inliers], pts2[inliers], K)

        log.info("Sanity check pair (%d, %d): matches: %d, F inliers: %d", c1, c2, len(pts1), inliers.sum())
        log.info("F =\n%s", F)
        log.info("rank(F) = %d  det(F) = %g", np.linalg.matrix_rank(F, tol=1e-8), np.linalg.det(F))
        log.info("E =\n%s", E)
        log.info("E singular values: %s", np.linalg.svd(E)[1])
        log.info("R =\n%s\nt = %s\n%d/%d points in front of both cameras", R, t, n_front, inliers.sum())
        log.info("median Sampson error (inliers) [px]: %.4f",
                 np.median(epipolar_error_px(F, pts1[inliers], pts2[inliers])))

        F_cv, mask_cv = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.999)
        E_cv, mask_E = cv2.findEssentialMat(pts1, pts2, K, cv2.RANSAC, 0.999, 1.0)
        _, R_cv, t_cv, _ = cv2.recoverPose(E_cv, pts1, pts2, K, mask=mask_E)
        log.info("--- vs OpenCV ---")
        log.info("F inliers (ours / cv2): %d / %d", inliers.sum(), int(mask_cv.sum()))
        log.info("median Sampson error of cv2 F on our inliers [px]: %.4f",
                 np.median(epipolar_error_px(F_cv, pts1[inliers], pts2[inliers])))
        log.info("rotation difference [deg]: %.4f", rot_angle_deg(R, R_cv))
        log.info("translation direction angle [deg]: %.4f",
                 np.degrees(np.arccos(np.clip(abs(t @ t_cv.ravel()), 0, 1))))

        e1, e2 = draw_epipolar_lines(images[c1], images[c2], pts1[inliers], pts2[inliers], F)
        fig, ax = plt.subplots(1, 2, figsize=(14, 8))
        show_image(ax[0], e1, f"Image {c1}: epipolar lines from image {c2} points")
        show_image(ax[1], e2, f"Image {c2}: epipolar lines from image {c1} points")
        fig.suptitle(f"Epipolar lines for pair ({c1}, {c2}) - {inliers.sum()} F inliers")
        plots.save(fig, f"epipolar_lines_{c1}_{c2}")
    except Exception as e:
        log.exception("Single-pair sanity check failed: %s", e)

    # ---------------------------------------------------------------- visibility graph
    view_graph = nx.DiGraph()
    for (i, j), (R_ij, t_ij) in pose_dict.items():
        w = inlier_dict[(i, j)].sum()
        view_graph.add_edge(i, j, R=R_ij, t=t_ij, weight=w)
        view_graph.add_edge(j, i, R=R_ij.T, t=-R_ij.T @ t_ij, weight=w)  # reverse edge
    log.info("Visibility graph: %d nodes, %d directed edges",
             view_graph.number_of_nodes(), view_graph.number_of_edges())

    # ---------------------------------------------------------------- tracks / landmarks
    tracker = PointTracker()
    for (a, b) in tqdm(list(itertools.combinations(range(num_images), 2)), desc="Adding matches to tracker"):
        kp1, kp2 = kd_dict[(a, b)][0][0], kd_dict[(a, b)][1][0]
        good_matches = match_dict[(a, b)]
        points1 = np.asarray([kp.pt for kp in kp1], dtype=np.float32)
        points2 = np.asarray([kp.pt for kp in kp2], dtype=np.float32)
        tracker.add_matches(
            a, b,
            [points1[m.queryIdx] for m in good_matches],
            [points2[m.trainIdx] for m in good_matches],
            confidence_list=[1 for _ in good_matches],
        )
    log.info("Total matches across all image pairs: %d", total_matches)

    tracks, track_freq = tracker.build_tracks(min_confidence=config["track_min_confidence"])
    log.info("Built %d feature tracks with frequencies: %s", len(tracks), dict(sorted(track_freq.items())))
    save_tracks(tracks, tracks_file_path)
    log.info("Saved feature tracks to %s", tracks_file_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(list(track_freq.keys()), list(track_freq.values()))
    ax.set_yscale("log")
    ax.set_xlabel("Track Length (number of images observing the point)")
    ax.set_ylabel("Number of Tracks (log scale)")
    ax.set_title(f"Feature Track Length Distribution ({len(tracks)} tracks)")
    plots.save(fig, "track_length_histogram")

    total_obs = sum(track_len * n for track_len, n in track_freq.items())
    log.info("Total observations: %d", total_obs)
    log.info("Total matches in tracker: %d", sum(len(kps) for kps in tracker.matches.values()))

    landmarks = []
    for track in tracks:
        if len(track) >= 2:
            lm = Tiepoint()
            lm.id = len(landmarks)
            for img_id, kp_id in track.items():
                lm.keypoints[img_id] = kp_id
            landmarks.append(lm)
    log.info("Built %d landmarks from %d feature tracks.", len(landmarks), len(tracks))
    landmarks = assign_landmark_colors(landmarks, images)

    # ---------------------------------------------------------------- global pose recovery
    reproj_limit = config.get("reprojection_error", 8.0)
    min_pnp_points = config.get("min_pnp_points", 6)
    min_tri_angle = config.get("min_triangulation_angle_deg", 1.0)

    max_registrations, root, max_result = 0, -1, None
    for i in range(num_images):
        try:
            result = recover_global_poses(
                view_graph, K, landmarks, root=i,
                reprojection_error=reproj_limit,
                min_pnp_points=min_pnp_points,
                min_triangulation_angle_deg=min_tri_angle,
            )
            max_registrations = max(max_registrations, len(result["poses"]))
            if len(result["poses"]) == max_registrations:
                root, max_result = i, result
            log.info("Recovered poses with root %d: %d cameras registered.", i, len(result["poses"]))
            if max_registrations == num_images:
                log.info("All cameras registered successfully with root %d.", i)
                break
        except Exception as e:
            log.warning("Failed to recover poses with root %d: %s", i, e)
    if root == -1 or max_registrations != num_images:
        raise RuntimeError("Failed to recover poses with any root. Please check the input data and parameters.")
    log.info("Using root %d: %d cameras registered.", root, max_registrations)

    poses = max_result["poses"]
    filtered = []
    for lm in landmarks:
        if lm.id in max_result["points"]:
            lm.position = max_result["points"][lm.id]
            filtered.append(lm)
    landmarks = filtered

    clean = copy.deepcopy(landmarks)
    deleted_obs = 0
    for lm in clean:
        for cam, uv in list(lm.keypoints.items()):
            if lm.position is None:
                del lm.keypoints[cam]
                deleted_obs += 1
                continue
            e = _reprojection_errors(K, poses[cam], np.asarray(lm.position)[None], np.asarray(uv, float)[None])[0]
            if not e < reproj_limit:  # also catches inf (behind camera)
                del lm.keypoints[cam]
                deleted_obs += 1
    clean = [lm for lm in clean if len(lm.keypoints) >= 2]
    log.info("Cleaned landmarks: %d / %d remain after removing outliers.", len(clean), len(landmarks))
    log.info("Deleted %d landmark observations due to high reprojection error.", deleted_obs)
    landmarks = clean

    plot_reprojection_errors(landmarks, poses, K, title="Before bundle adjustment",
                             save_path=plots.path("reprojection_errors_before_BA"), show=False)
    plot_point_cloud(landmarks, title=f"Point Cloud Before Bundle Adjustment ({len(landmarks)} points)",
                     save_path=plots.path("point_cloud_before_BA", "html"), show=False)

    # ---------------------------------------------------------------- GTSAM bundle adjustment
    calib_key = gtsam.symbol("K", 0)
    if config.get("optimize_K", False):
        calib_sigmas = [150, 150, 1e-1, 10, 10]  # fx, fy, cx, cy, s
        ba_graph, initial_estimate = build_gtsam_graph_for_calibration(landmarks, poses, K, root, calib_sigmas)
    else:
        ba_graph, initial_estimate = build_gtsam_graph_precalibrated(landmarks, poses, K, root)

    new_graph, new_initial_estimate, behind_by_camera = filter_graph(
        ba_graph, initial_estimate,
        calib_prior_noise=gtsam.noiseModel.Isotropic.Sigma(5, 1e-6),
        first_camera_prior=root,
    )
    log.info("Filtered graph size: %d factors (out of %d)", new_graph.size(), ba_graph.size())
    log.info("New initial estimate size: %d values (out of %d)", new_initial_estimate.size(), initial_estimate.size())
    log.info("Behind by camera: %s", dict(behind_by_camera))

    params = gtsam.LevenbergMarquardtParams()
    params.setVerbosity("Verbose")
    params.setMaxIterations(config.get("ba_max_iterations", 100))
    params.setRelativeErrorTol(config.get("ba_relative_error_tol", 1e-8))
    params.setAbsoluteErrorTol(config.get("ba_absolute_error_tol", 1e-8))
    optimizer = gtsam.LevenbergMarquardtOptimizer(new_graph, new_initial_estimate, params)

    log.info("Starting optimization...")
    with capture_native_stdout(logging.getLogger("sfm.gtsam")):
        result = optimizer.optimize()

    initial_error = ba_graph.error(initial_estimate)
    final_error = ba_graph.error(result)
    log.info("Initial error: %g", initial_error)
    log.info("Final error: %g", final_error)
    log.info("Ran for %d iterations", optimizer.iterations())
    log.info("Error reduction: %.5f%%", (initial_error - final_error) / initial_error * 100)

    new_poses = poses.copy()
    pose_displacements = []
    for i in range(num_images):
        key = gtsam.symbol("x", i)
        if result.exists(key):
            gtsam_pose = result.atPose3(key)
            Rcw = gtsam_pose.rotation().matrix()  # cam -> world
            C = gtsam_pose.translation()  # camera center in world
            new_poses[i] = (Rcw.T, -Rcw.T @ C)  # world -> cam
            pose_displacements.append(np.linalg.norm(poses[i][1] - C))
        else:
            log.warning("Pose for camera %d not found in optimized result. Using original pose.", i)

    new_landmarks = copy.deepcopy(landmarks)
    landmark_displacements = []
    for i, lm in enumerate(landmarks):
        key = gtsam.symbol("l", i)
        if result.exists(key):
            new_landmarks[i].position = result.atPoint3(key)
            landmark_displacements.append(np.linalg.norm(lm.position - new_landmarks[i].position))
        else:
            log.warning("Landmark %d not found in optimized result. Using original position.", i)

    calib = result.atCal3_S2(calib_key)
    new_K = np.array([
        [calib.fx(), calib.skew(), calib.px()],
        [0, calib.fy(), calib.py()],
        [0, 0, 1],
    ])
    log.info("Initial K =\n%s", K)
    log.info("Updated K =\n%s", new_K)
    log.info("Average pose displacement = %.3f", np.mean(pose_displacements))
    log.info("Average landmark displacement = %.3f", np.mean(landmark_displacements))

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(pose_displacements, bins=30)
    ax.set_title(f"Camera Pose Displacement After Bundle Adjustment ({len(pose_displacements)} cameras)")
    ax.set_xlabel("Displacement (world units)")
    ax.set_ylabel("Number of Cameras")
    plots.save(fig, "pose_displacement_histogram")

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(landmark_displacements, bins=30)
    ax.set_yscale("log")
    ax.set_title(f"Landmark Displacement After Bundle Adjustment ({len(landmark_displacements)} landmarks)")
    ax.set_xlabel("Displacement (world units)")
    ax.set_ylabel("Number of Landmarks (log scale)")
    plots.save(fig, "landmark_displacement_histogram")

    # ---------------------------------------------------------------- outputs
    save_ply_point_cloud(new_landmarks, ply_file_path)
    log.info("Saved point cloud to %s", ply_file_path)
    plot_point_cloud(new_landmarks, title=f"Point Cloud After Bundle Adjustment ({len(new_landmarks)} points)",
                     save_path=plots.path("point_cloud_after_BA", "html"), show=False)
    plot_cameras_and_points(new_landmarks, new_poses, title="Cameras and Tiepoints After Bundle Adjustment",
                            save_path=plots.path("cameras_and_points_after_BA", "html"), show=False)
    plot_reprojection_errors(new_landmarks, new_poses, new_K, title="After bundle adjustment",
                             save_path=plots.path("reprojection_errors_after_BA"), show=False)

    log.info("Run finished. Outputs in %s", out_dir)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the SfM pipeline on one image sequence.")
    p.add_argument("--config", "-c", required=True, help="Path to the YAML config file.")
    p.add_argument("--cache-dir", default=None,
                   help="Base cache directory (default: `cache_dir` in config, else ./cache).")
    p.add_argument("--backend", choices=["numpy", "jax"], default="jax", help="Backend for F-matrix RANSAC.")
    p.add_argument("--debug-pair", type=int, nargs=2, default=[11, 16], metavar=("I", "J"),
                   help="Image pair used for keypoint / raw-match debug plots.")
    p.add_argument("--check-pair", type=int, nargs=2, default=[1, 2], metavar=("I", "J"),
                   help="Image pair used for the F/E sanity check against OpenCV and the epipolar plot.")
    p.add_argument("--log-level", default="INFO", choices=["DEBUG", "INFO", "WARNING", "ERROR"])
    return p.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    args.run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    args.log_buffer = setup_logging(getattr(logging, args.log_level))
    try:
        run(args)
        return 0
    except Exception:
        log.exception("Run failed")
        # If we failed before the output directory existed, still keep the log.
        if any(h.get_name() == "buffer" for h in logging.getLogger().handlers):
            fallback = Path(f"sfm_{args.run_timestamp}.log")
            fallback.write_text(args.log_buffer.getvalue(), encoding="utf-8")
            sys.__stderr__.write(f"Log written to {fallback.resolve()}\n")
        return 1
    finally:
        sys.stdout.flush()
        sys.stdout = sys.__stdout__
        logging.shutdown()


if __name__ == "__main__":
    sys.exit(main())
