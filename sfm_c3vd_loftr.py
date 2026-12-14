"""Structure-from-Motion pipeline (script version of v0.ipynb).

Pipeline:
    1. Load config + images; group images into cameras and set up K per camera (cameras.py)
    2. Select image pairs (exhaustive / retrieval / sequential) and match them; features and
       matches stream into a resumable HDF5 cache (matching.py)
    3. F-RANSAC per pair, drop epipolar outliers (cached; independent of K)
    4. E / relative pose per pair from F and each image's K, view graph, feature tracks
    5. Incremental global pose recovery (PnP + triangulation, optional local / global BA)
    6. Final bundle adjustment with GTSAM (optionally refining one K per camera)
    7. Save point cloud (.ply), cameras (poses + K: .json, .npz, COLMAP text), debug plots
       and a timestamped log to outputs/<run hash>/

Usage:
    python sfm_c3vd_loftr.py --config config/c3vd/c3vd_desc_t4_a_loftr_med.yaml

Low-memory copy of sfm.py, written for C3VD + LoFTR (60 frames, exhaustive pairs, ~240k points,
~2.9M observations), which was OOM-killed at the final bundle adjustment on a 31 GB machine.
Results otherwise match sfm.py. Differences:
    * Large intermediates are deleted as soon as they are no longer needed (matching debug data,
      view graph, the incremental-recovery result, the final-BA observation index), followed by
      gc.collect() and glibc malloc_trim() so the freed memory goes back to the OS.
    * Every BA inside the incremental recovery is followed by the same release, so GTSAM's
      allocations do not pile up over the ~60 registration rounds; glibc arenas are capped at 2.
    * The final BA uses at most --final-ba-max-obs observations (default 1.5M; 0 = no cap). Above
      the cap a random (seeded) subset of landmarks refines the cameras; every other landmark
      is then re-triangulated (multi-view DLT) from the refined cameras, and the new position
      is kept only if it reprojects no worse than the old one.
    * Process RSS and peak RSS are logged at each memory checkpoint.
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import logging
import os
import sys
import tempfile
from contextlib import contextmanager
from datetime import datetime
from io import StringIO
from pathlib import Path

# jax (F-RANSAC) would otherwise grab 75% of the GPU at its first use, leaving too little for
# torch (LoFTR / SuperPoint / retrieval) in the same process. Must be set before jax is imported.
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")

import matplotlib

matplotlib.use("Agg")  # never open windows; every figure is saved to disk

import cv2
import networkx as nx
import numpy as np
from matplotlib import pyplot as plt
from tqdm import tqdm

import fund_mat_xp as fx
from camera_io import save_reconstruction
from cameras import build_camera_rig
from detectors.presets import DETECTOR_SECTIONS
from config_io import ImageSequence, hash_config, load_config, load_images_from_sequence, output_path
from fund_mat import essential_from_fundamental, recover_pose
from fund_mat_xp import estimate_F_ransac
from geometry import _reprojection_errors, epipolar_error_px, recover_global_poses, rot_angle_deg
from landmarks import assign_landmark_colors
from matching import MatchStore, run_matching, select_pairs, verified_pairs, verify_pairs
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

# ---------------------------------------------------------------- memory helpers
try:
    _LIBC = ctypes.CDLL("libc.so.6")
    _LIBC.mallopt(-8, 2)   # M_ARENA_MAX = 2: fewer per-thread heaps that hold on to freed memory
except OSError:            # not glibc: the helpers below just skip the trim
    _LIBC = None


def _rss_gb():
    """(current RSS, peak RSS) of this process in GB, from /proc/self/status."""
    vals = {}
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith(("VmRSS:", "VmHWM:")):
                    key, kb = line.split()[:2]
                    vals[key] = int(kb) / 1024 ** 2
    except OSError:
        pass
    return vals.get("VmRSS:", float("nan")), vals.get("VmHWM:", float("nan"))


def release_memory(label=None):
    """Collect garbage and hand freed heap pages back to the OS; log RSS when labelled."""
    gc.collect()
    if _LIBC is not None:
        _LIBC.malloc_trim(0)
    if label:
        rss, peak = _rss_gb()
        log.info("[memory] %s: RSS %.2f GB (peak %.2f GB)", label, rss, peak)


def _patch_incremental_ba():
    """Release memory after every bundle_adjust call made inside recover_global_poses.

    geometry.recover_global_poses imports incremental_ba.bundle_adjust at call time, so replacing
    the module attribute is enough; geometry.py itself is not changed.
    """
    import incremental_ba

    if getattr(incremental_ba.bundle_adjust, "_releases_memory", False):
        return
    original = incremental_ba.bundle_adjust

    def bundle_adjust_then_release(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        finally:
            label = str(kwargs.get("label", ""))
            # Report RSS after the global BAs (the large ones); local BAs just trim silently.
            release_memory(f"after {label}" if "global" in label.lower() else None)

    bundle_adjust_then_release._releases_memory = True
    incremental_ba.bundle_adjust = bundle_adjust_then_release


def _retriangulate(lms, poses, K_img, max_error):
    """Re-triangulate landmarks from fixed (already refined) cameras with batched N-view DLT.

    Each landmark's new position is kept only if it is in front of every observing camera and
    its RMS reprojection error is no larger than that of its current position. Positions are
    updated in place. Returns (number updated, list of displacements of the updated ones).
    """
    groups = {}
    for lm in lms:
        cams = [c for c in lm.keypoints if c in poses]
        if len(cams) >= 2:
            groups.setdefault(len(cams), []).append((lm, cams))
    P_of = {c: K_img[c] @ np.hstack([np.asarray(poses[c][0], float), np.asarray(poses[c][1], float).reshape(3, 1)])
            for c in poses}
    n_updated, displacements = 0, []
    for k, items in groups.items():
        P = np.stack([np.stack([P_of[c] for c in cams]) for _, cams in items])             # (n, k, 3, 4)
        uv = np.stack([np.stack([np.asarray(lm.keypoints[c], float).reshape(2) for c in cams])
                       for lm, cams in items])                                             # (n, k, 2)
        X_old = np.stack([np.asarray(lm.position, float).reshape(3) for lm, _ in items])  # (n, 3)
        A = np.concatenate([uv[..., 0:1] * P[:, :, 2] - P[:, :, 0],
                            uv[..., 1:2] * P[:, :, 2] - P[:, :, 1]], axis=1)                # (n, 2k, 4)
        h = np.linalg.svd(A)[2][:, -1]                                                     # (n, 4)
        with np.errstate(divide="ignore", invalid="ignore"):
            X_new = h[:, :3] / h[:, 3:4]

        def rms_and_front(X):
            proj = np.einsum("nkij,nj->nki", P, np.concatenate([X, np.ones((len(X), 1))], axis=1))
            depth = proj[..., 2]
            with np.errstate(divide="ignore", invalid="ignore"):
                err = np.linalg.norm(proj[..., :2] / depth[..., None] - uv, axis=2)
            return np.sqrt(np.mean(err ** 2, axis=1)), np.all(depth > 0, axis=1), err.max(axis=1)

        rms_old, _, _ = rms_and_front(X_old)
        rms_new, front_new, max_new = rms_and_front(X_new)
        accept = (np.isfinite(rms_new) & front_new & (max_new < max_error)
                  & ~(rms_new > rms_old))   # NaN-safe: also accepts when the old position is invalid
        for (lm, _), x_new, x_old, ok in zip(items, X_new, X_old, accept):
            if ok:
                lm.position = x_new
                displacements.append(float(np.linalg.norm(x_new - x_old)))
                n_updated += 1
        del P, uv, A, h, X_new, X_old
    return n_updated, displacements

# Config keys that only affect steps after matching / F-RANSAC. They are left out of the match
# cache key, so changing them reuses the cached matches (the output folder still changes).
DOWNSTREAM_KEYS = (
    "pose_recovery", "require_all_cameras", "camera", "K", "optimize_K",
    "reprojection_error", "min_pnp_points", "min_triangulation_angle_deg",
    "ba_max_iterations", "ba_relative_error_tol", "ba_absolute_error_tol",
    "track_min_confidence", "output_dir", "max_plot_points", "depth",
)


# --------------------------------------------------------------------------------------
# Dataset loaders (sfm-learned-keypoints/src/loaders)
# --------------------------------------------------------------------------------------
DEFAULT_LOADERS_SRC = Path(__file__).resolve().parent / "sfm-learned-keypoints" / "src"


def import_loaders(src_dir=None):
    """Import the dataset loader package from sfm-learned-keypoints/src (or `src_dir`)."""
    src_dir = Path(src_dir or DEFAULT_LOADERS_SRC).expanduser().resolve()
    if not (src_dir / "loaders" / "__init__.py").exists():
        raise FileNotFoundError(f"Dataset loaders not found in {src_dir}")
    if str(src_dir) not in sys.path:
        sys.path.insert(0, str(src_dir))
    import loaders
    return loaders


def load_dataset_scene(config: dict):
    """
    Load the scene named in the config's `dataset` section, preparing it from raw data if needed:

        dataset:
          name: eth3d            # eth3d | phototourism | aachen | squid | c3vd
          scene: courtyard
          condition: clean       # clean | sub50 | sweep_clean | dark_1 | blur_2 | noise_3 | lowres_1 ...
          env: local             # local | colab | auto
          data_root: null        # raw datasets folder (default: <project>/data locally)
          prepared_root: null    # prepared scenes folder (default: <project>/data_prepared locally)
          prepare: true          # prepare the scene from raw data if it is not prepared yet
          prepare_args: {}       # e.g. {n_images: 60} for phototourism
    """
    ds = config["dataset"]
    loaders = import_loaders(ds.get("loaders_src"))
    # Relative paths are relative to project_dir, like the config's other paths.
    paths = {k: Path(config["project_dir"]) / Path(ds[v]).expanduser()
             for k, v in (("data_root", "data_root"), ("prepared", "prepared_root"), ("tmp", "tmp_dir"))
             if ds.get(v)}
    settings = loaders.configure(ds.get("env", "auto"), **paths)
    log.info("Dataset loaders: env=%s, raw data=%s, prepared=%s",
             settings["env"], settings["data_root"], settings["prepared"])
    return loaders.load_scene(ds["name"], ds["scene"], ds.get("condition", "clean"),
                              prepare=ds.get("prepare", True), **(ds.get("prepare_args") or {}))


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


def valid_pair(pair, num_images, fallback):
    i, j = pair
    if 0 <= i < j < num_images:
        return i, j
    log.warning("Debug pair %s is out of range for %d images; using %s instead.", pair, num_images, fallback)
    return fallback


CONFIG_HASH_REGISTRY = Path(__file__).resolve().parent / "config_hashes.tsv"
_REGISTRY_HEADER = (
    "# Config file -> output hash. APPEND-ONLY: never edit or delete lines.\n"
    "# sfm.py appends a line whenever it runs a (config, hash) pair that is not listed yet.\n"
    "# The same config can map to several hashes: editing the YAML changes the hash.\n"
    "# Since the multi-camera / scalable-matching update, hash = outputs/<hash> (full config) and\n"
    "# the note says 'cache <hash>' (match cache, shared by configs that differ only downstream).\n"
    "# Columns (tab-separated): timestamp\tconfig\thash\tnote\n"
)


def record_config_hash(config_path, config_hash, registry: Path = CONFIG_HASH_REGISTRY, note: str = "") -> bool:
    """Append `config -> hash` to the registry unless that pair is already listed.

    The file is only ever opened in append mode, so existing lines are never changed.
    Returns True if a line was added.
    """
    path = Path(config_path).resolve()
    try:
        name = path.relative_to(registry.parent).as_posix()
    except ValueError:
        name = str(path)
    if registry.exists():
        for line in registry.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            if not line.startswith("#") and len(parts) >= 3 and parts[1] == name and parts[2] == config_hash:
                return False
    is_new = not registry.exists()
    with open(registry, "a", encoding="utf-8") as f:
        if is_new:
            f.write(_REGISTRY_HEADER)
        f.write(f"{datetime.now():%Y-%m-%d %H:%M:%S}\t{name}\t{config_hash}\t{note}\n")
    return True


def _keypoints(pts):
    return [cv2.KeyPoint(x=float(x), y=float(y), size=3.0) for x, y in np.asarray(pts).reshape(-1, 2)]


def _subsample(landmarks, max_points, seed=0):
    """At most max_points landmarks, for interactive HTML plots (the PLY keeps every point)."""
    if not max_points or len(landmarks) <= max_points:
        return landmarks
    idx = np.random.default_rng(seed).choice(len(landmarks), int(max_points), replace=False)
    return [landmarks[i] for i in sorted(idx)]


def _center(pose):
    R, t = pose
    return -np.asarray(R).T @ np.asarray(t).reshape(3)


def run(args) -> None:
    # ---------------------------------------------------------------- configuration
    config = load_config(args.config)
    scene = None
    if config.get("dataset"):
        # Load (and prepare if needed) before hashing, so the cache key names the scene.
        scene = load_dataset_scene(config)
        config["sequence_name"] = scene.sequence_name
    seq_name = config["sequence_name"]
    detector_type = config["detector"]
    detector_section = DETECTOR_SECTIONS[detector_type]
    base_cache_dir = args.cache_dir or config.get("cache_dir", "cache")

    # Two hashes: the cache key covers only what the matches depend on (detector, images,
    # pair selection, F-RANSAC), so changing K, camera grouping, pose recovery or BA settings
    # reuses the cached matches. The output folder is keyed by the full config, so runs with
    # different downstream settings never overwrite each other.
    run_hash = hashlib.md5(json.dumps(config, sort_keys=True, default=str).encode()).hexdigest()
    match_config = {k: v for k, v in config.items() if k not in DOWNSTREAM_KEYS}
    cache_dir, match_hash = hash_config(match_config, base_cache_dir)
    out_dir = Path(config["output_dir"]) / run_hash
    config["output_dir"] = out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(
        {"config_file": str(Path(args.config).resolve()), "match_cache": str(cache_dir), "config": config},
        indent=2, default=str))

    log_path = out_dir / f"sfm_{args.run_timestamp}.log"
    attach_log_file(log_path, args.log_buffer)
    log.info("Run started with config %s", Path(args.config).resolve())
    log.info("Log file: %s", log_path)
    try:
        added = record_config_hash(args.config, run_hash, note=f"cache {match_hash}")
        log.info("Run hash %s (match cache %s) %s %s", run_hash, match_hash,
                 "added to" if added else "already listed in", CONFIG_HASH_REGISTRY)
    except OSError as e:  # never fail a run over the registry
        log.warning("Could not update %s: %s", CONFIG_HASH_REGISTRY, e)
    log.info("Feature quality: %s -> %s settings: %s",
             config["feature_quality"], detector_section, config[detector_section])

    tracks_file_path = output_path(config, "feature_tracks", seq_name, detector_type)
    ply_file_path = output_path(config, "point_cloud", seq_name, detector_type)
    plots = PlotSaver(out_dir)
    max_plot_points = int(config.get("max_plot_points", 200_000))

    log.info("Output directory: %s", out_dir)
    log.info("Cache directory: %s", cache_dir)

    # ---------------------------------------------------------------- images
    if scene is not None:
        image_dir = scene.image_dir
        names, paths = list(scene.image_names), list(scene.image_paths)
        log.info("Dataset %s / scene %s / condition %s: %d images from %s",
                 scene.dataset, scene.scene, scene.condition, len(paths), image_dir)
        log.info("Ground-truth poses: %s", f"{len(scene.gt_poses)} images" if scene.has_gt else "none")
    else:
        imgs_dir = config["data_root"] / config["dataset_name"]
        log.info("Reading sequence from %s", imgs_dir)
        image_dir = imgs_dir / seq_name / config["paths"]["image_subdirectory"]
        paths = load_images_from_sequence(image_dir, config).paths
        names = [Path(p).relative_to(image_dir).as_posix() for p in paths]
    images = ImageSequence(paths)
    num_images = len(images)
    if num_images < 2:
        raise RuntimeError(f"Need at least 2 images, found {num_images} in {image_dir}")

    sample_idx = min(4, num_images - 1)
    fig, ax = plt.subplots(figsize=(8, 8))
    show_image(ax, images[sample_idx], f"Sample input image {sample_idx} ({seq_name})")
    plots.save(fig, "sample_image")

    # ---------------------------------------------------------------- cameras / intrinsics
    rig = build_camera_rig(config, names, paths, scene)
    rig.log_summary()

    # ---------------------------------------------------------------- pair selection + matching
    match_cfg = dict(config.get("matching") or {})
    is_video = bool(scene is not None and scene.info.get("single_camera"))
    pairs = select_pairs(match_cfg, names, images, cache_dir, sequential_hint=is_video)
    if not pairs:
        raise RuntimeError("No image pairs were selected for matching.")
    store = MatchStore(Path(cache_dir) / f"matches_{detector_type}_{seq_name}.h5", names)
    if any(not store.has_matches(*p) for p in pairs):
        log.info("Using detector type: %s", detector_type)
        detector = build_detector(config, detector_type)
        run_matching(detector_type, detector, images, rig.sizes, pairs, store)
        del detector
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass
    else:
        log.info("All %d pairs found in the match cache %s", len(pairs), store.path)

    backend = args.backend
    fx.set_backend(backend)
    min_inliers = config.get("min_F_inliers", 10)
    f_thresh = config.get("F_ransac_threshold", 3.0)
    verify_pairs(store, pairs, backend, f_thresh, min_inliers, batch=int(match_cfg.get("verify_batch", 512)))

    raw_counts = {p: store.num_matches(*p) for p in pairs}
    inlier_counts = {p: store.num_inliers(*p) for p in pairs}
    n_verified = sum(1 for v in inlier_counts.values() if v > 0)
    log.info("Raw matches: %d over %d pairs; %d pairs pass F verification with %d inliers",
             sum(raw_counts.values()), len(pairs), n_verified, sum(inlier_counts.values()))

    # ---------------------------------------------------------------- matching debug plots
    pair_set = set(pairs)
    dbg = valid_pair(tuple(args.debug_pair), num_images, (0, 1))
    if dbg not in pair_set or raw_counts.get(dbg, 0) == 0:
        dbg = max(raw_counts, key=raw_counts.get)
        log.info("Debug pair %s was not matched; using the pair with most matches %s instead.",
                 tuple(args.debug_pair), dbg)
    idx1, idx2 = dbg
    p_a, p_b, _ = store.get_matches(idx1, idx2)
    kp_img = store.get_features(idx1)[0] if store.has_features(idx1) else p_a
    log.info("Debug pair (%d, %d): %d keypoints on image %d, %d matches", idx1, idx2, len(kp_img), idx1, len(p_a))
    fig, ax = plt.subplots(figsize=(10, 10))
    show_image(ax, draw_keypoints_on_image(images[idx1], _keypoints(kp_img), color=(255, 0, 0)),
               f"{detector_type} keypoints on image {idx1} ({len(kp_img)} keypoints)")
    plots.save(fig, f"keypoints_img{idx1}")
    draw_matches(images[idx1], _keypoints(p_a), images[idx2], _keypoints(p_b),
                 [cv2.DMatch(k, k, 0.0) for k in range(len(p_a))], showKeypoints=True,
                 title=f"Raw {detector_type} matches: image {idx1} (left) vs image {idx2} (right)",
                 save_path=plots.path(f"raw_matches_{idx1}_{idx2}"), show=False)

    for counts, title, label, name in (
            (raw_counts, "Raw Match Count Matrix (unmatched pairs = 0)", "log10(Match Count + 1)", "raw_match_count_matrix"),
            (inlier_counts, "F-RANSAC Inlier Count Matrix", "log10(Inlier Count + 1)", "F_inlier_count_matrix")):
        mat = np.zeros((num_images, num_images), dtype=np.float32)
        for (i, j), c in counts.items():
            mat[i, j] = mat[j, i] = np.log10(c + 1)
        plot_matrix_and_histogram(mat, title=title, scale_label=label, xlabel="Image Index (Column)",
                                  ylabel="Image Index (Row)", save_path=plots.path(name), show=False)
    del p_a, p_b, kp_img, mat, raw_counts, pair_set
    plt.close("all")

    # ---------------------------------------------------------------- single-pair sanity check vs OpenCV
    try:
        c1, c2 = valid_pair(tuple(args.check_pair), num_images, (0, 1))
        if store.get_verified(c1, c2) is None:
            c1, c2 = max(inlier_counts, key=inlier_counts.get)
        pts1, pts2, _ = store.get_matches(c1, c2)
        pts1, pts2 = np.float64(pts1), np.float64(pts2)
        K1, K2 = rig.K(c1), rig.K(c2)
        F, inliers = estimate_F_ransac(pts1, pts2, thresh=1.0)
        E = essential_from_fundamental(F, K1, K2)
        R, t, n_front = recover_pose(E, pts1[inliers], pts2[inliers], K1, K2)

        log.info("Sanity check pair (%d, %d): matches: %d, F inliers (1 px): %d", c1, c2, len(pts1), inliers.sum())
        log.info("rank(F) = %d  det(F) = %g", np.linalg.matrix_rank(F, tol=1e-8), np.linalg.det(F))
        log.info("E singular values: %s", np.linalg.svd(E)[1])
        log.info("R =\n%s\nt = %s\n%d/%d points in front of both cameras", R, t, n_front, inliers.sum())
        log.info("median Sampson error (inliers) [px]: %.4f",
                 np.median(epipolar_error_px(F, pts1[inliers], pts2[inliers])))

        F_cv, mask_cv = cv2.findFundamentalMat(pts1, pts2, cv2.FM_RANSAC, 1.0, 0.999)
        # Normalized coordinates, so the check also works for two different cameras.
        n1 = cv2.undistortPoints(pts1.reshape(-1, 1, 2), K1, None)
        n2 = cv2.undistortPoints(pts2.reshape(-1, 1, 2), K2, None)
        f_mean = 0.25 * (K1[0, 0] + K1[1, 1] + K2[0, 0] + K2[1, 1])
        E_cv, mask_E = cv2.findEssentialMat(n1, n2, np.eye(3), cv2.RANSAC, 0.999, 1.0 / f_mean)
        _, R_cv, t_cv, _ = cv2.recoverPose(E_cv[:3], n1, n2, np.eye(3), mask=mask_E)
        log.info("--- vs OpenCV ---")
        log.info("F inliers (ours / cv2): %d / %d", inliers.sum(), int(mask_cv.sum()))
        log.info("median Sampson error of cv2 F on our inliers [px]: %.4f",
                 np.median(epipolar_error_px(F_cv[:3], pts1[inliers], pts2[inliers])))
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
    # Free the sanity-check arrays (rebinding works even if the check failed before creating them).
    pts1 = pts2 = inliers = n1 = n2 = e1 = e2 = mask_cv = mask_E = None
    del inlier_counts
    plt.close("all")
    release_memory("after matching and sanity check")

    # ---------------------------------------------------------------- relative poses, view graph, tracks
    # E and (R, t) depend on K, so they are computed here from the cached F and inliers.
    view_graph = nx.DiGraph()
    view_graph.add_nodes_from(range(num_images))
    tracker = PointTracker()
    for i, j, p_i, p_j, sc, F_ij in tqdm(verified_pairs(store, pairs), total=n_verified,
                                         desc="Relative poses + tracks"):
        Ki, Kj = rig.K(i), rig.K(j)
        E_ij = essential_from_fundamental(F_ij, Ki, Kj)
        R_ij, t_ij, _ = recover_pose(E_ij, np.float64(p_i), np.float64(p_j), Ki, Kj)   # x_j = R x_i + t
        w = len(p_i)
        view_graph.add_edge(i, j, R=R_ij, t=t_ij, weight=w)
        view_graph.add_edge(j, i, R=R_ij.T, t=-R_ij.T @ t_ij, weight=w)  # reverse edge
        tracker.add_matches(i, j, p_i, p_j, sc)
    store.close()
    log.info("Visibility graph: %d nodes, %d directed edges, %d isolated images",
             view_graph.number_of_nodes(), view_graph.number_of_edges(),
             sum(1 for v in view_graph.nodes if view_graph.degree(v) == 0))

    tracks, track_freq = tracker.build_tracks(min_confidence=config["track_min_confidence"])
    log.info("Built %d feature tracks from %d verified matches; lengths: %s",
             len(tracks), tracker.num_matches(), dict(sorted(track_freq.items())))
    del tracker
    save_tracks(tracks, tracks_file_path)
    log.info("Saved feature tracks to %s", tracks_file_path)

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(list(track_freq.keys()), list(track_freq.values()))
    ax.set_yscale("log")
    ax.set_xlabel("Track Length (number of images observing the point)")
    ax.set_ylabel("Number of Tracks (log scale)")
    ax.set_title(f"Feature Track Length Distribution ({len(tracks)} tracks)")
    plots.save(fig, "track_length_histogram")

    landmarks = []
    for track in tracks:
        if len(track) >= 2:
            lm = Tiepoint()
            lm.id = len(landmarks)
            lm.keypoints.update(track)
            landmarks.append(lm)
    del tracks
    log.info("Built %d landmarks; total observations %d", len(landmarks),
             sum(k * v for k, v in track_freq.items()))
    del track_freq
    plt.close("all")
    landmarks = assign_landmark_colors(landmarks, images)
    release_memory("after building tracks and landmarks")

    # ---------------------------------------------------------------- global pose recovery
    reproj_limit = config.get("reprojection_error", 8.0)
    min_pnp_points = config.get("min_pnp_points", 6)
    min_tri_angle = config.get("min_triangulation_angle_deg", 1.0)

    # Seed-pair selection, retries and optional local/global BA: see `pose_recovery` in the config.
    pose_opts = dict(config.get("pose_recovery") or {})
    _patch_incremental_ba()   # gc + malloc_trim after every local / global BA
    max_result = recover_global_poses(
        view_graph, rig.K_per_image(), landmarks,
        reprojection_error=reproj_limit,
        min_pnp_points=min_pnp_points,
        min_triangulation_angle_deg=min_tri_angle,
        camera_of=rig.camera_of_dict(),
        K_sigmas=rig.prior_sigmas(),
        refine_K_in_global_ba=rig.refine_in_global_ba,
        **pose_opts,
    )
    del view_graph   # only needed for registration
    release_memory("after incremental pose recovery")
    if rig.refine_in_global_ba:
        for gi, g in enumerate(rig.groups):
            rig.set_K(gi, max_result["K"][g.images[0]])
    root, seed_b = max_result["seed"]  # root = gauge camera (identity pose), fixed in the final BA
    poses = max_result["poses"]
    unposed = list(max_result["unposed"])
    if len(poses) < num_images:
        msg = f"Registered {len(poses)}/{num_images} cameras"
        if config.get("require_all_cameras", False):
            raise RuntimeError(msg + f"; unposed: {unposed} (require_all_cameras is set)")
        log.warning("%s. Continuing with the registered cameras only.", msg)
    log.info("Seed pair %s: %d cameras registered.", max_result["seed"], len(poses))

    # Keep triangulated landmarks, and only their observations in posed cameras within the limit.
    K_img = rig.K_per_image()
    kept, deleted_obs = [], 0
    for lm in landmarks:
        pos = max_result["points"].get(lm.id)
        if pos is None:
            continue
        lm.position = np.asarray(pos, dtype=float)
        for cam, uv in list(lm.keypoints.items()):
            e = (_reprojection_errors(K_img[cam], poses[cam], lm.position[None], np.asarray(uv, float)[None])[0]
                 if cam in poses else np.inf)
            if not e < reproj_limit:  # also catches inf (behind camera / unposed)
                del lm.keypoints[cam]
                deleted_obs += 1
        if len(lm.keypoints) >= 2:
            kept.append(lm)
    log.info("Cleaned landmarks: %d / %d triangulated remain; deleted %d observations "
             "(unposed camera or reprojection error over %.1f px).",
             len(kept), len(max_result["points"]), deleted_obs, reproj_limit)
    landmarks = kept
    # The incremental result (its own copy of every point, the K map, the history) is no longer
    # needed: the positions now live in the landmarks.
    del kept, max_result
    release_memory("after cleaning landmarks")

    plot_reprojection_errors(landmarks, poses, K_img, title="Before bundle adjustment",
                             save_path=plots.path("reprojection_errors_before_BA"), show=False)
    plot_point_cloud(_subsample(landmarks, max_plot_points),
                     title=f"Point Cloud Before Bundle Adjustment ({len(landmarks)} points)",
                     save_path=plots.path("point_cloud_before_BA", "html"), show=False)

    # ---------------------------------------------------------------- final bundle adjustment (GTSAM)
    from incremental_ba import bundle_adjust

    # Observation cap: above it, a seeded random subset of landmarks refines the cameras and the
    # rest are re-triangulated from the refined cameras afterwards (see _retriangulate).
    total_obs = sum(len(lm.keypoints) for lm in landmarks)
    max_obs = int(args.final_ba_max_obs)
    if max_obs > 0 and total_obs > max_obs:
        order = np.random.default_rng(0).permutation(len(landmarks))
        in_ba = np.zeros(len(landmarks), dtype=bool)
        budget = 0
        for k in order:
            n = len(landmarks[k].keypoints)
            if budget + n > max_obs:
                continue
            in_ba[k] = True
            budget += n
        ba_landmarks = [lm for lm, b in zip(landmarks, in_ba) if b]
        rest_landmarks = [lm for lm, b in zip(landmarks, in_ba) if not b]
        del order, in_ba
        log.info("Final BA observation cap %d: %d observations in total, so %d of %d landmarks (%d observations) "
                 "go into the BA; the other %d are re-triangulated from the refined cameras.",
                 max_obs, total_obs, len(ba_landmarks), len(landmarks), budget, len(rest_landmarks))
    else:
        ba_landmarks, rest_landmarks = landmarks, []

    points = {lm.id: lm.position for lm in ba_landmarks}
    obs, lm_obs = {}, {}
    for lm in ba_landmarks:
        for cam, uv in lm.keypoints.items():
            obs.setdefault(cam, {})[lm.id] = np.asarray(uv, dtype=float)
            lm_obs.setdefault(lm.id, []).append(cam)
    release_memory("before final bundle adjustment")
    log.info("Final bundle adjustment: %d cameras, %d points, K %s (%d group(s))", len(poses), len(points),
             "refined" if rig.optimize else "fixed", len(rig.groups))
    ba = bundle_adjust(
        K_img, poses, points, obs,
        variable_cams=[c for c in poses if c != root], fixed_cams=[root],
        range_pair=(root, seed_b) if seed_b in poses else None,   # pins the scale
        max_iterations=config.get("ba_max_iterations", 100),
        relative_tol=config.get("ba_relative_error_tol", 1e-8),
        absolute_tol=config.get("ba_absolute_error_tol", 1e-8),
        max_obs_error=reproj_limit,
        huber_k=pose_opts.get("ba_huber", 1.345),
        label="Final bundle adjustment",
        lm_obs=lm_obs,
        optimize_K=rig.optimize,
        camera_of=rig.camera_of_dict(),
        K_sigmas=rig.prior_sigmas(),
    )
    # The BA's inputs are no longer needed; free them before anything else is allocated.
    del points, obs, lm_obs, ba_landmarks
    release_memory("after final bundle adjustment")
    new_poses = dict(poses)
    pose_displacements, landmark_displacements = [], []
    ba_stats = None
    if ba is None:
        log.warning("Final bundle adjustment did not improve the reconstruction; keeping the pre-BA estimate.")
    else:
        ba_poses, ba_points, ba_stats = ba
        for c, p in ba_poses.items():
            pose_displacements.append(float(np.linalg.norm(_center(p) - _center(poses[c]))))
            new_poses[c] = p
        for lm in landmarks:
            if lm.id in ba_points:
                landmark_displacements.append(float(np.linalg.norm(ba_points[lm.id] - lm.position)))
                lm.position = ba_points[lm.id]
        del ba, ba_poses, ba_points
        for gi, Kg in (ba_stats.get("K") or {}).items():
            rig.set_K(gi, Kg)
        log.info("Error %.6g -> %.6g in %d iterations (%.2f%% reduction)", ba_stats["initial_error"],
                 ba_stats["final_error"], ba_stats["iterations"],
                 100.0 * (ba_stats["initial_error"] - ba_stats["final_error"]) / max(ba_stats["initial_error"], 1e-12))
        log.info("Average camera-centre displacement = %.4f, average landmark displacement = %.4f",
                 np.mean(pose_displacements) if pose_displacements else 0.0,
                 np.mean(landmark_displacements) if landmark_displacements else 0.0)
    for g in rig.groups:
        if not np.allclose(g.K, g.K_initial):
            log.info("Camera %s: K initial\n%s\nrefined\n%s", g.name, g.K_initial, g.K)
    K_img = rig.K_per_image()

    if rest_landmarks:
        if ba_stats is None:
            log.info("Final BA kept the pre-BA cameras, so the %d landmarks outside it keep their positions.",
                     len(rest_landmarks))
        else:
            n_upd, disp = _retriangulate(rest_landmarks, new_poses, K_img, reproj_limit)
            landmark_displacements.extend(disp)
            log.info("Re-triangulated the %d landmarks outside the final BA: %d moved to the new DLT position, "
                     "%d kept their position (DLT was not better); mean displacement %.4f",
                     len(rest_landmarks), n_upd, len(rest_landmarks) - n_upd, float(np.mean(disp)) if disp else 0.0)
            ba_stats["points_in_ba"] = ba_stats["points"]
            ba_stats["points_retriangulated"] = n_upd
            ba_stats["observation_cap"] = max_obs
            del disp
        release_memory("after re-triangulation")
    del rest_landmarks

    if pose_displacements:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(pose_displacements, bins=30)
        ax.set_title(f"Camera-Centre Displacement After Bundle Adjustment ({len(pose_displacements)} cameras)")
        ax.set_xlabel("Displacement (world units)")
        ax.set_ylabel("Number of Cameras")
        plots.save(fig, "pose_displacement_histogram")
    if landmark_displacements:
        fig, ax = plt.subplots(figsize=(8, 5))
        ax.hist(landmark_displacements, bins=30)
        ax.set_yscale("log")
        ax.set_title(f"Landmark Displacement After Bundle Adjustment ({len(landmark_displacements)} landmarks)")
        ax.set_xlabel("Displacement (world units)")
        ax.set_ylabel("Number of Landmarks (log scale)")
        plots.save(fig, "landmark_displacement_histogram")

    # ---------------------------------------------------------------- outputs
    save_ply_point_cloud(landmarks, ply_file_path)
    log.info("Saved point cloud (%d points) to %s", len(landmarks), ply_file_path)
    save_reconstruction(
        out_dir, seq_name, detector_type, rig, paths, new_poses, landmarks,
        gt_poses=scene.gt_poses if scene is not None and scene.has_gt else None,
        gt_K=scene.K_per_image if scene is not None else None,
        extra={"seed": [int(root), int(seed_b)], "unposed": [names[c] for c in unposed],
               "num_pairs_matched": len(pairs), "num_pairs_verified": n_verified,
               "match_cache": str(cache_dir), "run_hash": run_hash,
               "final_ba": {k: v for k, v in (ba_stats or {}).items() if k != "K"}},
    )
    plot_point_cloud(_subsample(landmarks, max_plot_points),
                     title=f"Point Cloud After Bundle Adjustment ({len(landmarks)} points)",
                     save_path=plots.path("point_cloud_after_BA", "html"), show=False)
    plot_cameras_and_points(_subsample(landmarks, max_plot_points), new_poses,
                            title="Cameras and Tiepoints After Bundle Adjustment",
                            save_path=plots.path("cameras_and_points_after_BA", "html"), show=False)
    plot_reprojection_errors(landmarks, new_poses, K_img, title="After bundle adjustment",
                             save_path=plots.path("reprojection_errors_after_BA"), show=False)

    log.info("Run finished. Outputs in %s", out_dir)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Run the SfM pipeline on one image sequence.")
    p.add_argument("--config", "-c", required=True, help="Path to the YAML config file.")
    p.add_argument("--cache-dir", default=None,
                   help="Base cache directory (default: `cache_dir` in config, else ./cache).")
    p.add_argument("--backend", choices=["numpy", "jax"], default="jax", help="Backend for F-matrix RANSAC.")
    p.add_argument("--debug-pair", type=int, nargs=2, default=[11, 16], metavar=("I", "J"),
                   help="Image pair used for keypoint / raw-match debug plots (falls back to the "
                        "best-matched pair if this pair was not matched).")
    p.add_argument("--check-pair", type=int, nargs=2, default=[1, 2], metavar=("I", "J"),
                   help="Image pair used for the F/E sanity check against OpenCV and the epipolar plot.")
    p.add_argument("--final-ba-max-obs", type=int, default=1_500_000,
                   help="Most observations used by the final bundle adjustment (0 = no cap). Above it, a "
                        "random subset of landmarks refines the cameras and the rest are re-triangulated.")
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
