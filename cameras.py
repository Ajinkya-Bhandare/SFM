"""Camera intrinsics and camera groups, so one reconstruction can mix several cameras.

Every image belongs to one *camera group*. Images in a group share one intrinsic matrix K
(one physical camera at one resolution), and the final bundle adjustment refines one K per
group when `optimize` is on.

Config (every key is optional):

    camera:
      grouping: auto        # auto | single | per_image | by_folder | by_size | dataset
      intrinsics: auto      # auto | config | dataset | guess
      f_scale: 1.2          # guess: f = f_scale * max(width, height), principal point at the centre
      optimize: auto        # true | false | auto (= true when any group's K is a guess)
      refine_in_global_ba: false   # also refine K in the global BAs during registration
      prior_sigmas: null    # [fx, fy, skew, cx, cy] in px for the K prior when optimizing
      cameras:              # K per camera; see below
        default:            # used by every group that has no entry of its own
          K: [[fx, 0, cx], [0, fy, cy], [0, 0, 1]]
        cam0:
          images: ["cam0/*", "left_*.png"]   # fnmatch patterns on image names (or image indices)
          fx: 1000.0        # instead of K: fx [fy] cx cy [skew]
          cx: 640.0
          cy: 360.0
          size: [1280, 720] # resolution K refers to; K is scaled to the real image size

grouping (for images not claimed by a `cameras.<name>.images` pattern):
    single     one camera for all images
    per_image  every image is its own camera (internet photos)
    by_folder  one camera per sub-folder of the image folder (multi-camera rigs: cam0/, cam1/ ...)
    by_size    one camera per image resolution
    dataset    the ground-truth camera ids of the dataset scene
    auto       dataset if the scene has ground-truth cameras, else by_folder if images sit in more
               than one folder, else single
  Groups are always split further by image size: one K cannot serve two resolutions.
  An entry in `cameras` whose name equals a group's label (a folder name with by_folder,
  `gt_camera_<id>` with dataset) gives that group's K without needing `images`.

intrinsics:
    config   K from `cameras` (or the legacy top-level `K:`); groups without one fall back to a guess
    dataset  ground-truth K of the scene (mean over the group's images); else a guess
    guess    f = f_scale * max(width, height), principal point at the image centre
    auto     config, then dataset, then guess, per group
"""
from __future__ import annotations

import fnmatch
import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

log = logging.getLogger("sfm.cameras")

GROUPINGS = ("auto", "single", "per_image", "by_folder", "by_size", "dataset")
INTRINSICS = ("auto", "config", "dataset", "guess")


def image_size(path) -> tuple[int, int]:
    """(width, height) as cv2.imread returns the image, from the file header (no decoding).

    cv2.imread applies the EXIF orientation, so width and height swap for rotated photos.
    """
    from PIL import Image

    with Image.open(path) as im:
        w, h = im.size
        try:
            orientation = im.getexif().get(274, 1)   # 274 = Orientation
        except Exception:
            orientation = 1
    return (h, w) if orientation in (5, 6, 7, 8) else (w, h)


def guess_K(width: int, height: int, f_scale: float = 1.2) -> np.ndarray:
    f = f_scale * max(width, height)
    return np.array([[f, 0, width / 2.0], [0, f, height / 2.0], [0, 0, 1.0]])


def parse_K(entry) -> np.ndarray | None:
    """3x3 K from a 3x3 list, {K: 3x3} or {fx, [fy], cx, cy, [skew]}; None if `entry` has none."""
    if entry is None:
        return None
    if isinstance(entry, dict):
        if entry.get("K") is not None:
            K = np.asarray(entry["K"], dtype=float)
        elif all(k in entry for k in ("fx", "cx", "cy")):
            fx = float(entry["fx"])
            fy = float(entry.get("fy", fx))
            K = np.array([[fx, float(entry.get("skew", 0.0)), float(entry["cx"])],
                          [0, fy, float(entry["cy"])],
                          [0, 0, 1.0]])
        else:
            return None
    else:
        K = np.asarray(entry, dtype=float)
    if K.shape != (3, 3):
        raise ValueError(f"K must be 3x3, got shape {K.shape}: {entry!r}")
    return K


def scale_K(K: np.ndarray, from_size, to_size) -> np.ndarray:
    """K for an image resized from `from_size` (w, h) to `to_size` (w, h)."""
    sx, sy = to_size[0] / from_size[0], to_size[1] / from_size[1]
    if abs(sx / sy - 1) > 0.01:
        log.warning("K given for %dx%d is applied to %dx%d images: the aspect ratio differs "
                    "(rotated images?), so the scaled K is probably wrong.", *from_size, *to_size)
    K = K.copy()
    K[0] *= sx
    K[1] *= sy
    return K


def default_prior_sigmas(K: np.ndarray, size, source: str) -> np.ndarray:
    """K prior [fx, fy, skew, cx, cy] (px): loose for a guess, tight for a calibrated K."""
    w, h = size
    f = 0.5 * (K[0, 0] + K[1, 1])
    if source == "guess":
        return np.array([0.25 * f, 0.25 * f, 1e-3, 0.05 * w, 0.05 * h])
    return np.array([0.02 * f, 0.02 * f, 1e-3, 0.01 * w, 0.01 * h])


@dataclass
class CameraGroup:
    name: str
    size: tuple                 # (width, height)
    images: list                # image indices
    K: np.ndarray               # current K (refined by bundle adjustment when optimizing)
    K_initial: np.ndarray
    source: str                 # config | dataset | guess
    prior_sigmas: np.ndarray    # [fx, fy, skew, cx, cy] px


@dataclass
class CameraRig:
    names: list                 # image names, pipeline order
    sizes: list                 # (width, height) per image
    groups: list                # [CameraGroup]
    camera_of: list             # image index -> group index
    optimize: bool
    refine_in_global_ba: bool
    notes: list = field(default_factory=list)

    def K(self, i: int) -> np.ndarray:
        return self.groups[self.camera_of[i]].K

    def K_per_image(self) -> dict:
        return {i: self.K(i) for i in range(len(self.names))}

    def camera_of_dict(self) -> dict:
        return {i: g for i, g in enumerate(self.camera_of)}

    def prior_sigmas(self) -> dict:
        return {gi: g.prior_sigmas for gi, g in enumerate(self.groups)}

    def set_K(self, group_index: int, K) -> None:
        self.groups[group_index].K = np.asarray(K, dtype=float)

    def log_summary(self) -> None:
        log.info("Cameras: %d group(s) for %d images; K %s", len(self.groups), len(self.names),
                 "is refined by bundle adjustment" + (" (also during registration)" if self.refine_in_global_ba else "")
                 if self.optimize else "is held fixed")
        for gi, g in enumerate(self.groups[:20]):
            K = g.K
            log.info("  [%d] %-24s %4d images  %dx%d  K from %-7s fx %.1f fy %.1f cx %.1f cy %.1f",
                     gi, g.name, len(g.images), g.size[0], g.size[1], g.source, K[0, 0], K[1, 1], K[0, 2], K[1, 2])
        if len(self.groups) > 20:
            log.info("  ... %d more groups", len(self.groups) - 20)
        for n in self.notes:
            log.warning(n)


def _matches(index: int, name: str, patterns) -> bool:
    for p in patterns if isinstance(patterns, (list, tuple)) else [patterns]:
        if isinstance(p, int):
            if p == index:
                return True
        elif fnmatch.fnmatch(name, str(p)) or fnmatch.fnmatch(Path(name).name, str(p)):
            return True
    return False


def _flag(value, auto_value: bool) -> bool:
    if value is None or (isinstance(value, str) and value.lower() == "auto"):
        return auto_value
    if isinstance(value, str):
        return value.lower() in ("1", "true", "yes", "on")
    return bool(value)


def build_camera_rig(config: dict, names: list, paths: list, scene=None) -> CameraRig:
    """Group the images into cameras and give every group an initial K (see the module docstring)."""
    cfg = dict(config.get("camera") or {})
    grouping = str(cfg.get("grouping", "auto")).lower()
    intrinsics = str(cfg.get("intrinsics", "auto")).lower()
    if grouping not in GROUPINGS:
        raise ValueError(f"camera.grouping must be one of {GROUPINGS}, got {grouping!r}")
    if intrinsics not in INTRINSICS:
        raise ValueError(f"camera.intrinsics must be one of {INTRINSICS}, got {intrinsics!r}")
    f_scale = float(cfg.get("f_scale", 1.2))
    entries = dict(cfg.get("cameras") or {})
    if config.get("K") is not None and "default" not in entries:   # legacy single K
        entries["default"] = {"K": config["K"]}
    notes = []

    sizes = [image_size(p) for p in paths]
    gt_poses = getattr(scene, "gt_poses", None) or {}
    gt_K = getattr(scene, "K_per_image", None) or {}

    # ---- 1. a label per image: explicit patterns first, then the grouping rule
    labels = [None] * len(names)
    for cname, entry in entries.items():
        patterns = (entry or {}).get("images") if isinstance(entry, dict) else None
        if not patterns:
            continue
        for i, n in enumerate(names):
            if labels[i] is None and _matches(i, n, patterns):
                labels[i] = cname

    if grouping == "auto":
        if gt_poses and any("camera_id" in p for p in gt_poses.values()):
            grouping = "dataset"
        elif len({Path(n).parent.as_posix() for n in names}) > 1:
            grouping = "by_folder"
        else:
            grouping = "single"
        log.info("camera.grouping auto -> %s", grouping)
    for i, n in enumerate(names):
        if labels[i] is not None:
            continue
        if grouping in ("single", "by_size"):
            labels[i] = "camera"
        elif grouping == "per_image":
            labels[i] = n
        elif grouping == "by_folder":
            labels[i] = Path(n).parent.as_posix() if Path(n).parent.as_posix() != "." else "root"
        elif grouping == "dataset":
            p = gt_poses.get(n)
            labels[i] = f"gt_camera_{p['camera_id']}" if p and "camera_id" in p else "no_gt_camera"

    # ---- 2. split by image size
    keys = {}
    for i, (lab, sz) in enumerate(zip(labels, sizes)):
        keys.setdefault((lab, tuple(sz)), []).append(i)
    sizes_per_label = {}
    for lab, sz in keys:
        sizes_per_label.setdefault(lab, set()).add(sz)

    # ---- 3. initial K per group
    groups, camera_of = [], [0] * len(names)
    for (lab, sz), idx in keys.items():
        name = lab if len(sizes_per_label[lab]) == 1 else f"{lab}@{sz[0]}x{sz[1]}"
        entry = entries.get(lab, entries.get("default"))
        K, source = None, None

        def from_config():
            Kc = parse_K(entry)
            if Kc is None:
                return None
            ref = entry.get("size") if isinstance(entry, dict) else None
            return scale_K(Kc, ref, sz) if ref else Kc

        def from_dataset():
            Ks = [gt_K[names[i]] for i in idx if names[i] in gt_K]
            if not Ks:
                return None
            Ks = np.array(Ks)
            f = Ks[:, [0, 1], [0, 1]]
            spread = np.ptp(f, axis=0).max() / f.mean()
            if spread > 0.01:
                notes.append(f"Camera group {name}: ground-truth K differs by {100 * spread:.0f}% across its "
                             f"{len(Ks)} images; using the mean. Consider camera.grouping: dataset.")
            if len(Ks) < len(idx):
                notes.append(f"Camera group {name}: only {len(Ks)}/{len(idx)} images have a ground-truth K.")
            return Ks.mean(axis=0)

        order = {"config": [("config", from_config)], "dataset": [("dataset", from_dataset)], "guess": [],
                 "auto": [("config", from_config), ("dataset", from_dataset)]}[intrinsics]
        for src, fn in order:
            K = fn()
            if K is not None:
                source = src
                break
        if K is None:
            if intrinsics in ("config", "dataset"):
                notes.append(f"Camera group {name}: no {intrinsics} K available; guessing "
                             f"f = {f_scale} x max(w, h).")
            K, source = guess_K(*sz, f_scale=f_scale), "guess"

        gi = len(groups)
        for i in idx:
            camera_of[i] = gi
        groups.append(CameraGroup(name=name, size=tuple(sz), images=idx, K=K.copy(), K_initial=K.copy(),
                                  source=source, prior_sigmas=None))

    any_guess = any(g.source == "guess" for g in groups)
    optimize = _flag(cfg.get("optimize", config.get("optimize_K")), any_guess)
    refine = _flag(cfg.get("refine_in_global_ba", False), False) and optimize
    user_sigmas = cfg.get("prior_sigmas")
    for g in groups:
        g.prior_sigmas = (np.asarray(user_sigmas, dtype=float) if user_sigmas is not None
                          else default_prior_sigmas(g.K, g.size, g.source))
        if g.prior_sigmas.shape != (5,):
            raise ValueError("camera.prior_sigmas must have 5 values: [fx, fy, skew, cx, cy]")
    if any_guess and not optimize:
        notes.append("Some K are guesses from the image size but camera.optimize is off: "
                     "they will not be refined.")
    return CameraRig(names=list(names), sizes=sizes, groups=groups, camera_of=camera_of,
                     optimize=optimize, refine_in_global_ba=refine, notes=notes)
