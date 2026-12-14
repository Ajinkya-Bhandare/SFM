"""
Shared data format for the SfM project.

The data notebook WRITES datasets in this format; the pipeline notebook READS them
with load_prepared_scene(). Both notebooks import this one file from Drive, so the
format is defined in exactly one place.

Layout:
    datasets_prepared/<dataset>/<scene>/
        scene_info.json              dataset, scene, has_gt, source, notes
        images/                      original images
        gt/cameras.txt, gt/images.txt   ground truth in COLMAP text format (optional)
        conditions/<condition>/
            info.json                image folder + list of images (+ ground-truth name)
            images/                  only for conditions with modified images (sweep)
"""
import hashlib
import importlib.util
import json
import os
import shutil
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation


# ------------------------------------------------------------------ environment (local / colab)
# Every path the loaders use comes from here. Pick the environment with configure(env=...)
# or the SFM_ENV variable ("local" or "colab"); left unset, Colab is detected automatically.
# Each path can also be overridden with configure(...) or an environment variable:
#   SFM_PROJECT    project folder
#   SFM_DATA_ROOT  raw datasets, one folder per dataset (eth3d/, phototourism/, ...)
#   SFM_PREPARED   prepared scenes (the format described above)
#   SFM_TMP        scratch space for extracting archives
def detect_env():
    env = os.environ.get("SFM_ENV", "").strip().lower()
    if env in ("local", "colab"):
        return env
    in_colab = "COLAB_RELEASE_TAG" in os.environ or importlib.util.find_spec("google.colab") is not None
    return "colab" if in_colab else "local"


def _local_project():
    # The folder that contains sfm-learned-keypoints/: found from this file (run from the repository)
    # or from the working directory (a notebook in the repository that wrote this file elsewhere).
    for start in (Path(__file__).resolve().parent, Path.cwd().resolve()):
        for d in (start, *start.parents):
            if (d / "sfm-learned-keypoints").is_dir():
                return d
    return Path.cwd().resolve()


def _defaults(env):
    if env == "colab":
        project = Path("/content/drive/MyDrive/sfm_project")
        return {"project": project, "data_root": project / "datasets",
                "prepared": project / "datasets_prepared", "tmp": Path("/content/tmp")}
    project = _local_project()
    # Scratch space sits next to the data (large archives), not in the system temp folder.
    return {"project": project, "data_root": project / "data",
            "prepared": project / "data_prepared", "tmp": project / "data" / "_tmp"}


_SETTINGS = {}


def configure(env=None, project=None, data_root=None, prepared=None, tmp=None):
    """
    Set the environment and paths. Arguments left as None keep their current value
    (or the environment default on the first call). Changing env or project resets
    the other paths to that environment's defaults unless they are given too.
    Returns the active settings.
    """
    global PROJECT, PREPARED
    reset = not _SETTINGS or env is not None or project is not None
    if reset:
        env = (env or os.environ.get("SFM_ENV") or detect_env()).lower()
        if env == "auto":
            env = detect_env()
        if env not in ("local", "colab"):
            raise ValueError(f"env must be 'local', 'colab' or 'auto', not {env!r}")
        d = _defaults(env)
        project = Path(project or os.environ.get("SFM_PROJECT") or d["project"])
        if project != d["project"]:     # paths follow a custom project folder
            d.update(data_root=project / d["data_root"].relative_to(d["project"]),
                     prepared=project / d["prepared"].relative_to(d["project"]),
                     tmp=project / d["tmp"].relative_to(d["project"]) if env == "local" else d["tmp"])
        _SETTINGS.clear()
        _SETTINGS.update(env=env, project=project,
                         data_root=Path(os.environ.get("SFM_DATA_ROOT") or d["data_root"]),
                         prepared=Path(os.environ.get("SFM_PREPARED") or d["prepared"]),
                         tmp=Path(os.environ.get("SFM_TMP") or d["tmp"]))
    for key, value in (("data_root", data_root), ("prepared", prepared), ("tmp", tmp)):
        if value is not None:
            _SETTINGS[key] = Path(value).expanduser()
    PROJECT, PREPARED = _SETTINGS["project"], _SETTINGS["prepared"]
    return dict(_SETTINGS)


def settings():
    """The active environment and paths."""
    return dict(_SETTINGS)


configure()

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

DATA_SEED = 0              # fixed, so every method sees identical data
WORKING_MAX_SIDE = 1600    # sweep images are resized to this before degrading
SWEEP = {
    "dark":   [0.5, 0.25, 0.1],     # brightness multiplier
    "blur":   [1.0, 2.0, 4.0],      # Gaussian sigma (pixels at working size)
    "noise":  [5.0, 15.0, 30.0],    # Gaussian noise std (0-255 scale)
    "lowres": [0.5, 0.25, 0.125],   # scale relative to working size
}


# ------------------------------------------------------------------ COLMAP text files
def read_colmap_cameras_txt(path):
    cams = {}
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        e = line.split()
        cams[int(e[0])] = {"model": e[1], "width": int(e[2]), "height": int(e[3]),
                           "params": [float(x) for x in e[4:]]}
    return cams


def read_colmap_images_txt(path):
    """{name: {"R", "t", "camera_id"}}, with R, t mapping world -> camera."""
    lines = [l for l in Path(path).read_text().splitlines() if not l.startswith("#")]
    poses = {}
    for i in range(0, len(lines) - 1, 2):
        e = lines[i].split()
        if len(e) < 10:
            continue
        qw, qx, qy, qz = map(float, e[1:5])
        poses[e[9]] = {"R": Rotation.from_quat([qx, qy, qz, qw]).as_matrix(),
                       "t": np.array(list(map(float, e[5:8]))), "camera_id": int(e[8])}
    return poses


# ------------------------------------------------------------------ writing
def scene_root(dataset, scene):
    return PREPARED / dataset / scene


def write_condition(root, condition, image_dir_rel, images, params=None):
    d = Path(root) / "conditions" / condition
    d.mkdir(parents=True, exist_ok=True)
    info = {"condition": condition, "image_dir": image_dir_rel,
            "images": images, "params": params or {}}
    (d / "info.json").write_text(json.dumps(info, indent=1))


def import_scene(dataset, scene, image_src_dir, gt_dir=None, image_names=None,
                 source="", notes="", unposed_names=None, single_camera=False, image_paths=None):
    """
    Copy a scene into the standard layout and create its 'clean' condition.
    image_src_dir: folder with the images (subfolders allowed)
    gt_dir:        folder with COLMAP-format cameras.txt and images.txt (optional)
    image_names:   restrict to these names, relative to image_src_dir (optional)
    unposed_names: extra images with no ground-truth pose (e.g. night queries)
    single_camera: True if every image comes from the same camera (videos)
    image_paths:   {name: file} for images that are not all under image_src_dir
                   (e.g. Aachen, whose images are split across two folders)
    """
    image_src_dir = Path(image_src_dir)
    image_paths = {n: Path(p) for n, p in (image_paths or {}).items()}

    def src(n):
        return image_paths.get(n, image_src_dir / n)

    root = scene_root(dataset, scene)
    (root / "images").mkdir(parents=True, exist_ok=True)

    has_gt = gt_dir is not None
    if has_gt:
        (root / "gt").mkdir(exist_ok=True)
        for f in ["cameras.txt", "images.txt"]:
            shutil.copy2(Path(gt_dir) / f, root / "gt" / f)
        gt_names = read_colmap_images_txt(root / "gt" / "images.txt")
        names = sorted(n for n in gt_names if src(n).exists())
    elif image_names is not None:
        names = sorted(image_names)
    else:
        names = sorted(p.relative_to(image_src_dir).as_posix()
                       for p in image_src_dir.rglob("*") if p.suffix.lower() in IMAGE_EXTS)
    if image_names is not None and has_gt:
        names = sorted(set(names) & set(image_names))
    posed = set(names) if has_gt else set()
    for n in unposed_names or []:
        if src(n).exists() and n not in names:
            names.append(n)
    if not names:
        raise RuntimeError("No images found" + (" that also appear in the ground truth" if has_gt else ""))

    for n in names:
        dst = root / "images" / n
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src(n), dst)

    (root / "scene_info.json").write_text(json.dumps(
        {"dataset": dataset, "scene": scene, "has_gt": has_gt, "single_camera": single_camera,
         "num_images": len(names), "num_unposed": len(names) - len(posed) if has_gt else 0,
         "source": source, "notes": notes}, indent=1))
    write_condition(root, "clean", "images",
                    [{"name": n, "gt_name": n, "posed": n in posed} for n in names])
    return len(names)


# ------------------------------------------------------------------ conditions
def make_subset(dataset, scene, fraction, seed=DATA_SEED, min_images=3):
    """Random subset of the clean images (fixed seed). Creates condition 'sub<percent>'."""
    root = scene_root(dataset, scene)
    clean = json.loads((root / "conditions" / "clean" / "info.json").read_text())
    n = len(clean["images"])
    k = max(min_images, round(n * fraction))
    idx = sorted(np.random.default_rng(seed).choice(n, size=min(k, n), replace=False))
    name = f"sub{round(fraction * 100)}"
    write_condition(root, name, clean["image_dir"], [clean["images"][i] for i in idx],
                    {"fraction": fraction, "seed": seed})
    return name, len(idx)


def _resize_max(img, max_side):
    h, w = img.shape[:2]
    s = max_side / max(h, w)
    return img if s >= 1 else cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def _image_seed(name):
    return int(hashlib.md5(f"{DATA_SEED}-{name}".encode()).hexdigest()[:8], 16)


def degrade(img, kind, value, name):
    if kind == "dark":
        out = img.astype(np.float32) * value
    elif kind == "blur":
        out = cv2.GaussianBlur(img, (0, 0), sigmaX=value)
    elif kind == "noise":
        out = img.astype(np.float32) + np.random.default_rng(_image_seed(name)).normal(0, value, img.shape)
    elif kind == "lowres":
        out = cv2.resize(img, None, fx=value, fy=value, interpolation=cv2.INTER_AREA)
    else:
        raise ValueError(kind)
    return np.clip(out, 0, 255).astype(np.uint8)


def make_sweep(dataset, scene, kinds=None, verbose=True):
    """
    Creates 'sweep_clean' (resized, not degraded: the fair baseline for the sweep)
    and '<kind>_<level>' conditions. Images are saved as lossless PNG.
    """
    kinds = kinds or list(SWEEP)
    root = scene_root(dataset, scene)
    clean = json.loads((root / "conditions" / "clean" / "info.json").read_text())
    conds = ["sweep_clean"] + [f"{k}_{i + 1}" for k in kinds for i in range(len(SWEEP[k]))]
    lists = {c: [] for c in conds}

    for j, im in enumerate(clean["images"]):
        out_name = str(Path(im["name"]).with_suffix(".png"))
        targets = {c: root / "conditions" / c / "images" / out_name for c in conds}
        for c in conds:
            lists[c].append({"name": out_name, "gt_name": im["gt_name"]})
        if all(p.exists() for p in targets.values()):
            continue
        img = cv2.imread(str(root / clean["image_dir"] / im["name"]), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(im["name"])
        img = _resize_max(img, WORKING_MAX_SIDE)
        for c, path in targets.items():
            if path.exists():
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            if c == "sweep_clean":
                out = img
            else:
                kind, level = c.rsplit("_", 1)
                out = degrade(img, kind, SWEEP[kind][int(level) - 1], im["name"])
            cv2.imwrite(str(path), out)
        if verbose:
            print(f"\r  {j + 1}/{len(clean['images'])} images", end="")
    if verbose:
        print()

    for c in conds:
        params = {"working_max_side": WORKING_MAX_SIDE, "data_seed": DATA_SEED}
        if c != "sweep_clean":
            kind, level = c.rsplit("_", 1)
            params.update({"kind": kind, "level": int(level), "value": SWEEP[kind][int(level) - 1]})
        write_condition(root, c, f"conditions/{c}/images", lists[c], params)
    return conds


# ------------------------------------------------------------------ reading (used by the pipeline)
def list_datasets():
    return sorted(p.name for p in PREPARED.iterdir() if p.is_dir()) if PREPARED.exists() else []


def list_scenes(dataset):
    d = PREPARED / dataset
    return sorted(p.name for p in d.iterdir() if (p / "scene_info.json").exists()) if d.exists() else []


def list_conditions(dataset, scene):
    d = scene_root(dataset, scene) / "conditions"
    return sorted(p.name for p in d.iterdir() if (p / "info.json").exists()) if d.exists() else []


def load_prepared_scene(dataset, scene, condition="clean"):
    """
    Returns {"image_dir", "image_list", "gt_poses", "intrinsics", "condition", "single_camera"},
    the same structure the pipeline's load_scene() returns.
    Images without a ground-truth pose (e.g. night queries) are in image_list but not in gt_poses.
    gt_poses is keyed by the names in image_list (or None without ground truth).
    """
    root = scene_root(dataset, scene)
    info_path = root / "conditions" / condition / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"{dataset}/{scene}/{condition} is not prepared. "
                                f"Available: {list_conditions(dataset, scene)}")
    sinfo = json.loads((root / "scene_info.json").read_text())
    info = json.loads(info_path.read_text())
    names = [im["name"] for im in info["images"]]

    gt, intr = None, None
    if sinfo["has_gt"]:
        all_gt = read_colmap_images_txt(root / "gt" / "images.txt")
        gt = {im["name"]: all_gt[im["gt_name"]] for im in info["images"] if im["gt_name"] in all_gt}
        cams = read_colmap_cameras_txt(root / "gt" / "cameras.txt")
        used = {p["camera_id"] for p in gt.values()}
        if len(used) == 1:
            c = cams[used.pop()]
            if c["model"] == "PINHOLE":
                intr = {"model": "PINHOLE", "width": c["width"], "height": c["height"], "params": c["params"]}
    return {"image_dir": root / info["image_dir"], "image_list": names,
            "gt_poses": gt, "intrinsics": intr, "condition": condition,
            "single_camera": bool(sinfo.get("single_camera", False)) or intr is not None}


# ------------------------------------------------------------------ checks
def validate(dataset, scene, condition="clean"):
    """Checks every image exists and is readable, sizes are consistent, and ground truth covers all images."""
    sd = load_prepared_scene(dataset, scene, condition)
    problems, sizes = [], set()
    for n in sd["image_list"]:
        p = sd["image_dir"] / n
        img = cv2.imread(str(p), cv2.IMREAD_REDUCED_GRAYSCALE_8) if p.exists() else None
        if img is None:
            problems.append(f"missing or unreadable: {n}")
            continue
        sizes.add(img.shape[:2])
    if len(sizes) > 1:
        problems.append(f"images have different sizes ({len(sizes)} distinct)")
    info = json.loads((scene_root(dataset, scene) / "conditions" / condition / "info.json").read_text())
    n_posed = sum(im.get("posed", True) for im in info["images"])
    if sd["gt_poses"] is not None and len(sd["gt_poses"]) != n_posed:
        problems.append(f"ground truth covers {len(sd['gt_poses'])} of {n_posed} posed images")
    return {"dataset": dataset, "scene": scene, "condition": condition,
            "images": len(sd["image_list"]), "has_gt": sd["gt_poses"] is not None,
            "unposed": len(sd["image_list"]) - n_posed if sd["gt_poses"] is not None else 0,
            "known_intrinsics": sd["intrinsics"] is not None,
            "ok": not problems, "problems": problems}
