"""
Shared helpers for the dataset loaders: downloading, extracting, writing ground truth
in COLMAP text format, choosing overlapping image clusters, and the common loader interface.

Raw data lives under data_root()/<dataset>/ (Google Drive on Colab, the project's data/
folder locally; see prepared_data.configure). Every loader looks there first and downloads
only when nothing is found.
"""
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

import prepared_data as pdx

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
_RAW_DIRS = {}          # per-dataset folder overrides, set with set_raw_dir()


def configure(env=None, **paths):
    """Choose 'local' or 'colab' and optionally override paths. See prepared_data.configure."""
    return pdx.configure(env=env, **paths)


def set_data_root(path):
    """Change the folder that holds the raw datasets (one subfolder per dataset)."""
    pdx.configure(data_root=path)


def data_root():
    return pdx.settings()["data_root"]


def tmp_dir(name):
    """Scratch folder for extracting archives (on local disk in Colab, next to the data locally)."""
    return pdx.settings()["tmp"] / name


def set_raw_dir(dataset, path):
    """Use this folder as the raw data of one dataset, whatever it is called."""
    _RAW_DIRS[dataset] = Path(path)


# ====================================================================== shared helpers
def download(url, dest):
    """Download a file once; later calls reuse it."""
    dest = Path(dest)
    if dest.exists():
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")      # renamed only when complete
    print("Downloading", url)
    subprocess.run(["wget", "-q", "--show-progress", "-O", str(tmp), url], check=True)
    tmp.rename(dest)
    return dest


def extract(archive, out_dir):
    """Unpack a .7z, .zip, or .tar.gz archive into out_dir."""
    archive, out_dir = Path(archive), Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name = archive.name.lower()
    print(f"Extracting {archive.name} (large archives take a while)...")
    if name.endswith(".7z"):
        cmd = ["7z", "x", "-y", f"-o{out_dir}", str(archive)]
    elif name.endswith(".zip"):
        cmd = ["unzip", "-q", "-o", str(archive), "-d", str(out_dir)]
    elif name.endswith((".tar.gz", ".tgz")):
        cmd = ["tar", "-xzf", str(archive), "-C", str(out_dir)]
    else:
        raise ValueError(f"Unknown archive type: {archive.name}")
    subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    return out_dir


def write_colmap_text(gt_dir, poses, cameras):
    """
    Write ground truth in COLMAP text format.
    poses:   {name: (R, t, camera_id)} with R, t mapping world -> camera
    cameras: {camera_id: (model, width, height, [params])}
    """
    gt_dir = Path(gt_dir)
    gt_dir.mkdir(parents=True, exist_ok=True)
    cam_lines = ["# CAMERA_ID MODEL WIDTH HEIGHT PARAMS[]"]
    for cid, (model, w, h, params) in cameras.items():
        cam_lines.append(" ".join([str(cid), model, str(w), str(h)] + [f"{p:.6f}" for p in params]))
    (gt_dir / "cameras.txt").write_text("\n".join(cam_lines) + "\n")
    img_lines = ["# IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID NAME", "# POINTS2D (left empty)"]
    for i, (name, (R, t, cid)) in enumerate(sorted(poses.items()), start=1):
        x, y, z, w = Rotation.from_matrix(R).as_quat()          # scipy order is x, y, z, w
        t = np.asarray(t, dtype=float).ravel()
        img_lines.append(f"{i} {w:.9f} {x:.9f} {y:.9f} {z:.9f} {t[0]:.9f} {t[1]:.9f} {t[2]:.9f} {cid} {name}")
        img_lines.append("")
    (gt_dir / "images.txt").write_text("\n".join(img_lines) + "\n")


def select_cluster(poses, n, anchor=None, seed=pdx.DATA_SEED, max_angle_deg=60.0):
    """
    Pick n images that look at roughly the same place, so they overlap.
    Start from an anchor image, keep cameras facing a similar direction,
    then take the n closest camera centers. Deterministic for a given seed.
    poses: {name: (R, t, ...)} world -> camera.
    """
    names = sorted(poses)
    if n >= len(names):
        return names
    R = np.stack([poses[k][0] for k in names])
    t = np.stack([np.asarray(poses[k][1], float).ravel() for k in names])
    centers = -np.einsum("nji,nj->ni", R, t)       # camera center C = -R^T t
    dirs = R[:, 2, :]                               # viewing direction in world coordinates
    a = names.index(anchor) if anchor in names else int(np.random.default_rng(seed).integers(len(names)))
    similar = np.degrees(np.arccos(np.clip(dirs @ dirs[a], -1, 1))) <= max_angle_deg
    dist = np.linalg.norm(centers - centers[a], axis=1)
    order = sorted(range(len(names)), key=lambda i: (not similar[i], dist[i]))
    return sorted(names[i] for i in order[:n])


def list_images(folder):
    folder = Path(folder)
    return sorted(p for p in folder.rglob("*") if p.suffix.lower() in IMAGE_EXTS)


# ====================================================================== base class
class DatasetLoader:
    """Common interface: every dataset has a raw folder and a prepare() step."""
    name = ""
    description = ""
    has_ground_truth = True
    ALIASES = ()        # other folder names (relative to data_root) the raw data may be under

    def raw_dirs(self):
        """Every folder that may hold this dataset's raw data: the override from set_raw_dir(),
        or those of <data_root>/<name> and <data_root>/<alias> that exist."""
        if self.name in _RAW_DIRS:
            return [_RAW_DIRS[self.name]]
        root = data_root()
        return [root / rel for rel in (self.name,) + tuple(self.ALIASES) if (root / rel).is_dir()]

    def raw_dir(self):
        """The main raw folder (downloads go here): the first non-empty one of raw_dirs()."""
        dirs = self.raw_dirs()
        for d in dirs:
            if any(d.iterdir()):
                return d
        return dirs[0] if dirs else data_root() / self.name

    def find_raw(self, rel):
        """First existing <raw folder>/<rel> over raw_dirs(), or None."""
        for d in self.raw_dirs():
            if (d / rel).exists():
                return d / rel
        return None

    def is_prepared(self, scene):
        return (pdx.scene_root(self.name, scene) / "conditions" / "clean" / "info.json").exists()

    def prepared_scenes(self):
        return pdx.list_scenes(self.name)

    def raw_status(self):
        """Short description of the raw data found."""
        d = self.raw_dir()
        if not d.exists() or not any(d.iterdir()):
            return "no raw data found yet"
        items = sorted(p.name for p in d.iterdir() if not p.name.endswith(".part"))
        return f"{len(items)} item(s) in {d}: " + ", ".join(items[:6]) + (" ..." if len(items) > 6 else "")

    def prepare(self, scene, **kwargs):
        raise NotImplementedError


def status(loader):
    """Raw data found and scenes already prepared, for one loader."""
    return {"dataset": loader.name, "description": loader.description,
            "ground truth": loader.has_ground_truth, "raw data": loader.raw_status(),
            "prepared scenes": ", ".join(loader.prepared_scenes()) or "none"}
