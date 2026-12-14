"""
One entry point for the SfM pipeline: load_scene() returns a prepared scene (preparing it
from the raw data first if needed) with image paths, ground-truth poses and intrinsics.

    import loaders
    loaders.configure("local")                       # or "colab"; detected when not called
    scene = loaders.load_scene("eth3d", "courtyard")
    scene.image_paths, scene.gt_poses, scene.K
"""
import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

import prepared_data as pdx
from loader_aachen import AachenLoader
from loader_c3vd import C3VDLoader
from loader_eth3d import ETH3DLoader
from loader_mermaid import MermaidLoader
from loader_phototourism import PhotoTourismLoader
from loader_squid import SQUIDLoader

LOADERS = {cls.name: cls for cls in (ETH3DLoader, PhotoTourismLoader, AachenLoader, SQUIDLoader, C3VDLoader,
                                     MermaidLoader)}
_INSTANCES = {}

# COLMAP camera models whose first parameters are the pinhole intrinsics.
_FXFYCXCY = {"PINHOLE", "OPENCV", "OPENCV_FISHEYE", "FULL_OPENCV", "THIN_PRISM_FISHEYE"}
_FCXCY = {"SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"}


def get_loader(dataset):
    """The loader object for a dataset name (eth3d, phototourism, aachen, squid, c3vd, mermaid)."""
    if dataset not in LOADERS:
        raise KeyError(f"Unknown dataset {dataset!r}. Available: {sorted(LOADERS)}")
    if dataset not in _INSTANCES:
        _INSTANCES[dataset] = LOADERS[dataset]()
    return _INSTANCES[dataset]


def camera_K(model, params):
    """3x3 intrinsic matrix from a COLMAP camera, or None if the model has no pinhole part."""
    if model in _FXFYCXCY and len(params) >= 4:
        fx, fy, cx, cy = params[:4]
    elif model in _FCXCY and len(params) >= 3:
        fx = fy = params[0]
        cx, cy = params[1:3]
    else:
        return None
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=float)


def _image_size(path):
    from PIL import Image      # reads only the header
    with Image.open(path) as im:
        return im.size         # (width, height)


@dataclass
class SceneData:
    dataset: str
    scene: str
    condition: str
    image_dir: Path
    image_names: list                     # names relative to image_dir, in pipeline order
    image_paths: list                     # absolute paths, same order
    gt_poses: dict = None                 # {name: {"R", "t", "camera_id"}}, world -> camera; None without GT
    cameras: dict = None                  # {camera_id: {"model", "width", "height", "params"}}
    K_per_image: dict = field(default_factory=dict)   # {name: 3x3}, scaled to the image actually on disk
    single_camera: bool = False
    info: dict = field(default_factory=dict)          # scene_info.json

    @property
    def has_gt(self):
        return self.gt_poses is not None

    @property
    def sequence_name(self):
        return f"{self.dataset}_{self.scene}" + ("" if self.condition == "clean" else f"_{self.condition}")

    def shared_K(self, fallback=None, rel_tol=0.01):
        """
        One intrinsic matrix for the whole scene (the pipeline uses a single K) and where it came from:
          - every image's ground-truth K agrees within rel_tol -> their mean ("ground truth")
          - they differ (several cameras)                        -> fallback if given, else their median
          - no ground-truth intrinsics                           -> fallback if given, else a guess from
                                                                    the image size (focal = 1.2 x longer side)
        """
        Ks = np.array(list(self.K_per_image.values()))
        if len(Ks):
            f = Ks[:, [0, 1], [0, 1]]
            c = Ks[:, [0, 1], [2, 2]]
            spread = max(np.ptp(f, axis=0).max() / f.mean(), np.ptp(c, axis=0).max() / c.mean())
            if spread <= rel_tol:
                return Ks.mean(axis=0), "ground truth"
            if fallback is None:
                return np.median(Ks, axis=0), (f"median of ground-truth intrinsics (they differ by up to "
                                               f"{100 * spread:.0f}% across images)")
        if fallback is not None:
            return np.asarray(fallback, dtype=float), "fallback (config)"
        w, h = _image_size(self.image_paths[0])
        f = 1.2 * max(w, h)
        return np.array([[f, 0, w / 2], [0, f, h / 2], [0, 0, 1]]), "guess from image size (no ground truth)"


_SUB = re.compile(r"^sub(\d+)$")


def _ensure_condition(dataset, scene, condition):
    """Create a missing subset ('sub50') or degradation ('blur_2', 'sweep_clean') condition."""
    if (pdx.scene_root(dataset, scene) / "conditions" / condition / "info.json").exists():
        return
    m = _SUB.match(condition)
    if m:
        pdx.make_subset(dataset, scene, int(m.group(1)) / 100)
    elif condition == "sweep_clean" or condition.rsplit("_", 1)[0] in pdx.SWEEP:
        kind = condition.rsplit("_", 1)[0]
        pdx.make_sweep(dataset, scene, kinds=None if condition == "sweep_clean" else [kind])
    else:
        raise ValueError(f"Unknown condition {condition!r}: use clean, sub<percent>, sweep_clean, "
                         f"or <kind>_<level> with kind in {list(pdx.SWEEP)}")


def load_scene(dataset, scene, condition="clean", prepare=True, **prepare_kwargs):
    """
    Load a prepared scene, preparing it from the raw data first when prepare=True.
    prepare_kwargs go to the dataset's prepare(), e.g. n_images=60 (phototourism),
    max_images=60 (c3vd), n_day=40 / n_night=10 (aachen), variant="raw" (squid),
    max_images=120 / selection="cluster" (mermaid).
    """
    loader = get_loader(dataset)
    if not loader.is_prepared(scene):
        if not prepare:
            raise FileNotFoundError(f"{dataset}/{scene} is not prepared (prepared: {loader.prepared_scenes()})")
        loader.prepare(scene, **prepare_kwargs)
        if not loader.is_prepared(scene):     # e.g. squid stores variant="raw" under <site>_raw
            raise FileNotFoundError(f"Preparing {dataset}/{scene} did not create that scene; "
                                    f"prepared scenes: {loader.prepared_scenes()}")
    _ensure_condition(dataset, scene, condition)

    sd = pdx.load_prepared_scene(dataset, scene, condition)
    root = pdx.scene_root(dataset, scene)
    info = json.loads((root / "scene_info.json").read_text())
    names = sd["image_list"]
    paths = [Path(sd["image_dir"]) / n for n in names]

    cameras, K_per_image = None, {}
    if sd["gt_poses"] is not None:
        cameras = pdx.read_colmap_cameras_txt(root / "gt" / "cameras.txt")
        for n, pose in sd["gt_poses"].items():
            cam = cameras.get(pose["camera_id"])
            K = camera_K(cam["model"], cam["params"]) if cam else None
            if K is None:
                continue
            # Conditions such as the sweep resize images, so scale K to the file actually used.
            w, h = _image_size(Path(sd["image_dir"]) / n)
            K = K.copy()
            K[0] *= w / cam["width"]
            K[1] *= h / cam["height"]
            K_per_image[n] = K

    return SceneData(dataset=dataset, scene=scene, condition=condition, image_dir=Path(sd["image_dir"]),
                     image_names=names, image_paths=paths, gt_poses=sd["gt_poses"], cameras=cameras,
                     K_per_image=K_per_image, single_camera=sd["single_camera"], info=info)
