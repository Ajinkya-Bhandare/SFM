"""
Loader for Aachen Day-Night v1.1: day photos with reference poses, night photos without.
"""
import re
import shutil
import tempfile
from pathlib import Path

import cv2
import numpy as np

import prepared_data as pdx
from loader_common import (DatasetLoader, IMAGE_EXTS, download, extract, list_images,
                           select_cluster, tmp_dir, write_colmap_text)

# ====================================================================== Aachen Day-Night
class AachenLoader(DatasetLoader):
    name = "aachen"
    description = "Aachen Day-Night v1.1: day photos with poses, night photos without"
    ALIASES = ("Aachen-Day-Night", "achen/Aachen-Day-Night", "achen")
    BASE = "https://data.ciirc.cvut.cz/public/projects/2020VisualLocalization/Aachen-Day-Night/"
    FILES = {"database_and_query_images.zip": "images/database_and_query_images.zip",
             "aachen_v1_1.zip": "aachen_v1_1.zip"}

    def __init__(self):
        self._cache = None
        self._paths_by_name = {}

    @staticmethod
    def _image_roots(root):
        # The two zips each hold an images_upright/ folder: database_and_query_images.zip has db/ and
        # query/, aachen_v1_1.zip has sequences/ and extra night queries. When they were extracted to
        # different places there are two such folders; macOS archive clutter (__MACOSX) is skipped.
        return sorted((p for p in root.rglob("images_upright")
                       if p.is_dir() and "__MACOSX" not in p.parts),
                      key=lambda p: (not (p / "db").is_dir(), str(p)))

    def _source(self):
        # 1. An extracted folder (images_upright plus the reference model).
        d = self.raw_dir()
        if d.exists() and any(d.rglob("images.bin")) and self._image_roots(d):
            return d
        # 2. The zip files (downloaded if missing), extracted to scratch space.
        work = tmp_dir("aachen")
        if not (work.exists() and any(work.rglob("images.bin"))):
            for fname, rel in self.FILES.items():
                extract(download(self.BASE + rel, d / fname), work)
        return work

    def _paths(self, root):
        models = sorted(p.parent for p in root.rglob("images.bin") if "__MACOSX" not in p.parts)
        model_dir = next((m for m in models if "1_1" in str(m)), models[0])     # prefer the v1.1 model
        return model_dir, self._image_roots(root)

    def _index_images(self, image_roots):
        # name (relative to images_upright) -> file; the first folder wins if a name appears twice.
        paths = {}
        for r in image_roots:
            for p in r.rglob("*"):
                if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._"):
                    paths.setdefault(p.relative_to(r).as_posix(), p)
        return paths

    def image_path(self, name):
        """File of an image, given its name relative to images_upright (e.g. 'db/1000.jpg')."""
        if not self._paths_by_name:
            self.load()
        return self._paths_by_name[name]

    def _read_day_poses(self, model_dir):
        # Read the reference COLMAP model (needs pycolmap).
        import pycolmap
        rec = pycolmap.Reconstruction(str(model_dir))
        poses, cameras = {}, {}
        for im in rec.images.values():
            if hasattr(im, "cam_from_world"):
                T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                R, t = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
            else:
                R, t = np.asarray(im.rotmat()), np.asarray(im.tvec)
            if im.name in self._paths_by_name:
                poses[im.name] = (R, t, im.camera_id)
        for cid, cam in rec.cameras.items():
            model = cam.model.name if hasattr(cam.model, "name") else str(cam.model_name)
            cameras[cid] = (model, cam.width, cam.height, list(cam.params))
        return poses, cameras

    def load(self):
        """
        Find (or download) the data and read it.
        Returns day poses, cameras, night image names, and the main images_upright folder.
        Images can be in more than one images_upright folder: use image_path(name) to open one.
        """
        if self._cache is None:
            model_dir, image_roots = self._paths(self._source())
            if not image_roots:
                raise FileNotFoundError(f"No images_upright folder found under {self.raw_dir()}")
            self._paths_by_name = self._index_images(image_roots)
            day_poses, cameras = self._read_day_poses(model_dir)
            night = sorted(n for n in self._paths_by_name if "night" in n.lower())
            self._cache = (day_poses, cameras, night, image_roots[0])
        return self._cache

    def day_cluster(self, n_day=40, seed=pdx.DATA_SEED):
        day_poses, _, _, _ = self.load()
        return select_cluster(day_poses, n_day, seed=seed)

    def default_night(self, n_night=10):
        """n_night night images spread evenly over the sorted list (deterministic)."""
        _, _, night, _ = self.load()
        if n_night <= 0 or not night:
            return []
        idx = np.linspace(0, len(night) - 1, min(n_night, len(night))).round().astype(int)
        return [night[i] for i in sorted(set(idx))]

    def prepare(self, scene, night_names=None, n_day=40, seed=pdx.DATA_SEED, n_night=10):
        """night_names: night images to add (names from load()); if None, n_night evenly spaced ones."""
        if self.is_prepared(scene):
            print(f"aachen/{scene} is already prepared"); return
        day_poses, cameras, _, images_root = self.load()
        if night_names is None:
            night_names = self.default_night(n_night)
        day = select_cluster(day_poses, n_day, seed=seed)
        used = {day_poses[n][2] for n in day}
        with tempfile.TemporaryDirectory() as gt_dir:
            write_colmap_text(gt_dir, {n: day_poses[n] for n in day}, {c: cameras[c] for c in used})
            n = pdx.import_scene(self.name, scene, images_root, gt_dir=gt_dir, unposed_names=night_names,
                                 image_paths=self._paths_by_name, source=self.BASE,
                                 notes=f"{len(day)} day images with poses and {len(night_names)} night images without")
        print(f"Prepared aachen/{scene}: {len(day)} day images with poses and {n - len(day)} night images without poses")
