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
                           select_cluster, write_colmap_text)

# ====================================================================== Aachen Day-Night
class AachenLoader(DatasetLoader):
    name = "aachen"
    description = "Aachen Day-Night v1.1: day photos with poses, night photos without"
    BASE = "https://data.ciirc.cvut.cz/public/projects/2020VisualLocalization/Aachen-Day-Night/"
    FILES = {"database_and_query_images.zip": "images/database_and_query_images.zip",
             "aachen_v1_1.zip": "aachen_v1_1.zip"}

    def __init__(self):
        self._cache = None

    def _source(self):
        # 1. An extracted folder already in Drive (images_upright plus the reference model).
        d = self.raw_dir()
        if d.exists() and any(d.rglob("images.bin")) and any(p.is_dir() for p in d.rglob("images_upright")):
            return d
        # 2. The zip files in Drive (downloaded if missing), extracted to local disk.
        work = Path("/content/tmp_aachen")
        if not (work.exists() and any(work.rglob("images.bin"))):
            for fname, rel in self.FILES.items():
                extract(download(self.BASE + rel, d / fname), work)
        return work

    def _paths(self, root):
        model_dir = next(root.rglob("images.bin")).parent
        images_root = next(p for p in root.rglob("images_upright") if p.is_dir())
        return model_dir, images_root

    def _read_day_poses(self, model_dir, images_root):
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
            if (images_root / im.name).exists():
                poses[im.name] = (R, t, im.camera_id)
        for cid, cam in rec.cameras.items():
            model = cam.model.name if hasattr(cam.model, "name") else str(cam.model_name)
            cameras[cid] = (model, cam.width, cam.height, list(cam.params))
        return poses, cameras

    def load(self):
        """Find (or download) the data and read it. Returns day poses, cameras, night images, image root."""
        if self._cache is None:
            model_dir, images_root = self._paths(self._source())
            day_poses, cameras = self._read_day_poses(model_dir, images_root)
            night = sorted(p.relative_to(images_root).as_posix() for p in images_root.rglob("*")
                           if p.suffix.lower() in IMAGE_EXTS and "night" in p.as_posix().lower())
            self._cache = (day_poses, cameras, night, images_root)
        return self._cache

    def day_cluster(self, n_day=40, seed=pdx.DATA_SEED):
        day_poses, _, _, _ = self.load()
        return select_cluster(day_poses, n_day, seed=seed)

    def prepare(self, scene, night_names, n_day=40, seed=pdx.DATA_SEED):
        day_poses, cameras, _, images_root = self.load()
        day = select_cluster(day_poses, n_day, seed=seed)
        used = {day_poses[n][2] for n in day}
        with tempfile.TemporaryDirectory() as gt_dir:
            write_colmap_text(gt_dir, {n: day_poses[n] for n in day}, {c: cameras[c] for c in used})
            n = pdx.import_scene(self.name, scene, images_root, gt_dir=gt_dir, unposed_names=night_names,
                                 source=self.BASE,
                                 notes=f"{len(day)} day images with poses and {len(night_names)} night images without")
        print(f"Prepared aachen/{scene}: {len(day)} day images with poses and {n - len(day)} night images without poses")
