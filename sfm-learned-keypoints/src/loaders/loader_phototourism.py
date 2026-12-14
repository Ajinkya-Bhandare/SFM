"""
Loader for IMC 2020 PhotoTourism landmark photos with reference poses.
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

# ====================================================================== PhotoTourism
class PhotoTourismLoader(DatasetLoader):
    name = "phototourism"
    description = "IMC 2020 PhotoTourism: landmark photos with reference poses"
    # Raw data: data/phototourism/<scene>/dense/{images,sparse,stereo} (the extracted archive).
    URL = "https://www.cs.ubc.ca/research/kmyi_data/imw2020/TrainingData/{scene}.tar.gz"
    SCENES = {  # archive sizes from the dataset page
        "reichstag": "0.2G", "temple_nara_japan": "3.0G", "palace_of_westminster": "3.2G",
        "grand_place_brussels": "3.6G", "sacre_coeur": "3.9G", "brandenburg_gate": "4.0G",
        "taj_mahal": "4.2G", "pantheon_exterior": "4.6G", "buckingham_palace": "5.2G",
        "colosseum_exterior": "6.4G", "st_peters_square": "8.1G", "trevi_fountain": "11G",
        "notre_dame_front_facade": "13G",
    }

    @staticmethod
    def _read_calibration(path):
        # Each image has calibration_<image>.h5 with intrinsics K, rotation R, translation T.
        import h5py
        with h5py.File(path, "r") as f:
            keys = {k.lower(): k for k in f.keys()}
            if not all(k in keys for k in ("k", "r", "t")):
                raise KeyError(f"{Path(path).name}: expected keys K, R, T; found {list(f.keys())}")
            return (np.asarray(f[keys["k"]][()]), np.asarray(f[keys["r"]][()]),
                    np.asarray(f[keys["t"]][()]).ravel())

    @staticmethod
    def _has_poses(folder):
        # Poses come either as per-image calibration files or as a COLMAP model.
        return any(folder.rglob("calibration_*.h5")) or any(folder.rglob("images.bin")) or any(folder.rglob("images.txt"))

    @staticmethod
    def _describe(folder, limit=15):
        # Summary of a folder's contents, shown when the expected files aren't found.
        files = [p for p in Path(folder).rglob("*") if p.is_file()]
        counts = {}
        for p in files:
            counts[p.suffix.lower() or "(none)"] = counts.get(p.suffix.lower() or "(none)", 0) + 1
        dirs = sorted({str(p.parent.relative_to(folder)) for p in files})
        lines = [f"{len(files)} files. File types: {dict(sorted(counts.items(), key=lambda kv: -kv[1]))}",
                 "Folders containing files:"] + [f"   {d}" for d in dirs[:limit]]
        return "\n".join(lines)

    @staticmethod
    def _read_colmap_model(model_dir):
        # Read poses and cameras from a COLMAP model (needs pycolmap).
        import pycolmap
        rec = pycolmap.Reconstruction(str(model_dir))
        poses, cameras = {}, {}
        for im in rec.images.values():
            if hasattr(im, "cam_from_world"):
                T = im.cam_from_world() if callable(im.cam_from_world) else im.cam_from_world
                R, t = np.asarray(T.rotation.matrix()), np.asarray(T.translation)
            else:
                R, t = np.asarray(im.rotmat()), np.asarray(im.tvec)
            poses[im.name] = (R, t, im.camera_id)
        for cid, cam in rec.cameras.items():
            model = cam.model.name if hasattr(cam.model, "name") else str(cam.model_name)
            cameras[cid] = (model, cam.width, cam.height, list(cam.params))
        return poses, cameras

    def _source(self, scene):
        # 1. An extracted folder.
        for raw in self.raw_dirs():
            folder = raw / scene
            if folder.exists() and self._has_poses(folder):
                return folder
        # 2. The archive (downloaded if missing), extracted to scratch space.
        archive = self.find_raw(f"{scene}.tar.gz") or download(self.URL.format(scene=scene),
                                                                self.raw_dir() / f"{scene}.tar.gz")
        return extract(archive, tmp_dir("phototourism"))

    def prepare(self, scene, n_images=60, anchor=None):
        if self.is_prepared(scene):
            print(f"phototourism/{scene} is already prepared"); return
        src = self._source(scene)
        if not any(src.rglob("calibration_*.h5")):
            self._prepare_from_colmap(scene, src, n_images, anchor)
            return
        # 1. Read every image's pose from its calibration file.
        images = {p.stem: p for p in list_images(src)}
        poses = {}
        for cf in src.rglob("calibration_*.h5"):
            stem = cf.stem[len("calibration_"):]
            if stem in images:
                K, R, t = self._read_calibration(cf)
                poses[stem] = (R, t, K)
        if not poses:
            raise RuntimeError("Calibration files were found, but none match an image.\n" + self._describe(src))
        print(f"   {len(poses)} images with poses in the full scene (from calibration files)")
        # 2. Keep a cluster of overlapping images.
        chosen = select_cluster(poses, n_images, anchor=anchor)
        image_dir = images[chosen[0]].parent
        # 3. Write their ground truth (one pinhole camera per image) and import.
        gt_poses, cameras = {}, {}
        for cid, stem in enumerate(chosen, start=1):
            R, t, K = poses[stem]
            h, w = cv2.imread(str(images[stem])).shape[:2]
            cameras[cid] = ("PINHOLE", w, h, [K[0, 0], K[1, 1], K[0, 2], K[1, 2]])
            gt_poses[images[stem].relative_to(image_dir).as_posix()] = (R, t, cid)
        with tempfile.TemporaryDirectory() as gt_dir:
            write_colmap_text(gt_dir, gt_poses, cameras)
            n = pdx.import_scene(self.name, scene, image_dir, gt_dir=gt_dir,
                                 source=self.URL.format(scene=scene),
                                 notes=f"cluster of {len(chosen)} images (seed {pdx.DATA_SEED})")
        shutil.rmtree(tmp_dir("phototourism"), ignore_errors=True)
        print(f"Prepared phototourism/{scene}: {n} images with reference poses")

    def _prepare_from_colmap(self, scene, src, n_images, anchor):
        # Poses stored as a COLMAP reconstruction (images.bin / images.txt).
        models = sorted({p.parent for p in list(src.rglob("images.bin")) + list(src.rglob("images.txt"))})
        if not models:
            raise RuntimeError("No camera poses found: neither calibration_*.h5 files nor a COLMAP model "
                               "(images.bin or images.txt). Contents of the archive:\n" + self._describe(src))
        model_dir = models[0]
        poses, cameras = self._read_colmap_model(model_dir)
        print(f"   {len(poses)} images with poses in the full scene (from the COLMAP model in {model_dir.relative_to(src)})")

        # COLMAP names are relative to an image folder; find the folder that contains them.
        sample = sorted(poses)[:5]
        candidates = [d for d in [model_dir.parent / "images", model_dir.parent.parent / "images"] +
                      [p for p in src.rglob("images") if p.is_dir()]
                      if d.is_dir() and all((d / n).exists() for n in sample)]
        if not candidates:
            raise RuntimeError("Found the COLMAP model but not the folder holding its images.\n" + self._describe(src))
        image_dir = candidates[0]
        poses = {n: p for n, p in poses.items() if (image_dir / n).exists()}

        # Keep a cluster of overlapping images, write their ground truth, and import them.
        chosen = select_cluster(poses, n_images, anchor=anchor)
        used = {poses[n][2] for n in chosen}
        with tempfile.TemporaryDirectory() as gt_dir:
            write_colmap_text(gt_dir, {n: poses[n] for n in chosen}, {c: cameras[c] for c in used})
            n = pdx.import_scene(self.name, scene, image_dir, gt_dir=gt_dir,
                                 source=self.URL.format(scene=scene),
                                 notes=f"cluster of {len(chosen)} images (seed {pdx.DATA_SEED}); poses from the COLMAP model")
        shutil.rmtree(tmp_dir("phototourism"), ignore_errors=True)
        print(f"Prepared phototourism/{scene}: {n} images with reference poses")
