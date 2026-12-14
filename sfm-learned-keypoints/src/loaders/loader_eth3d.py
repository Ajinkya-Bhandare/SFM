"""
Loader for ETH3D high-res multi-view scenes with laser-scanned ground-truth poses.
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

# ====================================================================== ETH3D
class ETH3DLoader(DatasetLoader):
    name = "eth3d"
    description = "ETH3D high-res multi-view: indoor and outdoor scenes with laser-scanned poses"
    SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office",
              "pipes", "playground", "relief", "relief_2", "terrace", "terrains"]
    URL = "https://www.eth3d.net/data/{scene}_dslr_undistorted.7z"

    # Folder made by extracting the all-scenes archive multi_view_training_dslr_undistorted.7z
    ALL_SCENES = "multi_view_training_dslr_undistorted"

    def _source(self, scene):
        # 1. An extracted scene folder: eth3d/<scene>/, eth3d/<scene>/<scene>/,
        #    or eth3d/multi_view_training_dslr_undistorted/<scene>/.
        for raw in self.raw_dirs():
            for folder in [raw / scene, raw / scene / scene, raw / self.ALL_SCENES / scene]:
                if (folder / "dslr_calibration_undistorted").exists():
                    return folder
        # 2. An archive (the scene's own, downloaded now if missing, or the all-scenes one),
        #    extracted to scratch space.
        work = tmp_dir("eth3d")
        archive = self.find_raw(f"{scene}_dslr_undistorted.7z") or self.find_raw(f"{self.ALL_SCENES}.7z")
        if archive is None:
            archive = download(self.URL.format(scene=scene), self.raw_dir() / f"{scene}_dslr_undistorted.7z")
        extract(archive, work)
        return work / scene

    def prepare(self, scene):
        if self.is_prepared(scene):
            print(f"eth3d/{scene} is already prepared"); return
        src = self._source(scene)
        gt_dir = src / "dslr_calibration_undistorted"
        # Some scenes list several cameras (slightly different calibrations and image sizes),
        # so they are only marked single-camera when there is exactly one.
        n_cams = len(pdx.read_colmap_cameras_txt(gt_dir / "cameras.txt"))
        n = pdx.import_scene(self.name, scene, src / "images", gt_dir=gt_dir,
                             source=self.URL.format(scene=scene), single_camera=n_cams == 1,
                             notes=f"{n_cams} camera(s) in the calibration")
        shutil.rmtree(tmp_dir("eth3d"), ignore_errors=True)
        print(f"Prepared eth3d/{scene}: {n} images with ground-truth poses ({n_cams} camera(s))")
