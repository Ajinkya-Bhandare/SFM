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
                           select_cluster, write_colmap_text)

# ====================================================================== ETH3D
class ETH3DLoader(DatasetLoader):
    name = "eth3d"
    description = "ETH3D high-res multi-view: indoor and outdoor scenes with laser-scanned poses"
    SCENES = ["courtyard", "delivery_area", "electro", "facade", "kicker", "meadow", "office",
              "pipes", "playground", "relief", "relief_2", "terrace", "terrains"]
    URL = "https://www.eth3d.net/data/{scene}_dslr_undistorted.7z"

    def _source(self, scene):
        # 1. An extracted scene folder already in Drive (either eth3d/<scene>/ or eth3d/<scene>/<scene>/).
        for folder in [self.raw_dir() / scene, self.raw_dir() / scene / scene]:
            if (folder / "dslr_calibration_undistorted").exists():
                return folder
        # 2. The archive in Drive (downloaded now if missing), extracted to local disk.
        archive = self.raw_dir() / f"{scene}_dslr_undistorted.7z"
        download(self.URL.format(scene=scene), archive)
        work = extract(archive, Path("/content/tmp_eth3d"))
        return work / scene

    def prepare(self, scene):
        if self.is_prepared(scene):
            print(f"eth3d/{scene} is already prepared"); return
        src = self._source(scene)
        n = pdx.import_scene(self.name, scene, src / "images",
                             gt_dir=src / "dslr_calibration_undistorted",
                             source=self.URL.format(scene=scene), single_camera=True)
        shutil.rmtree("/content/tmp_eth3d", ignore_errors=True)
        print(f"Prepared eth3d/{scene}: {n} images with ground-truth poses")
