"""
Loader for SQUID underwater stereo photos (no camera poses).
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

# ====================================================================== SQUID
class SQUIDLoader(DatasetLoader):
    name = "squid"
    description = "SQUID: underwater stereo pairs from four dive sites (no camera poses here)"
    has_ground_truth = False
    SITES = {  # download links and sizes from the dataset page
        "Katzaa":     ("https://www.dropbox.com/sh/3hxahxhhah4vi4s/AAAJB2eSXEaphWMLKQTb9E_La/Katzaa?dl=1", "11.3GB"),
        "Michmoret":  ("https://www.dropbox.com/sh/3hxahxhhah4vi4s/AAB2bQX7JkHovidNl4Pa5blDa/Michmoret?dl=1", "15.75GB"),
        "Nachsholim": ("https://www.dropbox.com/sh/3hxahxhhah4vi4s/AAB6OHhIFRrbH84iGV_ZxyGBa/Nachsholim?dl=1", "9.8GB"),
        "Satil":      ("https://www.dropbox.com/sh/3hxahxhhah4vi4s/AACYmvcbNepljTstKiHPRSNDa/Satil?dl=1", "5.8GB"),
    }
    # Distance maps, calibration images, etc. "dist" only counts at the start of a word, so that
    # undistorted photos (e.g. LFT_3875resizedUndistort.tif) are not skipped as distance maps.
    _SKIP = re.compile(r"depth|(?<![a-z])dist|disp|mask|calib|trans|checker", re.IGNORECASE)
    # Each photo comes as <stem>.tif (raw, with lens distortion) and <stem>resizedUndistort.tif
    # (undistorted, half resolution).
    _UNDISTORTED = "resizedundistort"
    VARIANTS = ("undistorted", "raw")

    def _source(self, site):
        # 1. An extracted site folder.
        for raw in self.raw_dirs():
            folder = raw / site
            if folder.exists() and list_images(folder):
                return folder
        # 2. The site zip (downloaded if missing), extracted to scratch space.
        url, _ = self.SITES[site]
        archive = self.find_raw(f"{site}.zip") or download(url, self.raw_dir() / f"{site}.zip")
        return extract(archive, tmp_dir("squid") / site)

    def _photos(self, folder, variant="undistorted"):
        """
        The photographs: TIF preferred over JPG/PNG, distance maps and calibration images skipped.
        variant "undistorted" takes the undistorted version of each photo where there is one
        (the pipeline assumes a pinhole camera); "raw" takes the original photos only.
        """
        if variant not in self.VARIANTS:
            raise ValueError(f"variant must be one of {self.VARIANTS}, not {variant!r}")
        imgs = [p for p in list_images(folder) if not self._SKIP.search(p.stem)]
        tifs = [p for p in imgs if p.suffix.lower() in (".tif", ".tiff")]
        imgs = tifs or imgs
        undist = {p.parent / p.stem.lower().replace(self._UNDISTORTED, ""): p
                  for p in imgs if self._UNDISTORTED in p.stem.lower()}
        raw = [p for p in imgs if self._UNDISTORTED not in p.stem.lower()]
        if variant == "raw":
            return raw or imgs
        return [undist.get(p.parent / p.stem.lower(), p) for p in raw] if raw else imgs

    @staticmethod
    def to_8bit(img):
        # The TIFs are linear 16-bit images, which look very dark when read directly.
        # Stretch between the 0.5th and 99.5th percentiles (same scale for all channels,
        # to keep color ratios) and apply a standard gamma of 1/2.2.
        if img.dtype == np.uint8:
            return img
        x = img.astype(np.float32)
        lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
        x = np.clip((x - lo) / max(hi - lo, 1e-6), 0, 1) ** (1 / 2.2)
        return (x * 255).round().astype(np.uint8)

    def prepare(self, site, max_images=None, variant="undistorted", scene=None):
        """Prepared as squid/<site> (undistorted) or squid/<site>_raw, unless scene names it."""
        scene = scene or (site if variant == "undistorted" else f"{site}_{variant}")
        if self.is_prepared(scene):
            print(f"squid/{scene} is already prepared"); return
        src = self._source(site)
        photos = self._photos(src, variant)
        if max_images:
            photos = photos[:max_images]
        if not photos:
            raise RuntimeError(f"No photographs found under {src}")
        # Convert every photo to an 8-bit PNG with the same procedure, then import them.
        with tempfile.TemporaryDirectory() as tmp:
            for p in photos:
                img = cv2.imread(str(p), cv2.IMREAD_UNCHANGED)
                if img is None:
                    continue
                out = Path(tmp) / p.relative_to(src).with_suffix(".png")
                out.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(out), self.to_8bit(img))
            n = pdx.import_scene(self.name, scene, tmp, source=self.SITES[site][0],
                                 notes=f"{variant} photos; linear TIFs converted to 8-bit "
                                       "(percentile stretch, gamma 1/2.2); no ground-truth poses")
        print(f"Prepared squid/{scene}: {n} {variant} images (completeness results only, no poses)")
