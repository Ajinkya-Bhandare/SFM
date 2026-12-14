"""
Loader for C3VD colonoscopy video with ground-truth camera poses.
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

# ====================================================================== C3VD
class C3VDLoader(DatasetLoader):
    name = "c3vd"
    description = "C3VD colonoscopy video with ground-truth camera poses"
    ALIASES = ("C3VD",)
    _EXCLUDE = ("depth", "normal", "flow", "occlusion", "coverage")

    def scenes(self):
        """Videos found under raw_dir(): folders or zip files that contain a pose.txt
        (other downloads, such as the 3D models of the colon molds, are left out)."""
        import zipfile
        found = set()
        for p in (p for d in self.raw_dirs() for p in d.iterdir()):
            if p.is_dir() and any(p.rglob("pose.txt")):
                found.add(p.name)
            elif p.suffix == ".zip":
                try:
                    with zipfile.ZipFile(p) as z:
                        if any(n.endswith("pose.txt") for n in z.namelist()):
                            found.add(p.stem)
                except zipfile.BadZipFile:
                    pass
        return sorted(found)

    def _source(self, video):
        # C3VD has no single download link; put each video's folder or zip under raw_dir().
        for raw in self.raw_dirs():
            folder = raw / video
            if folder.exists() and any(folder.rglob("pose.txt")):
                return folder
        archive = self.find_raw(f"{video}.zip")
        if archive is not None:
            return extract(archive, tmp_dir("c3vd") / video)
        raise FileNotFoundError(f"Put the C3VD video '{video}' (folder or zip) in {self.raw_dir()}")

    def _frames(self, folder):
        pngs = list(folder.rglob("*.png"))
        color = [p for p in pngs if "color" in p.stem.lower()]
        frames = color or [p for p in pngs if not any(x in p.stem.lower() for x in self._EXCLUDE)]
        def index(p):
            m = re.match(r"(\d+)", p.stem)
            return int(m.group(1)) if m else -1
        return sorted(frames, key=index)

    @staticmethod
    def _poses(pose_file):
        # One 4x4 camera-to-world matrix per line, flattened (row-major on the dataset page).
        # If the last row isn't [0, 0, 0, 1], the file is column-major and is transposed.
        mats = []
        for line in Path(pose_file).read_text().splitlines():
            vals = [float(v) for v in re.split(r"[,\s]+", line.strip()) if v]
            if len(vals) < 16:
                continue
            M = np.array(vals[-16:]).reshape(4, 4)
            if not np.allclose(M[3], [0, 0, 0, 1], atol=1e-6) and np.allclose(M.T[3], [0, 0, 0, 1], atol=1e-6):
                M = M.T
            mats.append(M)
        return mats

    def prepare(self, video, max_images=60):
        if self.is_prepared(video):
            print(f"c3vd/{video} is already prepared"); return
        src = self._source(video)
        frames = self._frames(src)
        mats = self._poses(next(src.rglob("pose.txt")))
        if not frames:
            raise FileNotFoundError(f"No color frames (.png) found under {src}")
        if len(mats) != len(frames):
            print(f"Warning: {len(frames)} frames but {len(mats)} poses; pairing the first {min(len(frames), len(mats))} in order")
        n = min(len(frames), len(mats))
        # Consecutive frames are nearly identical, so keep evenly spaced ones.
        step = max(1, n // max_images)
        keep = list(range(0, n, step))[:max_images]
        h, w = cv2.imread(str(frames[0])).shape[:2]
        gt_poses = {}
        for i in keep:
            c2w = mats[i]
            R = c2w[:3, :3].T                    # camera-to-world -> world-to-camera
            t = -R @ c2w[:3, 3]
            gt_poses[frames[i].relative_to(src).as_posix()] = (R, t, 1)
        with tempfile.TemporaryDirectory() as gt_dir:
            write_colmap_text(gt_dir, gt_poses, {1: ("UNKNOWN", w, h, [])})
            n_imp = pdx.import_scene(self.name, video, src, gt_dir=gt_dir, single_camera=True,
                                     source=str(src),
                                     notes=f"one frame in every {step}; fisheye camera, settings estimated by COLMAP")
        print(f"Prepared c3vd/{video}: {n_imp} frames (one in every {step}) with ground-truth poses")
