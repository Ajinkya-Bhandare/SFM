"""
Loader for the Mermaid Underwater Dataset (SEAL/EPITA, SEANOE doi 10.17882/97987).

1244 nadir GoPro photos of one ~150 m2 site at ~18.7 m depth, with a reference pose per image
from a multi-view bundle adjustment (Agisoft Metashape XML) and the camera's self-calibration.
The poses are a reference reconstruction (pseudo ground truth) in an arbitrary frame and scale;
evaluate with Sim(3) alignment. License CC BY-NC-ND 4.0: do not redistribute the prepared images.

Raw files under data/mermaid/ (original SEANOE record names or the download ids both work):
    SR202204_LDM-S_D01/  or 107179/SR202204_LDM-S_D01/  or the zip   images SR202204_LDM-S_D01_NNNN.JPG
    SR202204_LDM-S_C01_camera_poses.xml  or 107177.xml               reference poses
    SR202204_LDM-S_calibration.yaml                                  calibration from the SEANOE record
    SR202204_LDM-S_D00_GroundTruth_network.stl  or 107176.stl        GCP network (not used here)

The photos are distorted and the pipeline is pinhole-only, so prepare() undistorts the selected
images with the calibration and stores the resulting PINHOLE K as the scene's ground-truth camera.
"""
import json
import shutil
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

import cv2
import numpy as np

import prepared_data as pdx
from loader_common import DatasetLoader, IMAGE_EXTS, extract, select_cluster, tmp_dir, write_colmap_text


# ====================================================================== Mermaid
class MermaidLoader(DatasetLoader):
    name = "mermaid"
    description = "Mermaid underwater site (SEANOE): 1244 nadir photos with reference BA poses"
    ALIASES = ("Mermaid",)
    DATASET_ID = "SR202204_LDM-S"
    DOI = "https://doi.org/10.17882/97987"
    DEFAULT_SCENE = "sirene"
    POSE_FILES = ("SR202204_LDM-S_C01_camera_poses.xml", "107177.xml")
    CALIB_FILES = ("SR202204_LDM-S_calibration.yaml", "SR202204_LDM-S_calibration.yml")
    IMAGE_ZIPS = ("SR202204_LDM-S_D01.zip", "107179.zip")
    IMAGE_PREFIX = "SR202204_LDM-S_D01_"

    # ------------------------------------------------------------------ raw files
    def scenes(self):
        """One site; any scene name works (different names let you keep different image selections)."""
        return [self.DEFAULT_SCENE] if self._find(self.POSE_FILES, required=False) else []

    def _find(self, names, required=True):
        for n in names:
            p = self.find_raw(n)
            if p is not None:
                return p
        for d in self.raw_dirs():                 # also look one level down (e.g. an unzipped record)
            for n in names:
                hits = sorted(d.glob(f"*/{n}"))
                if hits:
                    return hits[0]
        if required:
            raise FileNotFoundError(f"None of {list(names)} found under {[str(d) for d in self.raw_dirs()] or self.raw_dir()}")
        return None

    def _image_files(self):
        """{stem: path} of the dataset's photos, from an extracted folder or the zip."""
        def collect(root):
            return {p.stem: p for p in Path(root).rglob(f"{self.IMAGE_PREFIX}*")
                    if p.suffix.lower() in IMAGE_EXTS and not p.name.startswith("._")}
        for d in self.raw_dirs():
            found = collect(d)
            if found:
                return found
        archive = self._find(self.IMAGE_ZIPS, required=False)
        if archive is None:
            raise FileNotFoundError(f"No {self.IMAGE_PREFIX}*.JPG images or {list(self.IMAGE_ZIPS)} under {self.raw_dir()}")
        return collect(extract(archive, tmp_dir("mermaid")))

    # ------------------------------------------------------------------ ground truth
    @staticmethod
    def read_poses(xml_path):
        """{label: {"c2w": (4,4), "rotation_covariance": (3,3), "location_covariance": (3,3),
        "orientation": int, "id": int}}, in camera-id order.

        <transform> is Metashape's camera-to-chunk matrix (row-major 4x4): camera-to-world in the
        model's own frame. Camera axes are x right, y down, z forward, as in OpenCV.
        """
        out = {}
        for cam in ET.parse(xml_path).getroot().iter("camera"):
            def mat(tag, shape):
                el = cam.find(tag)
                return None if el is None or not (el.text or "").split() else \
                    np.array(el.text.split(), dtype=float).reshape(shape)
            T = mat("transform", (4, 4))
            if T is None:                       # camera that Metashape could not align
                continue
            if not np.allclose(T[3], [0, 0, 0, 1], atol=1e-9):
                raise ValueError(f"{xml_path}: camera {cam.get('label')} transform's last row is {T[3]}")
            o = cam.find("orientation")
            out[cam.get("label")] = {"id": int(cam.get("id")), "c2w": T,
                                     "rotation_covariance": mat("rotation_covariance", (3, 3)),
                                     "location_covariance": mat("location_covariance", (3, 3)),
                                     "orientation": int(o.text) if o is not None and o.text else 1}
        return dict(sorted(out.items(), key=lambda kv: kv[1]["id"]))

    @staticmethod
    def read_calibration(path):
        import yaml
        cal = yaml.safe_load(Path(path).read_text())
        missing = [k for k in ("F", "Cx", "Cy", "K1", "K2", "K3", "P1", "P2", "image_size") if k not in cal]
        if missing:
            raise KeyError(f"{path}: missing {missing}")
        return cal

    @staticmethod
    def opencv_intrinsics(cal, width, height):
        """Metashape frame-camera calibration -> OpenCV (K, dist) for an image of width x height.

        Metashape: principal point is an offset from the image centre, pixel origin at the image corner;
        tangential P1/P2 are swapped relative to OpenCV's p1/p2. Scaled if the image is resized.
        """
        w0, h0 = cal["image_size"]
        sx, sy = width / w0, height / h0
        K = np.array([[cal["F"] * sx, 0.0, (w0 / 2 + cal["Cx"]) * sx - 0.5],
                      [0.0, cal["F"] * sy, (h0 / 2 + cal["Cy"]) * sy - 0.5],
                      [0.0, 0.0, 1.0]])
        dist = np.array([cal["K1"], cal["K2"], cal["P2"], cal["P1"], cal["K3"]], dtype=float)
        return K, dist

    # ------------------------------------------------------------------ selection
    @staticmethod
    def _select(labels, poses, max_images, selection, start, step, anchor):
        n = len(labels)
        if selection == "all" or not max_images or max_images >= n and selection != "range":
            return list(labels)
        if selection == "even":                  # spread over the whole survey
            idx = np.unique(np.round(np.linspace(0, n - 1, int(max_images))).astype(int))
            return [labels[i] for i in idx]
        if selection == "range":                 # one strip of consecutive frames
            return list(labels[int(start)::int(step or 1)][:int(max_images)])
        if selection == "cluster":               # the cameras closest to one anchor camera
            if anchor is None:                   # default: the camera nearest the middle of the site
                C = np.array([poses[k]["c2w"][:3, 3] for k in labels])
                anchor = labels[int(np.argmin(np.linalg.norm(C - np.median(C, axis=0), axis=1)))]
            w2c = {}
            for k in labels:
                R = poses[k]["c2w"][:3, :3].T
                w2c[k] = (R, -R @ poses[k]["c2w"][:3, 3])
            chosen = set(select_cluster(w2c, int(max_images), anchor=anchor, max_angle_deg=90.0))
            return [k for k in labels if k in chosen]
        raise ValueError(f"selection must be even, range, cluster or all, not {selection!r}")

    # ------------------------------------------------------------------ prepare
    def prepare(self, scene=None, max_images=120, selection="cluster", start=0, step=None, anchor=None,
                max_side=None, alpha=0.0, jpeg_quality=95):
        """Undistort a selection of the photos into data_prepared/mermaid/<scene>.

        max_images : how many photos to keep (None or selection="all": all 1244)
        selection  : "cluster" (default): the max_images cameras closest to `anchor` (an image label;
                         default the camera nearest the site centre). 120 cameras cover ~3 x 3 m seen
                         from 8-12 survey passes, so they overlap well.
                     "range": frames start, start+step, ... (one strip of the survey)
                     "even": spread over the whole survey (photos more than ~5 frames apart rarely
                         match, so this only works with many images)
                     "all": every photo
        max_side   : downscale so the longer side is at most this many pixels (None: full 3840 px)
        alpha      : 0 crops the undistorted image to valid pixels only, 1 keeps every source pixel
                     (black borders); see cv2.getOptimalNewCameraMatrix
        """
        scene = scene or self.DEFAULT_SCENE
        if self.is_prepared(scene):
            print(f"mermaid/{scene} is already prepared"); return

        pose_file = self._find(self.POSE_FILES)
        cal_file = self._find(self.CALIB_FILES)
        poses = self.read_poses(pose_file)
        cal = self.read_calibration(cal_file)
        files = self._image_files()

        labels = [k for k in poses if k in files]
        if not labels:
            raise RuntimeError(f"No photo matches a camera label in {pose_file.name}")
        if len(labels) < len(poses):
            print(f"Warning: {len(poses) - len(labels)} posed cameras have no photo")
        odd = [k for k in labels if poses[k]["orientation"] != 1]
        if odd:
            print(f"Warning: {len(odd)} cameras have orientation != 1 (rotated images), e.g. {odd[:3]}")
        chosen = self._select(labels, poses, max_images, selection, start, step, anchor)

        # One undistortion map for every photo (single camera, fixed size).
        img0 = cv2.imread(str(files[chosen[0]]), cv2.IMREAD_COLOR)
        if img0 is None:
            raise RuntimeError(f"Cannot read {files[chosen[0]]}")
        h, w = img0.shape[:2]
        if [w, h] != list(cal["image_size"]):
            print(f"Warning: photos are {w}x{h}, calibration is for {cal['image_size']}; scaling K")
        K, dist = self.opencv_intrinsics(cal, w, h)
        K_new, _ = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), float(alpha), (w, h))
        map1, map2 = cv2.initUndistortRectifyMap(K, dist, None, K_new, (w, h), cv2.CV_16SC2)
        scale = 1.0
        if max_side and max(w, h) > max_side:
            scale = float(max_side) / max(w, h)
        out_w, out_h = int(round(w * scale)), int(round(h * scale))
        K_out = K_new.copy()
        K_out[0] *= out_w / w
        K_out[1] *= out_h / h

        root = pdx.scene_root(self.name, scene)
        img_dir = root / "images"
        img_dir.mkdir(parents=True, exist_ok=True)
        names, gt = [], {}
        for i, k in enumerate(chosen):
            src = files[k]
            name = f"{k}.jpg"
            dst = img_dir / name
            if not dst.exists():
                img = img0 if i == 0 else cv2.imread(str(src), cv2.IMREAD_COLOR)
                und = cv2.remap(img, map1, map2, cv2.INTER_LINEAR)
                if scale != 1.0:
                    und = cv2.resize(und, (out_w, out_h), interpolation=cv2.INTER_AREA)
                cv2.imwrite(str(dst), und, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
            c2w = poses[k]["c2w"]
            R = c2w[:3, :3].T                          # camera-to-world -> world-to-camera
            gt[name] = (R, -R @ c2w[:3, 3], 1)
            names.append(name)
            if (i + 1) % 50 == 0 or i + 1 == len(chosen):
                print(f"  undistorted {i + 1}/{len(chosen)}")

        cameras = {1: ("PINHOLE", out_w, out_h, [K_out[0, 0], K_out[1, 1], K_out[0, 2], K_out[1, 2]])}
        with tempfile.TemporaryDirectory() as gt_dir:
            write_colmap_text(gt_dir, gt, cameras)
            n = pdx.import_scene(
                self.name, scene, img_dir, gt_dir=gt_dir, single_camera=True, source=self.DOI,
                notes=(f"{len(names)} of {len(labels)} photos ({selection}); undistorted with the SEANOE "
                       f"calibration (alpha={alpha}){f', resized to {out_w}x{out_h}' if scale != 1 else ''}; "
                       "reference poses from a multi-view bundle adjustment (pseudo ground truth, "
                       "arbitrary frame and scale); CC BY-NC-ND 4.0"))

        # Extra ground truth the COLMAP files cannot hold.
        (root / "gt" / "pose_covariances.json").write_text(json.dumps(
            {nm: {"rotation_covariance": poses[k]["rotation_covariance"].tolist()
                  if poses[k]["rotation_covariance"] is not None else None,
                  "location_covariance": poses[k]["location_covariance"].tolist()
                  if poses[k]["location_covariance"] is not None else None}
             for nm, k in zip(names, chosen)}, indent=1))
        (root / "gt" / "undistortion.json").write_text(json.dumps(
            {"calibration_file": cal_file.name, "pose_file": pose_file.name,
             "source_size": [w, h], "output_size": [out_w, out_h], "alpha": float(alpha),
             "K_distorted_opencv": K.tolist(), "dist_opencv_k1k2p1p2k3": dist.tolist(),
             "K_undistorted": K_out.tolist(), "selection": selection, "max_images": max_images,
             "start": start, "step": step, "anchor": anchor}, indent=1))
        shutil.copy2(cal_file, root / "gt" / cal_file.name)
        print(f"Prepared mermaid/{scene}: {n} undistorted photos with reference poses "
              f"(K fx={K_out[0, 0]:.1f} cx={K_out[0, 2]:.1f} cy={K_out[1, 2]:.1f}, {out_w}x{out_h})")
