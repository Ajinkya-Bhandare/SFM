"""Scalable matching: pair selection, per-image features and a resumable on-disk match store.

The old pipeline matched every pair and kept, for every pair, both images' keypoints *and
descriptors* in memory as cv2 objects. That is O(N^2) descriptors and runs out of memory for a
few hundred images. Here:

  * Only selected pairs are matched (see `select_pairs`): exhaustive for small scenes, image
    retrieval (global descriptors, top-k neighbours) and/or a sequential window for large ones.
  * Detector-based methods (SIFT, ORB, SuperPoint) detect once per image. Keypoints and
    descriptors live in an HDF5 file, and only a small LRU of images is in RAM while matching.
  * Every pair stores just its matched coordinates (float32) and scores. F-RANSAC verification
    writes an inlier mask and F. All of it is independent of K, so changing the intrinsics
    never invalidates the cache.
  * Pairs already in the store are skipped, so an interrupted run resumes where it stopped.

Config (every key is optional):

    matching:
      strategy: auto            # auto | exhaustive | sequential | retrieval | pairs_file, or a list (union)
      exhaustive_max_images: 100   # auto: exhaustive up to this many images, else retrieval (+ sequential)
      num_neighbors: 20         # retrieval: most similar images matched to every image
      sequential_window: 10     # sequential: match every image with the next N (auto adds it for videos)
      retrieval_model: facebook/dinov2-small   # Hugging Face model id, or "thumbnail" (no download)
      retrieval_batch: 16
      pairs_file: null          # text file, one "name_a name_b" per line (hloc / COLMAP format)
      verify_batch: 512         # pairs per F-RANSAC batch (bounds memory)
"""
from __future__ import annotations

import json
import logging
import os
from collections import OrderedDict
from pathlib import Path

import numpy as np
from tqdm import tqdm

log = logging.getLogger("sfm.matching")

STRATEGIES = ("auto", "exhaustive", "sequential", "retrieval", "pairs_file")


# --------------------------------------------------------------------------------------
# Pair selection
# --------------------------------------------------------------------------------------
def _global_descriptors_dino(images, model_id, batch):
    import cv2
    import torch
    from transformers import AutoImageProcessor, AutoModel

    device = "cuda" if torch.cuda.is_available() else "cpu"
    processor = AutoImageProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device).eval()
    out = []
    for s in tqdm(range(0, len(images), batch), desc="Retrieval descriptors"):
        rgb = []
        for i in range(s, min(s + batch, len(images))):
            img = images[i]
            scale = 448.0 / max(img.shape[:2])   # the model sees ~224 px; avoid batching 24 MP images
            if scale < 1:
                img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
            rgb.append(np.ascontiguousarray(img[:, :, ::-1]))
        inputs = processor(images=rgb, return_tensors="pt").to(device)
        with torch.inference_mode():
            h = model(**inputs).last_hidden_state            # (B, 1 + patches, D)
        cls = torch.nn.functional.normalize(h[:, 0], dim=-1)
        # GeM-pooled patch tokens carry more spatial layout than the CLS token alone.
        patches = h[:, 1:].clamp(min=1e-6).pow(3).mean(1).pow(1 / 3)
        patches = torch.nn.functional.normalize(patches, dim=-1)
        out.append(torch.cat([cls, patches], dim=-1).float().cpu().numpy())
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return np.concatenate(out)


def _global_descriptors_thumbnail(images, size=32):
    import cv2

    out = []
    for i in tqdm(range(len(images)), desc="Retrieval thumbnails"):
        g = cv2.cvtColor(images[i], cv2.COLOR_BGR2GRAY)
        g = cv2.resize(g, (size, size), interpolation=cv2.INTER_AREA).astype(np.float32).ravel()
        out.append(g - g.mean())
    return np.stack(out)


def global_descriptors(images, names, model_id, batch, cache_dir):
    """L2-normalized (N, D) global image descriptors, cached in cache_dir."""
    tag = model_id.replace("/", "_")
    path = Path(cache_dir) / f"retrieval_{tag}.npz"
    if path.exists():
        d = np.load(path, allow_pickle=False)
        if list(d["names"]) == list(names):
            log.info("Loaded cached retrieval descriptors from %s", path)
            return d["desc"]
    desc = None
    if model_id != "thumbnail":
        try:
            desc = _global_descriptors_dino(images, model_id, batch)
        except Exception as e:  # offline, no transformers, out of memory, ...
            log.warning("Retrieval model %s failed (%s); falling back to image thumbnails, which only "
                        "work for strongly overlapping sequences.", model_id, e)
    if desc is None:
        desc = _global_descriptors_thumbnail(images)
    desc = desc / (np.linalg.norm(desc, axis=1, keepdims=True) + 1e-12)
    np.savez(path, desc=desc.astype(np.float32), names=np.array(names))
    return desc


def _retrieval_pairs(desc, k):
    """Top-k most similar images per image (cosine), computed in row blocks to bound memory."""
    n = len(desc)
    k = min(k, n - 1)
    pairs = set()
    for s in range(0, n, 1024):
        sim = desc[s:s + 1024] @ desc.T
        for r in range(sim.shape[0]):
            sim[r, s + r] = -np.inf
        nn = np.argpartition(-sim, k - 1, axis=1)[:, :k] if k > 0 else np.zeros((len(sim), 0), int)
        for r, row in enumerate(nn):
            i = s + r
            for j in row:
                pairs.add((min(i, int(j)), max(i, int(j))))
    return pairs


def select_pairs(cfg: dict, names: list, images, cache_dir, sequential_hint: bool = False) -> list:
    """Image pairs (i < j) to match, sorted. See the module docstring for the config."""
    n = len(names)
    strategy = cfg.get("strategy", "auto")
    strategies = [strategy] if isinstance(strategy, str) else list(strategy)
    strategies = [s.lower() for s in strategies]
    for s in strategies:
        if s not in STRATEGIES:
            raise ValueError(f"matching.strategy {s!r} is not one of {STRATEGIES}")
    if strategies == ["auto"]:
        if n <= int(cfg.get("exhaustive_max_images", 100)):
            strategies = ["exhaustive"]
        else:
            strategies = ["retrieval"] + (["sequential"] if sequential_hint else [])
        log.info("matching.strategy auto -> %s (%d images)", strategies, n)

    pairs = set()
    if "exhaustive" in strategies:
        pairs.update((i, j) for i in range(n) for j in range(i + 1, n))
    if "sequential" in strategies:
        w = int(cfg.get("sequential_window", 10))
        pairs.update((i, j) for i in range(n) for j in range(i + 1, min(n, i + 1 + w)))
    if "retrieval" in strategies:
        desc = global_descriptors(images, names, cfg.get("retrieval_model", "facebook/dinov2-small"),
                                  int(cfg.get("retrieval_batch", 16)), cache_dir)
        pairs.update(_retrieval_pairs(desc, int(cfg.get("num_neighbors", 20))))
    if "pairs_file" in strategies:
        index = {nm: i for i, nm in enumerate(names)}
        missing = 0
        for line in Path(cfg["pairs_file"]).read_text().splitlines():
            parts = line.split()
            if len(parts) < 2 or line.startswith("#"):
                continue
            if parts[0] in index and parts[1] in index and parts[0] != parts[1]:
                a, b = index[parts[0]], index[parts[1]]
                pairs.add((min(a, b), max(a, b)))
            else:
                missing += 1
        if missing:
            log.warning("pairs_file: %d lines name images that are not in this scene", missing)
    total = n * (n - 1) // 2
    log.info("Selected %d of %d possible pairs (%.1f%%), %.1f pairs per image",
             len(pairs), total, 100.0 * len(pairs) / max(total, 1), 2.0 * len(pairs) / max(n, 1))
    return sorted(pairs)


# --------------------------------------------------------------------------------------
# On-disk store
# --------------------------------------------------------------------------------------
class MatchStore:
    """HDF5 store of per-image features and per-pair matches (all independent of K).

        /features/<i>/keypoints   (N, 2) float32           detector-based methods only
        /features/<i>/descriptors (N, D)
        /matches/<i>_<j>/pts0, pts1 (M, 2) float32, scores (M,) float32
        /verified/<i>_<j>/inliers (M,) bool, F (3, 3) float64; attrs ok (bool)
    """

    def __init__(self, path, names):
        import h5py

        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            self.f = h5py.File(self.path, "a")
        except OSError as e:  # e.g. killed mid-write
            bad = self.path.with_suffix(".corrupt.h5")
            log.warning("Match store %s is unreadable (%s); moving it to %s and starting over.", self.path, e, bad)
            os.replace(self.path, bad)
            self.f = h5py.File(self.path, "a")
        stored = self.f.attrs.get("names")
        if stored is not None and json.loads(stored) != list(names):
            log.warning("Match store %s was built for a different image list; starting over.", self.path)
            self.f.close()
            os.remove(self.path)
            self.f = h5py.File(self.path, "a")
        self.f.attrs["names"] = json.dumps(list(names))
        for g in ("features", "matches", "verified"):
            self.f.require_group(g)

    @staticmethod
    def key(i, j):
        return f"{i}_{j}"

    # features
    def has_features(self, i):
        return str(i) in self.f["features"]

    def put_features(self, i, kps, desc):
        g = self.f["features"].require_group(str(i))
        for name, arr in (("keypoints", np.asarray(kps, np.float32).reshape(-1, 2)), ("descriptors", desc)):
            if name in g:
                del g[name]
            g.create_dataset(name, data=arr)

    def get_features(self, i):
        g = self.f["features"][str(i)]
        return g["keypoints"][()], g["descriptors"][()]

    def num_keypoints(self, i):
        return self.f["features"][str(i)]["keypoints"].shape[0] if self.has_features(i) else 0

    # matches
    def has_matches(self, i, j):
        return self.key(i, j) in self.f["matches"]

    def put_matches(self, i, j, pts0, pts1, scores):
        k = self.key(i, j)
        if k in self.f["matches"]:
            del self.f["matches"][k]
        g = self.f["matches"].create_group(k)
        g.create_dataset("pts0", data=np.asarray(pts0, np.float32).reshape(-1, 2))
        g.create_dataset("pts1", data=np.asarray(pts1, np.float32).reshape(-1, 2))
        g.create_dataset("scores", data=np.asarray(scores, np.float32).reshape(-1))

    def get_matches(self, i, j):
        g = self.f["matches"][self.key(i, j)]
        return g["pts0"][()], g["pts1"][()], g["scores"][()]

    def num_matches(self, i, j):
        k = self.key(i, j)
        return self.f["matches"][k]["pts0"].shape[0] if k in self.f["matches"] else 0

    # verification
    def has_verified(self, i, j):
        return self.key(i, j) in self.f["verified"]

    def put_verified(self, i, j, inliers, F):
        k = self.key(i, j)
        if k in self.f["verified"]:
            del self.f["verified"][k]
        g = self.f["verified"].create_group(k)
        g.attrs["ok"] = F is not None
        if F is not None:
            g.create_dataset("inliers", data=np.asarray(inliers, bool))
            g.create_dataset("F", data=np.asarray(F, np.float64))

    def get_verified(self, i, j):
        """(F, inlier mask) or None when the pair failed verification or is not verified."""
        k = self.key(i, j)
        if k not in self.f["verified"]:
            return None
        g = self.f["verified"][k]
        if not g.attrs["ok"]:
            return None
        return g["F"][()], g["inliers"][()]

    def num_inliers(self, i, j):
        k = self.key(i, j)
        if k not in self.f["verified"] or not self.f["verified"][k].attrs["ok"]:
            return 0
        return int(self.f["verified"][k]["inliers"][()].sum())

    def flush(self):
        self.f.flush()

    def close(self):
        self.f.close()


# --------------------------------------------------------------------------------------
# Detector adapters (per-image detection, pairwise matching on stored features)
# --------------------------------------------------------------------------------------
def _extract(detector_type, detector, image):
    if detector_type == "SIFT":
        kp, desc = detector.detector.detectAndCompute(image, None)
    elif detector_type == "ORB":
        kp, desc = detector.detect_and_compute(image)
    elif detector_type == "SuperPoint":
        kp, desc = detector.detect_and_compute(image)
        return kp.cpu().numpy().astype(np.float32), desc.cpu().numpy().astype(np.float32)
    else:
        raise ValueError(detector_type)
    pts = np.float32([k.pt for k in kp]).reshape(-1, 2)
    if desc is None:
        desc = np.zeros((0, 32 if detector_type == "ORB" else 128), np.uint8 if detector_type == "ORB" else np.float32)
    return pts, desc


def _match(detector_type, detector, f0, f1, hw0, hw1):
    """Returns (idx0, idx1, scores) for two stored feature sets."""
    (k0, d0), (k1, d1) = f0, f1
    if len(k0) == 0 or len(k1) == 0:
        return np.zeros(0, int), np.zeros(0, int), np.zeros(0, np.float32)
    if detector_type in ("SIFT", "ORB"):
        dm = detector.match_features(d0, d1)
        idx0 = np.array([m.queryIdx for m in dm], int)
        idx1 = np.array([m.trainIdx for m in dm], int)
        return idx0, idx1, np.ones(len(dm), np.float32)
    if detector_type == "SuperPoint":
        import torch

        with torch.inference_mode():
            dm = detector.match_features(hw0, hw1, torch.from_numpy(k0), torch.from_numpy(k1),
                                         torch.from_numpy(d0), torch.from_numpy(d1))
        idx0 = np.array([m.queryIdx for m in dm], int)
        idx1 = np.array([m.trainIdx for m in dm], int)
        return idx0, idx1, np.array([1.0 - m.distance for m in dm], np.float32)
    raise ValueError(detector_type)


class _LRU(OrderedDict):
    def __init__(self, size, loader):
        super().__init__()
        self.size, self.loader = size, loader

    def get(self, key):
        if key in self:
            self.move_to_end(key)
            return self[key]
        value = self.loader(key)
        self[key] = value
        while len(self) > self.size:
            self.popitem(last=False)
        return value


def run_matching(detector_type, detector, images, sizes, pairs, store: MatchStore, flush_every=200):
    """Fill the store with raw matches for every pair in `pairs` (skipping stored ones)."""
    todo = [p for p in pairs if not store.has_matches(*p)]
    log.info("Matching: %d pairs in the store, %d to compute", len(pairs) - len(todo), len(todo))
    if not todo:
        return
    hw = {i: (sizes[i][1], sizes[i][0]) for i in range(len(sizes))}

    if detector_type == "LOFTR":
        # Detector-free: every pair is a forward pass. Cache prepared (small, grayscale) images.
        prepared = _LRU(64, lambda i: detector.prepare(images[i]))
        for n, (i, j) in enumerate(tqdm(todo, desc="LoFTR matching")):
            p0, p1, conf = detector.match_prepared(prepared.get(i), prepared.get(j))
            store.put_matches(i, j, p0, p1, conf)
            if (n + 1) % flush_every == 0:
                store.flush()
        store.flush()
        return

    needed = sorted({i for p in todo for i in p})
    to_extract = [i for i in needed if not store.has_features(i)]
    for i in tqdm(to_extract, desc=f"{detector_type} features"):
        pts, desc = _extract(detector_type, detector, images[i])
        store.put_features(i, pts, desc)
    store.flush()
    log.info("Features: %d images extracted now, %d reused", len(to_extract), len(needed) - len(to_extract))

    feats = _LRU(256, store.get_features)
    for n, (i, j) in enumerate(tqdm(todo, desc=f"{detector_type} matching")):
        f0, f1 = feats.get(i), feats.get(j)
        idx0, idx1, sc = _match(detector_type, detector, f0, f1, hw[i], hw[j])
        store.put_matches(i, j, f0[0][idx0], f1[0][idx1], sc)
        if (n + 1) % flush_every == 0:
            store.flush()
    store.flush()


# --------------------------------------------------------------------------------------
# Geometric verification (F-RANSAC), independent of K
# --------------------------------------------------------------------------------------
def _verify_one(key, p0, p1, backend, thresh, min_inliers):
    import fund_mat_xp as fx

    fx.set_backend(backend)
    if len(p0) < max(8, min_inliers):
        return key, None, None
    F, mask = fx.estimate_F_ransac(np.float64(p0), np.float64(p1), thresh=thresh)
    if F is None or mask.sum() < min_inliers:
        return key, None, None
    return key, np.asarray(F, np.float64), np.asarray(mask, bool)


def verify_pairs(store: MatchStore, pairs, backend, thresh, min_inliers, batch=512):
    from joblib import Parallel, delayed

    todo = [p for p in pairs if not store.has_verified(*p)]
    log.info("F verification: %d pairs done, %d to compute (backend %s, threshold %.2f px, min inliers %d)",
             len(pairs) - len(todo), len(todo), backend, thresh, min_inliers)
    n_jobs = -1 if backend == "numpy" else 1   # jax already vectorizes over hypotheses
    with tqdm(total=len(todo), desc="F verification") as bar:
        for s in range(0, len(todo), batch):
            chunk = todo[s:s + batch]
            jobs = (delayed(_verify_one)(p, *store.get_matches(*p)[:2], backend, thresh, min_inliers) for p in chunk)
            for key, F, mask in Parallel(n_jobs=n_jobs, return_as="generator")(jobs):
                store.put_verified(*key, mask, F)
                bar.update(1)
            store.flush()


def verified_pairs(store: MatchStore, pairs):
    """Yield (i, j, pts_i, pts_j, scores, F) for every pair that passed verification (inliers only)."""
    for i, j in pairs:
        v = store.get_verified(i, j)
        if v is None:
            continue
        F, mask = v
        p0, p1, sc = store.get_matches(i, j)
        yield i, j, p0[mask], p1[mask], sc[mask], F
