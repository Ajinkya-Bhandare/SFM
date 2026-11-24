
import os
import json
import zipfile
import pickle
from typing import Any, Optional, Tuple

import cv2
import numpy as np

import time
from functools import wraps
from tqdm import tqdm

def timeit(func):
    @wraps(func)
    def wrapper(*args, **kwargs):
        start = time.perf_counter()

        result = func(*args, **kwargs)

        end = time.perf_counter()
        print(f"{func.__name__} took {end - start:.4f} seconds")

        return result

    return wrapper


_TYPE = "__cache_type__"


def _encode(value: Any, zf: zipfile.ZipFile, counter: list[int]) -> Any:
    """Convert values to JSON-compatible metadata; stream arrays to ZIP."""

    if isinstance(value, np.ndarray):
        name = f"arrays/{counter[0]}.npy"
        counter[0] += 1

        # Stream the array directly into its ZIP member.
        with zf.open(name, "w") as f:
            np.lib.format.write_array(f, value, allow_pickle=False)

        return {_TYPE: "ndarray", "name": name}

    if isinstance(value, cv2.KeyPoint):
        return {
            _TYPE: "keypoint",
            "pt": value.pt,
            "size": value.size,
            "angle": value.angle,
            "response": value.response,
            "octave": value.octave,
            "class_id": value.class_id,
        }

    if isinstance(value, cv2.DMatch):
        return {
            _TYPE: "dmatch",
            "query_idx": value.queryIdx,
            "train_idx": value.trainIdx,
            "img_idx": value.imgIdx,
            "distance": value.distance,
        }

    if isinstance(value, dict):
        return {
            _TYPE: "dict",
            "items": [
                [_encode(k, zf, counter), _encode(v, zf, counter)]
                for k, v in value.items()
            ],
        }

    if isinstance(value, tuple):
        return {
            _TYPE: "tuple",
            "items": [_encode(v, zf, counter) for v in value],
        }

    if isinstance(value, list):
        return {
            _TYPE: "list",
            "items": [_encode(v, zf, counter) for v in value],
        }

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, (str, int, float, bool)) or value is None:
        return value

    raise TypeError(f"Unsupported cache value: {type(value).__name__}")


def _decode(value: Any, zf: zipfile.ZipFile) -> Any:
    if not isinstance(value, dict) or _TYPE not in value:
        return value

    t = value[_TYPE]

    if t == "ndarray":
        with zf.open(value["name"]) as f:
            return np.lib.format.read_array(f, allow_pickle=False)

    if t == "keypoint":
        return cv2.KeyPoint(
            float(value["pt"][0]),
            float(value["pt"][1]),
            float(value["size"]),
            float(value["angle"]),
            float(value["response"]),
            int(value["octave"]),
            int(value["class_id"]),
        )

    if t == "dmatch":
        return cv2.DMatch(
            _queryIdx=int(value["query_idx"]),
            _trainIdx=int(value["train_idx"]),
            _imgIdx=int(value["img_idx"]),
            _distance=float(value["distance"]),
        )

    if t == "dict":
        return {
            _decode(k, zf): _decode(v, zf)
            for k, v in value["items"]
        }

    if t == "tuple":
        return tuple(_decode(v, zf) for v in value["items"])

    if t == "list":
        return [_decode(v, zf) for v in value["items"]]

    raise ValueError(f"Unknown cache type: {t}")

def _cache_path(cache_name: str, cache_dir: str) -> str:
    return os.path.join(cache_dir, cache_name)

import os
import zipfile
import pickle
import numpy as np
import cv2

# ==================== KEYPOINT HELPERS ====================

def _pack_keypoints(keypoints):
    """Converts a list of cv2.KeyPoint objects into a dictionary of compact NumPy arrays."""
    if not keypoints:
        return {
            "pt": np.zeros((0, 2), dtype=np.float32),
            "size": np.zeros(0, dtype=np.float32),
            "angle": np.zeros(0, dtype=np.float32),
            "response": np.zeros(0, dtype=np.float32),
            "octave": np.zeros(0, dtype=np.int32),
            "class_id": np.zeros(0, dtype=np.int32),
        }
    return {
        "pt": np.array([kp.pt for kp in keypoints], dtype=np.float32),
        "size": np.array([kp.size for kp in keypoints], dtype=np.float32),
        "angle": np.array([kp.angle for kp in keypoints], dtype=np.float32),
        "response": np.array([kp.response for kp in keypoints], dtype=np.float32),
        "octave": np.array([kp.octave for kp in keypoints], dtype=np.int32),
        "class_id": np.array([kp.class_id for kp in keypoints], dtype=np.int32),
    }

def _unpack_keypoints(d):
    """Reconstructs a list of cv2.KeyPoint objects from the packed NumPy arrays."""
    pts, sizes, angles, responses, octaves, class_ids = (
        d["pt"], d["size"], d["angle"], d["response"], d["octave"], d["class_id"]
    )
    return [
        cv2.KeyPoint(
            x=float(pts[i][0]), y=float(pts[i][1]),
            size=float(sizes[i]), angle=float(angles[i]),
            response=float(responses[i]), octave=int(octaves[i]),
            class_id=int(class_ids[i])
        )
        for i in range(len(pts))
    ]

# ==================== DMATCH HELPERS ====================

def _pack_dmatches(dmatches):
    """Converts a list of cv2.DMatch objects into a single structured NumPy array."""
    if not dmatches:
        return np.zeros(0, dtype=[
            ('queryIdx', np.int32),
            ('trainIdx', np.int32),
            ('imgIdx', np.int32),
            ('distance', np.float32)
        ])
    
    arr = np.empty(len(dmatches), dtype=[
        ('queryIdx', np.int32),
        ('trainIdx', np.int32),
        ('imgIdx', np.int32),
        ('distance', np.float32)
    ])
    for i, m in enumerate(dmatches):
        arr[i] = (m.queryIdx, m.trainIdx, m.imgIdx, m.distance)
    return arr

def _unpack_dmatches(arr):
    """Reconstructs a list of cv2.DMatch objects from a NumPy array."""
    return [
        cv2.DMatch(
            int(row['queryIdx']),
            int(row['trainIdx']),
            int(row['imgIdx']),
            float(row['distance'])
        )
        for row in arr
    ]


# ==================== DICT PROCESSORS ====================

def _process_kd_dict_for_saving(kd_dict):
    processed = {}
    for k, (pair1, pair2) in kd_dict.items():
        kp1, desc1 = pair1
        kp2, desc2 = pair2
        processed[k] = (
            (_pack_keypoints(kp1), desc1),
            (_pack_keypoints(kp2), desc2)
        )
    return processed

def _process_kd_dict_for_loading(kd_dict):
    processed = {}
    for k, (pair1, pair2) in tqdm(kd_dict.items()):
        packed_kp1, desc1 = pair1
        packed_kp2, desc2 = pair2
        processed[k] = (
            (_unpack_keypoints(packed_kp1), desc1),
            (_unpack_keypoints(packed_kp2), desc2)
        )
    return processed

def _process_match_dict_for_saving(match_dict):
    processed = {}
    for k, match_list in tqdm(match_dict.items()):
        # match_list is a list of cv2.DMatch
        processed[k] = _pack_dmatches(match_list)
    return processed

def _process_match_dict_for_loading(match_dict):
    processed = {}
    for k, arr in match_dict.items():
        processed[k] = _unpack_dmatches(arr)
    return processed

# ==================== MAIN FUNCTIONS ====================

# ==================== CHUNKED SAVE / LOAD ====================
#
# Limits that matter:
#   * zipfile: a member written through ZipFile.open(..., "w") without
#     force_zip64 fails once it passes ZIP64_LIMIT (2 GiB - 1). Plain ZIP
#     members are capped at 4 GiB, ZIP64 raises that but is slower to read
#     on some tools.
#   * pickle: protocol >= 4 (HIGHEST_PROTOCOL here) has no practical limit.
# So we cap each chunk at 1 GiB of *uncompressed* payload (half the 2 GiB
# zipfile limit) to leave room for pickle overhead and size-estimate error.

MAX_CHUNK_BYTES = 1 * 1024 ** 3
_MANIFEST = "manifest.json"
_FORMAT_VERSION = 2


def _estimate_nbytes(obj) -> int:
    """Rough uncompressed size of a packed object (arrays, tuples, dicts)."""
    if isinstance(obj, np.ndarray):
        return obj.nbytes
    if isinstance(obj, dict):
        return sum(_estimate_nbytes(v) for v in obj.values()) + 64
    if isinstance(obj, (tuple, list)):
        return sum(_estimate_nbytes(v) for v in obj) + 64
    return 64


def _chunk_paths(path: str, n_chunks: int) -> list[str]:
    stem, ext = os.path.splitext(path)
    return [f"{stem}.part{i:04d}{ext}" for i in range(n_chunks)]


def _split_into_chunks(clean_kd: dict, clean_match: dict, max_bytes: int) -> list[tuple[dict, dict]]:
    """Greedily group entries so each chunk's estimated size stays <= max_bytes.

    An entry larger than max_bytes gets a chunk of its own (cannot be split).
    """
    chunks: list[tuple[dict, dict]] = [({}, {})]
    size = 0
    entries = [("kd", k, v) for k, v in clean_kd.items()] + \
              [("match", k, v) for k, v in clean_match.items()]
    for kind, k, v in entries:
        n = _estimate_nbytes(v)
        if size and size + n > max_bytes:
            chunks.append(({}, {}))
            size = 0
        chunks[-1][0 if kind == "kd" else 1][k] = v
        size += n
    return chunks


def _write_chunk(path: str, kd_part: dict, match_part: dict) -> None:
    with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zf:
        # force_zip64 is cheap insurance if an estimate was off.
        with zf.open("kd_dict.pkl", "w", force_zip64=True) as f:
            pickle.dump(kd_part, f, protocol=pickle.HIGHEST_PROTOCOL)
        with zf.open("match_dict.pkl", "w", force_zip64=True) as f:
            pickle.dump(match_part, f, protocol=pickle.HIGHEST_PROTOCOL)


def _read_chunk(zf: zipfile.ZipFile) -> tuple[dict, dict]:
    with zf.open("kd_dict.pkl", "r") as f:
        kd_part = pickle.load(f)
    with zf.open("match_dict.pkl", "r") as f:
        match_part = pickle.load(f)
    return kd_part, match_part


@timeit
def save_cache_optimized(
    kd_dict: dict,
    match_dict: dict,
    cache_name: str,
    cache_dir: str = "cache",
    max_chunk_bytes: int = MAX_CHUNK_BYTES,
) -> None:
    """Save the cache, splitting into several files if it is too large.

    Single chunk  -> ``cache_name`` holds kd_dict.pkl / match_dict.pkl directly.
    Multi chunk   -> ``cache_name`` holds only a manifest; data lives in
                     ``<stem>.partNNNN<ext>`` files next to it.
    """
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, cache_name)

    print("Packing keypoints and matches into efficient numpy structures...")
    clean_kd_dict = _process_kd_dict_for_saving(kd_dict)
    clean_match_dict = _process_match_dict_for_saving(match_dict)

    chunks = _split_into_chunks(clean_kd_dict, clean_match_dict, max_chunk_bytes)
    n_chunks = len(chunks)

    # Remove stale parts from a previous (larger) save under the same name.
    stem, ext = os.path.splitext(path)
    prefix = os.path.basename(stem) + ".part"
    for fn in os.listdir(cache_dir):
        if fn.startswith(prefix) and fn.endswith(ext):
            os.remove(os.path.join(cache_dir, fn))

    if n_chunks == 1:
        print("Writing single-chunk cache...")
        _write_chunk(path, *chunks[0])
        with zipfile.ZipFile(path, "a") as zf:
            zf.writestr(_MANIFEST, json.dumps(
                {"version": _FORMAT_VERSION, "num_chunks": 1, "inline": True}))
    else:
        part_paths = _chunk_paths(path, n_chunks)
        for i, (p, (kd_part, match_part)) in enumerate(zip(part_paths, chunks)):
            print(f"Writing chunk {i + 1}/{n_chunks} ({len(kd_part)} kd, {len(match_part)} match entries)...")
            _write_chunk(p, kd_part, match_part)
        with zipfile.ZipFile(path, "w") as zf:
            zf.writestr(_MANIFEST, json.dumps({
                "version": _FORMAT_VERSION,
                "num_chunks": n_chunks,
                "inline": False,
                "parts": [os.path.basename(p) for p in part_paths],
            }))

    print(f"Saved cache to {path} ({n_chunks} chunk{'s' if n_chunks != 1 else ''})")


@timeit
def load_cache_optimized(
    cache_name: str,
    cache_dir: str = "cache",
) -> tuple[dict, dict]:
    """Load a cache saved by save_cache_optimized (single or multi-chunk).

    Also reads older files that have no manifest (single kd/match pickles).
    """
    path = os.path.join(cache_dir, cache_name)
    print(f"Reading cache from {path}...")

    kd_dict: dict = {}
    match_dict: dict = {}

    with zipfile.ZipFile(path, "r") as zf:
        names = set(zf.namelist())
        manifest = json.loads(zf.read(_MANIFEST)) if _MANIFEST in names else None

        if manifest is None or manifest.get("inline", False):
            print("Single-chunk cache detected.")
            kd_dict, match_dict = _read_chunk(zf)
            parts = []
        else:
            parts = [os.path.join(cache_dir, p) for p in manifest["parts"]]
            print(f"Multi-chunk cache detected ({len(parts)} chunks).")

    for i, p in enumerate(parts):
        print(f"Loading chunk {i + 1}/{len(parts)}...")
        with zipfile.ZipFile(p, "r") as zf:
            kd_part, match_part = _read_chunk(zf)
        kd_dict.update(kd_part)
        match_dict.update(match_part)

    print("Unpacking data back to cv2.KeyPoint and cv2.DMatch objects...")
    kd_dict = _process_kd_dict_for_loading(kd_dict)
    match_dict = _process_match_dict_for_loading(match_dict)

    return kd_dict, match_dict

@timeit
def save_cache(
    kd_dict: dict,
    match_dict: dict,
    cache_name: str,
    cache_dir: str = "cache",
) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, cache_name)

    with zipfile.ZipFile(
        path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=3,
    ) as zf:
        counter = [0]

        metadata = {
            "kd_dict": _encode(kd_dict, zf, counter),
            "match_dict": _encode(match_dict, zf, counter),
        }

        zf.writestr("metadata.json", json.dumps(metadata))
        print(f"Saved cache to {path}")
  
@timeit
def load_cache(
    cache_name: str,
    cache_dir: str = "cache",
) -> tuple[dict, dict]:
    path = os.path.join(cache_dir, cache_name)

    with zipfile.ZipFile(path, "r") as zf:
        metadata = json.loads(zf.read("metadata.json"))

        kd_dict = _decode(metadata["kd_dict"], zf)
        match_dict = _decode(metadata["match_dict"], zf)

    return kd_dict, match_dict

@timeit
def save_cache_EFmatrix(E_dict, F_dict, pose_dict, inlier_dict, cache_name: str, cache_dir: str = "cache") -> None:
    """Save feature keypoints, descriptors, and matches in ``cache_name``."""
    os.makedirs(cache_dir, exist_ok=True)
    path = _cache_path(cache_name, cache_dir)

    with zipfile.ZipFile(
        path,
        mode="w",
        compression=zipfile.ZIP_DEFLATED,
        compresslevel=3,
    ) as zf:
        counter = [0]

        payload = {
            "E_dict": _encode(E_dict, zf, counter),
            "F_dict": _encode(F_dict, zf, counter),
            "pose_dict": _encode(pose_dict, zf, counter),
            "inlier_dict": _encode(inlier_dict, zf, counter),
        }

        zf.writestr("metadata.json", json.dumps(payload))
        print(f"Saved cache to {path}")

@timeit
def load_cache_EFmatrix(cache_name: str, cache_dir: str = "cache") -> Optional[Tuple[dict, dict]]:
    """Load a cache, returning ``None`` when ``cache_name`` does not exist."""
    path = _cache_path(cache_name, cache_dir)
    print("Path:", path)

    if not os.path.exists(path):
        print(f"Cache file {path} does not exist.")
        return None

    print(f"Loading FE matrix cache from {path}...")
    with zipfile.ZipFile(path, "r") as zf:
        metadata = json.loads(zf.read("metadata.json"))

        try:
            E_dict = _decode(metadata["E_dict"], zf)
        except Exception as e:
            print(f"Error decoding E_dict: {e}")
            return None

        try:
            F_dict = _decode(metadata["F_dict"], zf)
        except Exception as e:
            print(f"Error decoding F_dict: {e}")
            return None

        try:
            pose_dict = _decode(metadata["pose_dict"], zf)
        except Exception as e:
            print(f"Error decoding pose_dict: {e}")
            return None

        try:
            inlier_dict = _decode(metadata["inlier_dict"], zf)
        except Exception as e:
            print(f"Error decoding inlier_dict: {e}")
            return None

        return E_dict, F_dict, pose_dict, inlier_dict

