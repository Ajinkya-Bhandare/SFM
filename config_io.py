"""Configuration and image loading."""
from __future__ import annotations

import sys
from collections import OrderedDict
from pathlib import Path

import cv2
import numpy as np
import yaml
import json
import hashlib
import os

def load_config(config_path: str | Path) -> dict:
    """Load and normalize the YAML configuration used by the pipeline."""
    config_path = Path(config_path).resolve()
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file {config_path} does not exist.")

    with config_path.open("r", encoding="utf-8") as file:
        config = yaml.safe_load(file) or {}

    required_sections = ("sift", "paths", "images", "depth")
    missing_sections = [section for section in required_sections if section not in config]
    if missing_sections:
        raise ValueError(f"Missing configuration sections: {', '.join(missing_sections)}")

    # Relative paths in a config are relative to the project folder (where this file is), so configs
    # can live in subfolders such as config/eth3d/ without changing where outputs go.
    config_dir = Path(__file__).resolve().parent
    for key in ("project_dir", "data_root", "output_dir"):
        if key == "data_root" and config.get(key) is None:   # not needed with a `dataset` section
            continue
        path = Path(config[key]).expanduser()
        config[key] = path if path.is_absolute() else config_dir / path
    config["output_dir"].mkdir(parents=True, exist_ok=True)

    from detectors.presets import resolve_feature_settings
    resolve_feature_settings(config)
    # sys.path.insert(0, str(config["project_dir"]))
    return config



def output_path(config: dict, name: str, sequence_name: str, detector: str=None) -> Path:
    """Resolve a configured artifact filename for one sequence."""
    if detector is not None:
        filename = config["paths"][name].format(sequence=sequence_name, detector=detector)
    else:
        filename = config["paths"][name].format(sequence=sequence_name)
    return config["output_dir"] / filename


class ImageSequence:
    """Lazy, index-addressable image sequence.

    Only the file paths are kept in memory; ``seq[i]`` reads image ``i`` from disk
    when it is needed. A small LRU cache (default 2 images) avoids re-reading the
    same image in tight loops such as pairwise matching, while keeping RAM bounded.
    """

    def __init__(self, paths, cache_size: int = 2):
        self.paths = [Path(p) for p in paths]
        self.cache_size = max(0, int(cache_size))
        self._cache: OrderedDict[int, np.ndarray] = OrderedDict()
        self._shapes: dict[int, tuple] = {}

    def __len__(self) -> int:
        return len(self.paths)

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]

    def __getitem__(self, index: int) -> np.ndarray:
        if isinstance(index, slice):
            raise TypeError("ImageSequence does not support slicing; index images one at a time.")
        index = int(index)
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(f"Image index {index} out of range for {len(self)} images")

        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]

        image = cv2.imread(str(self.paths[index]))
        if image is None:
            raise ValueError(f"Could not read image: {self.paths[index]}")
        self._shapes[index] = image.shape
        if self.cache_size:
            self._cache[index] = image
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)
        return image

    def path(self, index: int) -> Path:
        return self.paths[index]

    def shape(self, index: int) -> tuple:
        """Image shape; loads the image once if it has not been seen yet."""
        if index not in self._shapes:
            self[index]
        return self._shapes[index]

    def clear_cache(self) -> None:
        self._cache.clear()


def load_images_from_sequence(image_dir: str | Path, config: dict, cache_size: int = 2) -> ImageSequence:
    """Collect supported, non-masked image paths in deterministic filename order.

    Images are not read here; they are loaded lazily on access (see ImageSequence).
    """
    image_dir = Path(image_dir)
    extensions = {extension.lower() for extension in config["images"]["extensions"]}
    excluded = config["images"].get("exclude_patterns", [])
    # images.recursive: true also reads sub-folders (e.g. cam0/, cam1/ of a multi-camera rig).
    walk = image_dir.rglob("*") if config["images"].get("recursive", False) else image_dir.iterdir()
    image_paths = sorted(
        path for path in walk
        if path.is_file()
        and path.suffix.lower() in extensions
        and not any(path.match(pattern) for pattern in excluded)
    )

    print(f"Found {len(image_paths)} images in sequence {image_dir}")
    return ImageSequence(image_paths, cache_size=cache_size)

# Generate a stable configuration hash
def hash_config(config, base_cache_dir):
    config_hash = hashlib.md5(
        json.dumps(config, sort_keys=True, default=str).encode()
    ).hexdigest()

    cache_dir = os.path.join(base_cache_dir, str(config_hash))
    os.makedirs(cache_dir, exist_ok=True)
    print("Cache directory:", cache_dir)

    config_file = os.path.join(cache_dir, "config.json")

    with open(config_file, "w") as f:
        json.dump(config, f, indent=4, default=str)

    print("Cache directory:", cache_dir)
    print("Config saved:", config_file)
    return cache_dir, config_hash