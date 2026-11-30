"""Configuration and image loading."""
from __future__ import annotations

import sys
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

    config_dir = config_path.parent.parent
    for key in ("project_dir", "data_root", "output_dir"):
        path = Path(config[key]).expanduser()
        config[key] = path if path.is_absolute() else config_dir / path
    config["output_dir"].mkdir(parents=True, exist_ok=True)
    # sys.path.insert(0, str(config["project_dir"]))
    return config



def output_path(config: dict, name: str, sequence_name: str, detector: str=None) -> Path:
    """Resolve a configured artifact filename for one sequence."""
    if detector is not None:
        filename = config["paths"][name].format(sequence=sequence_name, detector=detector)
    else:
        filename = config["paths"][name].format(sequence=sequence_name)
    return config["output_dir"] / filename


def load_images_from_sequence(image_dir: str | Path, config: dict) -> list[np.ndarray]:
    """Load supported, non-masked images in deterministic filename order."""
    image_dir = Path(image_dir)
    extensions = {extension.lower() for extension in config["images"]["extensions"]}
    excluded = config["images"].get("exclude_patterns", [])
    image_paths = sorted(
        path for path in image_dir.iterdir()
        if path.is_file()
        and path.suffix.lower() in extensions
        and not any(path.match(pattern) for pattern in excluded)
    )

    images = []
    for image_path in image_paths:
        image = cv2.imread(str(image_path))
        if image is None:
            raise ValueError(f"Could not read image: {image_path}")
        images.append(image)

    print(f"Loaded {len(images)} images from sequence {image_dir}")
    return images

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