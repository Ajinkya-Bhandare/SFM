"""Standard feature-detection presets, selected by `feature_quality` in the YAML config.

feature_quality:
    low      - few features, fast
    medium   - balanced default
    high     - many features, slower / more memory
    precise  - ignore presets; use the detector's own section in the YAML verbatim

A preset only overrides the keys listed below; any other keys in the detector's
YAML section (e.g. sift.matcher_type) are kept.
"""
from __future__ import annotations

import copy

QUALITY_LEVELS = ("low", "medium", "high", "precise")
DEFAULT_QUALITY = "precise"  # configs without the key behave exactly as before

# detector name in config["detector"] -> YAML section name
DETECTOR_SECTIONS = {"SIFT": "sift", "ORB": "orb", "LOFTR": "loftr", "SuperPoint": "superpoint"}

PRESETS = {
    "sift": {
        "low":    {"nfeatures": 1000,  "nOctaveLayers": 3, "contrastThreshold": 0.04, "edgeThreshold": 10, "sigma": 1.6},
        "medium": {"nfeatures": 4000,  "nOctaveLayers": 3, "contrastThreshold": 0.02, "edgeThreshold": 10, "sigma": 1.6},
        "high":   {"nfeatures": 10000, "nOctaveLayers": 5, "contrastThreshold": 0.01, "edgeThreshold": 20, "sigma": 1.6},
    },
    "orb": {
        "low":    {"nfeatures": 1000, "nlevels": 8,  "scaleFactor": 1.2, "fastThreshold": 20},
        "medium": {"nfeatures": 3000, "nlevels": 8,  "scaleFactor": 1.2, "fastThreshold": 12},
        "high":   {"nfeatures": 8000, "nlevels": 12, "scaleFactor": 1.2, "fastThreshold": 7},
    },
    # LoFTR is detector-free: match count is driven by input resolution and confidence cut-off.
    # Larger scale_factor => many more matches but much more GPU memory.
    "loftr": {
        "low":    {"scale_factor": 0.25, "confidence_threshold": 0.8},
        "medium": {"scale_factor": 0.5,  "confidence_threshold": 0.5},
        "high":   {"scale_factor": 0.75, "confidence_threshold": 0.3},
    },
    "superpoint": {
        "low":    {"max_keypoints": 1024, "keypoint_threshold": 0.01},
        "medium": {"max_keypoints": 2048, "keypoint_threshold": 0.005},
        "high":   {"max_keypoints": 4096, "keypoint_threshold": 0.001},
    },
}


def resolve_feature_settings(config: dict) -> dict:
    """Fill the active detector's config section according to `feature_quality`.

    Mutates and returns `config`. After this call, `config[section]` holds the
    effective settings, so the config hash / cache reflects what was actually used.
    """
    quality = str(config.get("feature_quality", DEFAULT_QUALITY)).lower()
    if quality not in QUALITY_LEVELS:
        raise ValueError(f"feature_quality must be one of {QUALITY_LEVELS}, got {quality!r}")
    config["feature_quality"] = quality

    detector = config.get("detector")
    section = DETECTOR_SECTIONS.get(detector)
    if section is None:
        if quality == "precise":
            return config  # nothing to resolve; build_detector will report unknown detectors
        raise ValueError(f"Unknown detector type: {detector!r}; expected one of {list(DETECTOR_SECTIONS)}")

    settings = dict(config.get(section) or {})
    if quality != "precise":
        settings.update(copy.deepcopy(PRESETS[section][quality]))
    config[section] = settings
    return config
