from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from tqdm import tqdm
import numpy as np
from point_tracker import PointTracker
from dataclasses import dataclass, field

@dataclass
class Tiepoint:
    id: int = None
    keypoints: dict = field(default_factory=dict)
    color: tuple = (255, 0, 0)
    position: np.ndarray = None

def save_feature_matches(tracker: PointTracker, output_path: str | Path) -> None:
    """Save all pairwise matched feature coordinates and confidences."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    serializable = {}
    for (image1, image2), matches in tracker.matches.items():
        serializable[f"{image1}_{image2}"] = {
            "image1": image1,
            "image2": image2,
            "coord1": np.asarray([match[0] for match in matches], dtype=float),
            "coord2": np.asarray([match[1] for match in matches], dtype=float),
            "confidence": np.asarray([match[2] for match in matches], dtype=float),
        }
    np.savez_compressed(output_path, **{
        key: np.array(value, dtype=object) for key, value in serializable.items()
    })


def save_image_features(features: dict[int, tuple[np.ndarray, np.ndarray]], output_path: str | Path) -> None:
    """Save detected keypoint coordinates and descriptors for each image."""
    print(f"Saving image features to {output_path}")
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for image_id, (keypoints, descriptors) in tqdm(features.items()):
        payload[f"image_{image_id}_keypoints"] = np.asarray(keypoints, dtype=float)
        payload[f"image_{image_id}_descriptors"] = np.asarray(descriptors)
    np.savez_compressed(output_path, **payload)


def save_tracks(tracks: list[dict], output_path: str | Path) -> None:
    """Save reconstructed feature tracks as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            [{
                str(image_id): [float(value) for value in coord]
                for image_id, coord in track.items()
            } for track in tracks ],
            file,
            indent=2,
        )

def save_ply_point_cloud(landmarks: list[Tiepoint], output_path: str | Path) -> None:
    """Save an XYZ point cloud with RGB colors in ASCII PLY format."""

    points = [l.position for l in landmarks]
    # Landmark colours are averaged from OpenCV (BGR) images, so flip them to RGB for the PLY.
    colors_rgb = [tuple(l.color)[::-1] for l in landmarks]

    points = np.asarray(points, dtype=float)
    colors_rgb = np.array(colors_rgb, dtype=np.uint8)
 
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if colors_rgb.shape != points.shape:
        raise ValueError("colors_rgb must have shape (N, 3)")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print(f"Saving point cloud to {output_path}")
    
    with output_path.open("w", encoding="ascii") as file:
        file.write("ply\nformat ascii 1.0\n")
        file.write(f"element vertex {len(points)}\n")
        file.write("property float x\nproperty float y\nproperty float z\n")
        file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        file.write("end_header\n")
        for point, color in zip(points, colors_rgb):
            file.write(
                f"{point[0]:.9g} {point[1]:.9g} {point[2]:.9g} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )


def save_ply_mesh(
    vertices: np.ndarray,
    faces: np.ndarray,
    colors_rgb: np.ndarray,
    output_path: str | Path,
) -> None:
    """Save a triangle mesh with per-vertex RGB colors in ASCII PLY format."""
    vertices = np.asarray(vertices, dtype=float)
    faces = np.asarray(faces, dtype=int)
    colors_rgb = np.asarray(colors_rgb, dtype=np.uint8)
    if vertices.ndim != 2 or vertices.shape[1] != 3:
        raise ValueError("vertices must have shape (N, 3)")
    if faces.ndim != 2 or faces.shape[1] != 3:
        raise ValueError("faces must have shape (M, 3)")
    if colors_rgb.shape != vertices.shape:
        raise ValueError("colors_rgb must have shape (N, 3)")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="ascii") as file:
        file.write("ply\nformat ascii 1.0\n")
        file.write(f"element vertex {len(vertices)}\n")
        file.write("property float x\nproperty float y\nproperty float z\n")
        file.write("property uchar red\nproperty uchar green\nproperty uchar blue\n")
        file.write(f"element face {len(faces)}\nproperty list uchar int vertex_indices\n")
        file.write("end_header\n")
        for vertex, color in zip(vertices, colors_rgb):
            file.write(
                f"{vertex[0]:.9g} {vertex[1]:.9g} {vertex[2]:.9g} "
                f"{int(color[0])} {int(color[1])} {int(color[2])}\n"
            )
        for face in faces:
            file.write(f"3 {int(face[0])} {int(face[1])} {int(face[2])}\n")