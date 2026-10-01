from __future__ import annotations

import json
from collections import defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


class PointTracker:
    def __init__(self):
        self.matches: dict[tuple[int, int], list[tuple[Any, Any, float]]] = {}

    def add_matches(
        self,
        img1_id: int,
        img2_id: int,
        coord1_list: list[Any],
        coord2_list: list[Any],
        confidence_list: list[float],
    ) -> None:
        """Add pairwise matches between two images."""
        key = tuple(sorted([img1_id, img2_id]))
        self.matches[key] = list(zip(coord1_list, coord2_list, confidence_list))

    def build_tracks(self, min_confidence: float = 0.5) -> list[dict[int, tuple[float, float]]]:
        """Build tracks across multiple images."""
        graph: dict[tuple[int, tuple[float, float]], list[tuple[tuple[int, tuple[float, float]], float]]] = defaultdict(list)

        for (img1, img2), match_list in self.matches.items():
            for coord1, coord2, confidence in match_list:
                if confidence < min_confidence:
                    continue
                node1 = (img1, tuple(coord1))
                node2 = (img2, tuple(coord2))
                graph[node1].append((node2, confidence))
                graph[node2].append((node1, confidence))

        visited = set()
        tracks = []
        track_freq = {}
        for start_node in graph:
            if start_node in visited:
                continue

            track = {}
            queue = deque([start_node])
            visited.add(start_node)
            while queue:
                node = queue.popleft()
                image_id, coord = node
                track[image_id] = coord
                for neighbor, _ in graph[node]:
                    if neighbor not in visited:
                        visited.add(neighbor)
                        queue.append(neighbor)

            track_freq[len(track)] = track_freq.get(len(track), 0) + 1

            if len(track) >= 3:
                tracks.append(track)

            print(f"Track length: {len(track)}, Frequency: {track_freq[len(track)]}")
        return tracks


@dataclass
class Tiepoint:
    id: int
    observations: dict
    color: tuple = (255, 0, 0)
    position: np.ndarray | None = None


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
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {}
    for image_id, (keypoints, descriptors) in features.items():
        payload[f"image_{image_id}_keypoints"] = np.asarray(keypoints, dtype=float)
        payload[f"image_{image_id}_descriptors"] = np.asarray(descriptors)
    np.savez_compressed(output_path, **payload)


def save_tracks(tracks: list[dict], output_path: str | Path) -> None:
    """Save reconstructed feature tracks as JSON."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            [{str(image_id): list(coord) for image_id, coord in track.items()} for track in tracks],
            file,
            indent=2,
        )


def save_ply_point_cloud(points: np.ndarray, colors_rgb: np.ndarray, output_path: str | Path) -> None:
    """Save an XYZ point cloud with RGB colors in ASCII PLY format."""
    points = np.asarray(points, dtype=float)
    colors_rgb = np.asarray(colors_rgb, dtype=np.uint8)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")
    if colors_rgb.shape != points.shape:
        raise ValueError("colors_rgb must have shape (N, 3)")

    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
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
