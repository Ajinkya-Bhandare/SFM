from __future__ import annotations

from collections import defaultdict


class PointTracker:
    """Builds multi-view feature tracks from pairwise matches via union-find.

    A track holds at most one observation per image. Edges are merged in
    descending confidence order, and a merge that would put two different
    keypoints from the same image into one track is rejected.
    """

    def __init__(self, coord_decimals: int = 1):
        # Coordinates are rounded to `coord_decimals` to build node keys, so the
        # same keypoint matches across pairs even with tiny float differences
        # (float32 vs float64, per-pair rescaling). Use None for exact keys.
        self.coord_decimals = coord_decimals
        self.matches = {}

    def _key(self, coord):
        x, y = float(coord[0]), float(coord[1])
        if self.coord_decimals is None:
            return (x, y)
        return (round(x, self.coord_decimals), round(y, self.coord_decimals))

    def add_matches(
        self,
        img1_id,
        img2_id,
        coord1_list,
        coord2_list,
        confidence_list,
    ):
        if len(coord1_list) != len(coord2_list) or len(coord1_list) != len(confidence_list):
            raise ValueError("Match lists must have equal lengths")
        if img1_id == img2_id:
            raise ValueError("Cannot match an image with itself")

        if img1_id < img2_id:
            key = (img1_id, img2_id)
            matches = zip(coord1_list, coord2_list, confidence_list)
        else:
            key = (img2_id, img1_id)
            matches = zip(coord2_list, coord1_list, confidence_list)

        # Append rather than overwrite, so repeated calls for a pair accumulate.
        self.matches.setdefault(key, []).extend(matches)

    def build_tracks(self, min_confidence=0.5, verbose=True):
        parent = {}
        rank = {}
        images = {}   # root -> set of image ids in the component
        coords = {}   # node -> original (unrounded) coordinate, first seen

        def make_set(node):
            parent[node] = node
            rank[node] = 0
            images[node] = {node[0]}

        def find(node):
            # Iterative with path compression (no recursion-depth limit).
            root = node
            while parent[root] != root:
                root = parent[root]
            while parent[node] != root:
                parent[node], node = root, parent[node]
            return root

        def union(a, b):
            """Return 'same', 'merged', or 'rejected'."""
            root_a, root_b = find(a), find(b)

            if root_a == root_b:
                return "same"

            # Reject if both components already contain the same image.
            if images[root_a] & images[root_b]:
                return "rejected"

            if rank[root_a] < rank[root_b]:
                root_a, root_b = root_b, root_a

            parent[root_b] = root_a
            images[root_a] |= images.pop(root_b)

            if rank[root_a] == rank[root_b]:
                rank[root_a] += 1

            return "merged"

        edges = []

        for (img1, img2), match_list in self.matches.items():
            for coord1, coord2, confidence in match_list:
                if confidence < min_confidence:
                    continue

                node1 = (img1, self._key(coord1))
                node2 = (img2, self._key(coord2))

                for node, coord in ((node1, coord1), (node2, coord2)):
                    if node not in parent:
                        make_set(node)
                        coords[node] = (float(coord[0]), float(coord[1]))

                edges.append((confidence, node1, node2))

        # Strongest matches first (stable sort keeps ties deterministic).
        edges.sort(key=lambda e: e[0], reverse=True)

        rejected = 0
        for _, node1, node2 in edges:
            if union(node1, node2) == "rejected":
                rejected += 1

        components = defaultdict(dict)
        for node in parent:
            image_id, _ = node
            components[find(node)][image_id] = coords[node]

        tracks = [t for t in components.values() if len(t) >= 2]

        track_freq = defaultdict(int)
        for track in tracks:
            track_freq[len(track)] += 1

        if verbose:
            print(f"Number of tracks: {len(tracks)}")
            print(f"Track frequencies: {dict(sorted(track_freq.items()))}")
            print(f"Rejected merges: {rejected}")

        return tracks, dict(track_freq)
