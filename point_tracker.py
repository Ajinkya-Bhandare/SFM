from __future__ import annotations

from collections import defaultdict

import numpy as np


class PointTracker:
    """Builds multi-view feature tracks from pairwise matches via union-find.

    A track holds at most one observation per image. Edges are merged in
    descending confidence order, and a merge that would put two different
    keypoints from the same image into one track is rejected.

    Matches are kept as NumPy arrays (not one Python tuple per match), and nodes
    are numbered with np.unique, so millions of matches fit in memory.
    """

    def __init__(self, coord_decimals: int = 1):
        # Coordinates are rounded to `coord_decimals` to build node keys, so the
        # same keypoint matches across pairs even with tiny float differences
        # (float32 vs float64, per-pair rescaling). Use None for exact keys.
        self.coord_decimals = coord_decimals
        self._chunks = []   # (img1, img2, coords1 (M,2), coords2 (M,2), conf (M,)) with img1 < img2

    def add_matches(self, img1_id, img2_id, coord1_list, coord2_list, confidence_list):
        c1 = np.asarray(coord1_list, dtype=np.float64).reshape(-1, 2)
        c2 = np.asarray(coord2_list, dtype=np.float64).reshape(-1, 2)
        conf = np.asarray(confidence_list, dtype=np.float64).reshape(-1)
        if len(c1) != len(c2) or len(c1) != len(conf):
            raise ValueError("Match lists must have equal lengths")
        if img1_id == img2_id:
            raise ValueError("Cannot match an image with itself")
        if len(c1) == 0:
            return
        if img1_id < img2_id:
            self._chunks.append((int(img1_id), int(img2_id), c1, c2, conf))
        else:
            self._chunks.append((int(img2_id), int(img1_id), c2, c1, conf))

    @property
    def matches(self):
        """{(img1, img2): [(coord1, coord2, confidence), ...]} (built on demand; for small scenes)."""
        out = {}
        for a, b, c1, c2, conf in self._chunks:
            out.setdefault((a, b), []).extend(zip(c1, c2, conf))
        return out

    def num_matches(self):
        return int(sum(len(ch[4]) for ch in self._chunks))

    def _quantize(self, c):
        if self.coord_decimals is None:
            return c.view(np.int64).reshape(-1, 2)   # exact float bits
        return np.round(c * 10 ** self.coord_decimals).astype(np.int64)

    def build_tracks(self, min_confidence=0.5, verbose=True):
        if not self._chunks:
            return [], {}
        img1 = np.concatenate([np.full(len(ch[4]), ch[0], np.int64) for ch in self._chunks])
        img2 = np.concatenate([np.full(len(ch[4]), ch[1], np.int64) for ch in self._chunks])
        c1 = np.concatenate([ch[2] for ch in self._chunks])
        c2 = np.concatenate([ch[3] for ch in self._chunks])
        conf = np.concatenate([ch[4] for ch in self._chunks])
        keep = conf >= min_confidence
        img1, img2, c1, c2, conf = img1[keep], img2[keep], c1[keep], c2[keep], conf[keep]
        m = len(conf)

        # Node = (image, quantized x, quantized y). Ends of every match, interleaved so the
        # first occurrence of a node is the first match (in insertion order) that uses it.
        q = np.empty((2 * m, 3), np.int64)
        q[0::2, 0], q[1::2, 0] = img1, img2
        q[0::2, 1:], q[1::2, 1:] = self._quantize(c1), self._quantize(c2)
        coords = np.empty((2 * m, 2), np.float64)
        coords[0::2], coords[1::2] = c1, c2
        uniq, first, inv = np.unique(q, axis=0, return_index=True, return_inverse=True)
        inv = inv.reshape(-1)
        node_img = uniq[:, 0]
        node_xy = coords[first]
        n_nodes = len(uniq)
        e1, e2 = inv[0::2], inv[1::2]

        # Union-find over node ids, strongest matches first (stable sort keeps ties deterministic).
        parent = list(range(n_nodes))
        images = {}          # root -> set of images in the component (only for non-singletons)

        def find(x):
            root = x
            while parent[root] != root:
                root = parent[root]
            while parent[x] != root:
                parent[x], x = root, parent[x]
            return root

        rejected = 0
        for k in np.argsort(-conf, kind="stable").tolist():
            ra, rb = find(int(e1[k])), find(int(e2[k]))
            if ra == rb:
                continue
            ia = images.get(ra) or {int(node_img[ra])}
            ib = images.get(rb) or {int(node_img[rb])}
            if not ia.isdisjoint(ib):
                rejected += 1
                continue
            if len(ia) < len(ib):            # union by size: merge the smaller set into the larger
                ra, rb, ia, ib = rb, ra, ib, ia
            parent[rb] = ra
            ia |= ib
            images[ra] = ia
            images.pop(rb, None)

        roots = np.fromiter((find(x) for x in range(n_nodes)), np.int64, n_nodes)
        order = np.argsort(roots, kind="stable")
        r_sorted = roots[order]
        bounds = np.flatnonzero(np.diff(r_sorted)) + 1
        tracks = []
        for idx in np.split(order, bounds):
            if len(idx) >= 2:
                tracks.append({int(node_img[i]): (float(node_xy[i, 0]), float(node_xy[i, 1])) for i in idx})

        track_freq = defaultdict(int)
        for track in tracks:
            track_freq[len(track)] += 1

        if verbose:
            print(f"Number of tracks: {len(tracks)}")
            print(f"Track frequencies: {dict(sorted(track_freq.items()))}")
            print(f"Rejected merges: {rejected}")

        return tracks, dict(track_freq)
