"""Exact, blockwise unsigned distance to a triangular mesh.

This reference implementation checks every triangle; it is intended for
validation and small meshes, not yet for large confirmation datasets.
"""
from __future__ import annotations

import numpy as np


def point_mesh_distance(points, vertices, faces, *, point_block=128, face_block=256):
    p = np.asarray(points, dtype=np.float64)
    v = np.asarray(vertices, dtype=np.float64)
    f = np.asarray(faces)
    if p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
        raise ValueError("points must be finite (N, 3)")
    if v.ndim != 2 or v.shape[1] != 3 or not np.isfinite(v).all():
        raise ValueError("vertices must be finite (M, 3)")
    if f.ndim != 2 or f.shape[1] != 3 or not np.issubdtype(f.dtype, np.integer):
        raise ValueError("faces must be integer (F, 3)")
    if len(f) == 0 or np.any(f < 0) or np.any(f >= len(v)):
        raise ValueError("faces must contain valid vertex indices")
    if (type(point_block) is not int or type(face_block) is not int
            or min(point_block, face_block) < 1):
        raise ValueError("block sizes must be positive integers")
    result = np.empty(len(p))
    for start in range(0, len(p), point_block):
        q = p[start:start + point_block, None, :]
        best = np.full(len(q), np.inf)
        for offset in range(0, len(f), face_block):
            tri = v[f[offset:offset + face_block]]
            a, b, c = tri[:, 0], tri[:, 1], tri[:, 2]
            ab, ac = b - a, c - a
            normal = np.cross(ab, ac)
            norm2 = np.sum(normal * normal, axis=1)
            aq = q - a
            dot = np.sum(aq * normal, axis=2)
            safe = np.where(norm2 > 0, norm2, 1.0)
            projection = q - (dot / safe)[..., None] * normal
            ap = projection - a
            valid = norm2 > 0
            # Cross products avoid subtracting nearly equal dot products for
            # thin triangles, which can misclassify outside points as inside.
            u = np.sum(np.cross(ap, ac) * normal, axis=2) / safe
            w = np.sum(np.cross(ab, ap) * normal, axis=2) / safe
            inside = valid & (u >= 0) & (w >= 0) & (u + w <= 1)
            distances = np.where(inside, dot * dot / safe, np.inf)
            for x, y in ((a, b), (b, c), (c, a)):
                edge = y - x
                length2 = np.sum(edge * edge, axis=1)
                t = np.sum((q - x) * edge, axis=2) / np.where(length2 > 0, length2, 1.0)
                t = np.clip(t, 0.0, 1.0)
                diff = q - (x + t[..., None] * edge)
                distances = np.minimum(distances, np.sum(diff * diff, axis=2))
            best = np.minimum(best, np.min(distances, axis=1))
        result[start:start + len(q)] = np.sqrt(best)
    return result


class MeshDistanceTree:
    """Reusable bounding-box search using the reference triangle distance kernel."""

    def __init__(self, vertices, faces, *, leaf_size=32):
        self.vertices = np.array(vertices, dtype=np.float64, copy=True)
        self.faces = np.array(faces, copy=True)
        # Use the reference implementation's input validation.
        point_mesh_distance(np.empty((0, 3)), self.vertices, self.faces)
        if type(leaf_size) is not int or leaf_size < 1:
            raise ValueError("leaf_size must be a positive integer")
        triangles = self.vertices[self.faces]
        lower = triangles.min(axis=1)
        upper = triangles.max(axis=1)
        centers = lower / 2 + upper / 2
        self.nodes = []

        def build(indices):
            node_id = len(self.nodes)
            box_min = lower[indices].min(axis=0)
            box_max = upper[indices].max(axis=0)
            self.nodes.append(None)
            if len(indices) <= leaf_size:
                self.nodes[node_id] = (box_min, box_max, indices, None, None)
            else:
                axis = int(np.argmax(box_max - box_min))
                ordered = indices[np.argsort(centers[indices, axis], kind="stable")]
                mid = len(ordered) // 2
                left, right = build(ordered[:mid]), build(ordered[mid:])
                self.nodes[node_id] = (box_min, box_max, None, left, right)
            return node_id

        build(np.arange(len(self.faces)))

    def query(self, points):
        points = np.asarray(points, dtype=np.float64)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("points must be finite (N, 3)")
        best = np.full(len(points), np.inf)
        stack = [(0, np.arange(len(points)))]
        while stack:
            node_id, indices = stack.pop()
            if not len(indices):
                continue
            box_min, box_max, faces, left, right = self.nodes[node_id]
            q = points[indices]
            delta = np.maximum(np.maximum(box_min - q, q - box_max), 0)
            lower_bound = np.linalg.norm(delta, axis=1)
            # Keep a scale-aware margin for floating-point subtraction and norms.
            scale = np.maximum(1.0, np.max(np.abs(q), axis=1))
            scale = np.maximum(scale, np.max(np.abs(box_min)))
            scale = np.maximum(scale, np.max(np.abs(box_max)))
            margin = 64 * np.finfo(np.float64).eps * scale
            indices = indices[lower_bound <= best[indices] + margin]
            if not len(indices):
                continue
            if faces is not None:
                distance = point_mesh_distance(
                    points[indices], self.vertices, self.faces[faces]
                )
                best[indices] = np.minimum(best[indices], distance)
            else:
                stack.append((right, indices))
                stack.append((left, indices))
        return best
