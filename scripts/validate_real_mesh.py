"""Compare distance implementations on one real mesh, without using it for confirmation."""
import argparse
import hashlib
import json
import platform
import resource
import time
from pathlib import Path

import numpy as np
import scipy
import trimesh

from pfdenoise.mesh_distance import point_mesh_distance
from pfdenoise.mesh_io import load_ply
from validate_mesh_distance import reference


def sha(data):
    return hashlib.sha256(data).hexdigest()


def timed(fn):
    start = time.perf_counter()
    result = fn()
    return result, time.perf_counter() - start


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mesh', required=True, type=Path)
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('Refusing to overwrite existing report')
    # Freeze thresholds and random generation before inspecting results.
    tolerance = 1e-6  # normalized by bounding-box diagonal
    seed = 20261111
    vertices, _, faces = load_ply(args.mesh)
    other = trimesh.load_mesh(args.mesh, process=False)
    if faces is None or not isinstance(other, trimesh.Trimesh):
        raise ValueError('expected one triangular mesh')
    if vertices.shape != other.vertices.shape or not np.array_equal(faces, other.faces):
        raise ValueError('mesh parsing topology differs')
    diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
    if not diagonal > 0:
        raise ValueError('mesh has zero extent')
    parse_error = float(np.max(np.abs(vertices - other.vertices))) / diagonal
    # One common set of double coordinates isolates the distance calculation;
    # separate parsing discrepancy is measured above.
    origin = vertices.min(axis=0)
    normalized = (vertices - origin) / diagonal
    triangles = normalized[faces]
    areas2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                     triangles[:, 2] - triangles[:, 0]), axis=1)
    rng = np.random.default_rng(seed)
    selected = rng.choice(len(faces), 32, replace=False)
    tri = triangles[selected]
    normals = np.cross(tri[:, 1]-tri[:, 0], tri[:, 2]-tri[:, 0])
    if np.any(np.linalg.norm(normals, axis=1) == 0):
        raise ValueError('selected triangle is degenerate')
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    # Spread across the bounding box, face interiors, edges and vertices;
    # small signed normal offsets exercise near-surface behavior.
    box = rng.uniform(normalized.min(axis=0)-.1, normalized.max(axis=0)+.1, size=(64, 3))
    offsets = rng.uniform(-.01, .01, size=(32, 1)) * normals
    surface = .2*tri[:, 0] + .3*tri[:, 1] + .5*tri[:, 2] + offsets
    edges = .4*tri[:, 0] + .6*tri[:, 1] + offsets
    corners = tri[:, 0] + offsets
    points = np.concatenate([box, surface, edges, corners])
    baseline, pfd_seconds = timed(lambda: point_mesh_distance(points, normalized, faces))
    common = trimesh.Trimesh(vertices=normalized, faces=faces, process=False)
    (closest, distances, ids), naive_seconds = timed(lambda: trimesh.proximity.closest_point_naive(common, points))
    (fast_closest, fast_distances, fast_ids), fast_seconds = timed(lambda: trimesh.proximity.closest_point(common, points))
    errors = np.abs(baseline - distances)
    fast_errors = np.abs(fast_distances - distances)
    # Independently optimize distance on the closest face returned by trimesh;
    # this supplements, but does not independently prove, global face selection.
    slsqp = np.array([reference(points[i], triangles[ids[i]]) for i in range(0, len(points), 8)])
    slsqp_errors = np.abs(slsqp - distances[::8])
    groups = {}
    for name, part in [('box', slice(0, 64)), ('face', slice(64, 96)),
                       ('edge', slice(96, 128)), ('vertex', slice(128, 160))]:
        groups[name] = {'count': len(errors[part]), 'max_abs': float(np.max(errors[part])),
                        'p95_abs': float(np.quantile(errors[part], .95))}
    report = {
        'dataset_role': 'measurement development only; exclude Stanford drill from independent confirmation',
        'mesh_sha256': sha(args.mesh.read_bytes()), 'vertices': len(vertices), 'faces': len(faces),
        'bbox_diagonal_original_units': diagonal, 'exact_zero_area_faces': int(np.sum(areas2 == 0)),
        'minimum_double_area_normalized': float(areas2.min()),
        'coordinate_parse_max_abs_normalized': parse_error, 'topology_identical': True,
        'preprocessing': 'translate by componentwise minimum and divide uniformly by bbox diagonal; no filtering or repair',
        'seed': seed, 'points_sha256_float64_native': sha(points.tobytes()), 'point_count': len(points),
        'tolerance_normalized': tolerance, 'groups': groups,
        'distance_max_abs_normalized': float(errors.max()),
        'accelerated_vs_naive_max_abs_normalized': float(fast_errors.max()),
        'slsqp_selected_face_count': len(slsqp), 'slsqp_selected_face_max_abs_normalized': float(slsqp_errors.max()),
        'timings_seconds': {'pfdenoise_bruteforce': pfd_seconds, 'trimesh_naive': naive_seconds, 'trimesh_rtree_first_call': fast_seconds},
        'peak_rss_process_raw': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        'peak_rss_unit': 'bytes on macOS, KiB on Linux; process-wide, not per-method',
        'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
        'trimesh': trimesh.__version__, 'platform': platform.platform(),
        'script_sha256': sha(Path(__file__).read_bytes()),
        'mesh_distance_sha256': sha((Path(__file__).resolve().parents[1]/'pfdenoise/mesh_distance.py').read_bytes()),
        'mesh_io_sha256': sha((Path(__file__).resolve().parents[1]/'pfdenoise/mesh_io.py').read_bytes()),
        'limits': 'One reconstructed scan; normalized distances only. SLSQP checks selected face, not global search. Timings include first index build; peak RSS is shared. This does not validate an accelerated pfdenoise path or independent confirmation.'
    }
    report['passed'] = max(parse_error, float(errors.max()), float(fast_errors.max()), float(slsqp_errors.max())) <= tolerance
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'passed': report['passed'], 'max_abs': report['distance_max_abs_normalized'], 'timings_seconds': report['timings_seconds']}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
