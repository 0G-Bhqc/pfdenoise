"""Execute a frozen adaptive-regularization development matrix with resume."""
import argparse
import fcntl
import hashlib
import json
import os
import platform
import resource
import tempfile
import time
from pathlib import Path

import numpy as np
import scipy

from pfdenoise.adaptive_quadric import adaptive_quadric
from pfdenoise.exchange import provenance
from pfdenoise.ipol_external import binary_path, ipol_bilateral
from pfdenoise.noise import _NN
from pfdenoise.protocol import prepare_observation
from pfdenoise.quadric import denoise_xyz
from pfdenoise.shapes import source_layer_distance, surface_distance


def digest(data):
    return hashlib.sha256(data).hexdigest()


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    content = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
            name = stream.name
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(name, path)
        name = None
    finally:
        if name is not None:
            os.unlink(name)


def run_cell(config, obs, shape, method):
    points = obs['Pn']
    layer = np.where(obs['P_ref'][:, 2] > 0, 1, -1) if shape == 'bilayer' else None
    original = surface_distance(shape, points) if layer is None else source_layer_distance(points, layer)
    info = None
    start = time.perf_counter()
    try:
        if method == 'none':
            output = points.copy()
        elif method == 'fixed_plane':
            output = denoise_xyz(points, model='plane', k=config['k'], alpha=config['alpha'])
        elif method.startswith('fixed_ridge_'):
            output = denoise_xyz(points, ridge=float(method.removeprefix('fixed_ridge_')),
                                 k=config['k'], alpha=config['alpha'])
        elif method == 'adaptive':
            output, info = adaptive_quadric(points, candidates=config['ridge_grid'],
                penalty=config['complexity_penalty'], k=config['k'], alpha=config['alpha'], return_info=True)
        elif method == 'ipol_bilateral':
            output = ipol_bilateral(points, None)
        else:
            raise ValueError(f'Unknown method {method}')
        seconds = time.perf_counter() - start
        if output.ndim != 2 or output.shape[1] != 3 or not len(output) or not np.isfinite(output).all():
            raise ValueError('invalid output coordinates')
        distances = surface_distance(shape, output)
        reverse, _ = _NN(output).query(obs['P_dense'], 1)
        metrics = {'p2s': float(np.mean(distances)), 'p2s_p95': float(np.percentile(distances, 95)),
                   'reverse_point_coverage': float(np.mean(reverse)), 'n_out': len(output)}
        if method != 'ipol_bilateral':
            if output.shape != points.shape:
                raise ValueError('point count changed')
            source = distances if layer is None else source_layer_distance(output, layer)
            displacement = np.linalg.norm(output - points, axis=1)
            metrics.update(mis_move_rate=float(np.mean(source > original + config['mis_move_absolute_tolerance'])),
                           coverage=float(np.mean(displacement > config['coverage_displacement_tolerance'])),
                           mean_displacement=float(np.mean(displacement)))
            if layer is not None:
                metrics['source_layer_p2s'] = float(np.mean(source))
                metrics['source_layer_cross_rate'] = float(np.mean(np.where(output[:, 2] >= 0, 1, -1) != layer))
        if info is not None:
            metrics['selected_ridge_fraction'] = {str(r): float(np.mean(info['ridge'] == r)) for r in config['ridge_grid']}
            metrics['not_selected_fraction'] = float(np.mean(~np.isfinite(info['ridge'])))
        return {'status': 'ok', 'seconds': seconds, 'metrics': metrics,
                'output_sha256': digest(np.ascontiguousarray(output).tobytes())}
    except Exception as exc:
        return {'status': 'error', 'seconds': time.perf_counter() - start,
                'error': f'{type(exc).__name__}: {exc}'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    raw = args.design.read_bytes()
    config = json.loads(raw)
    binary = binary_path()
    if binary is None:
        raise SystemExit('IPOL executable is unavailable')
    package = Path(__file__).resolve().parents[1] / 'pfdenoise'
    sources = {p.name: digest(p.read_bytes()) for p in sorted(package.glob('*.py'))}
    manifest = {'schema': 'adaptive-development/1', 'design_sha256': digest(raw),
                'script_sha256': digest(Path(__file__).read_bytes()), 'source_sha256': sources,
                'ipol_sha256': digest(binary.read_bytes()), 'ipol_parameters': {'radius': 0.2, 'normal_radius': 0.2, 'iterations': 1},
                'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
                'provenance': provenance()}
    # The list of dirty files can change when cells are written. All source bytes are checked above.
    manifest['provenance']['git'].pop('porcelain', None)
    manifest['provenance']['git'].pop('dirty', None)
    args.out.mkdir(parents=True, exist_ok=True)
    with (args.out / '.lock').open('a+') as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise SystemExit('Matrix is already running') from exc
        manifest_path = args.out / 'manifest.json'
        if args.resume:
            if not manifest_path.is_file() or json.loads(manifest_path.read_text()) != manifest:
                raise SystemExit('Resume manifest mismatch')
        else:
            if any(p.name != '.lock' for p in args.out.iterdir()):
                raise SystemExit('Output directory is not empty')
            write_atomic(manifest_path, manifest)
        for shape in config['shapes']:
            for noise in config['noises']:
                for seed in config['seeds']:
                    obs = prepare_observation(shape, config['n'], noise, seed, dense_mult=config['dense_mult'])
                    input_hash = obs['noise_record']['noisy_sha256']
                    for method in config['methods']:
                        path = args.out / shape / noise / str(seed) / f'{method}.json'
                        if path.exists():
                            cell = json.loads(path.read_text())
                            if cell.get('input_sha256') != input_hash or cell.get('method') != method:
                                raise SystemExit(f'Invalid existing cell {path}')
                            continue
                        result = run_cell(config, obs, shape, method)
                        cell = {'shape': shape, 'noise': noise, 'seed': seed, 'method': method,
                                'input_sha256': input_hash, 'clean_sha256': obs['noise_record']['clean_sha256'],
                                'process_peak_rss_native_units': resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                                **result}
                        write_atomic(path, cell)
                        print(shape, noise, seed, method, result['status'], round(result['seconds'], 3), flush=True)


if __name__ == '__main__':
    main()
