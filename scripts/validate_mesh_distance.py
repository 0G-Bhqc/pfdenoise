"""Check triangle distances against independent constrained quadratic minimization."""
import argparse
import hashlib
import json
import os
import platform
import time
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import minimize

from pfdenoise.mesh_distance import point_mesh_distance


def reference(point, triangle):
    a, b, c = triangle
    basis = np.column_stack((b - a, c - a))
    def objective(x):
        delta = a + basis @ x - point
        return float(delta @ delta)
    def jacobian(x):
        return 2 * basis.T @ (a + basis @ x - point)
    result = minimize(objective, [1 / 3, 1 / 3], jac=jacobian,
                      method='SLSQP', bounds=[(0, 1), (0, 1)],
                      constraints=[{'type': 'ineq', 'fun': lambda x: 1-x[0]-x[1],
                                    'jac': lambda x: np.array([-1., -1.])}],
                      options={'ftol': 1e-13, 'maxiter': 200})
    if not result.success:
        raise RuntimeError(f'constrained optimizer failed: {result.message}')
    return np.sqrt(max(result.fun, 0.0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit('Refusing to overwrite existing report')
    rng = np.random.default_rng(20261110)
    maximum = 0.0
    worst = None
    start = time.perf_counter()
    for index in range(500):
        triangle = rng.normal(size=(3, 3))
        point = rng.normal(size=3)
        actual = float(point_mesh_distance(point[None, :], triangle, [[0, 1, 2]])[0])
        expected = float(reference(point, triangle))
        error = abs(actual - expected)
        if error > maximum:
            maximum = error
            worst = {'index': index, 'triangle': triangle.tolist(), 'point': point.tolist(),
                     'actual': actual, 'reference': expected}
    root = Path(__file__).resolve().parents[1]
    implementation = root/'pfdenoise/mesh_distance.py'
    report = {'method': '500 independent seeded triangle-point comparisons with SLSQP constrained minimization',
              'seed': 20261110, 'tolerance': 1e-6, 'max_absolute_error': maximum,
              'passed': maximum <= 1e-6, 'worst': worst, 'seconds': time.perf_counter()-start,
              'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
              'script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
              'implementation_sha256': hashlib.sha256(implementation.read_bytes()).hexdigest(),
              'limitation': 'Random nondegenerate single triangles only. Not an independent audit of mesh parsing, acceleration, degenerate triangles, or real datasets.'}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'max_absolute_error': maximum, 'passed': report['passed'], 'seconds': report['seconds']}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
