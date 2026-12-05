"""Validate and summarize the frozen adaptive development matrix."""
import argparse
import hashlib
import json
import math
import zipfile
from pathlib import Path

from pfdenoise.exchange import provenance


def sha(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--design', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--summary', type=Path, required=True)
    parser.add_argument('--source-snapshot', type=Path, required=True)
    args = parser.parse_args()
    if args.summary.exists() or args.source_snapshot.exists():
        raise SystemExit('Refusing to overwrite summary or source snapshot')
    raw = args.design.read_bytes()
    config = json.loads(raw)
    manifest = json.loads((args.run / 'manifest.json').read_text())
    if manifest['design_sha256'] != sha(raw):
        raise SystemExit('Design digest mismatch')
    package = Path(__file__).resolve().parents[1] / 'pfdenoise'
    source = {path.name: sha(path.read_bytes()) for path in sorted(package.glob('*.py'))}
    if source != manifest['source_sha256']:
        raise SystemExit('Current source differs from the executed matrix')
    runner = Path(__file__).with_name('run_adaptive_development.py')
    if sha(runner.read_bytes()) != manifest['script_sha256']:
        raise SystemExit('Runner differs from the executed matrix')
    cells = {}
    cell_hashes = {}
    failures = []
    for shape in config['shapes']:
        for noise in config['noises']:
            for seed in config['seeds']:
                input_hashes = set()
                for method in config['methods']:
                    key = (shape, noise, seed, method)
                    path = args.run / shape / noise / str(seed) / f'{method}.json'
                    if not path.is_file():
                        raise SystemExit(f'Missing cell {path}')
                    content = path.read_bytes()
                    cell = json.loads(content)
                    if (cell['shape'], cell['noise'], cell['seed'], cell['method']) != key:
                        raise SystemExit(f'Wrong cell identity: {path}')
                    cell_hashes[str(path.relative_to(args.run))] = sha(content)
                    input_hashes.add(cell['input_sha256'])
                    if cell['status'] != 'ok':
                        failures.append({'cell': list(key), 'error': cell.get('error')})
                    else:
                        metrics = cell['metrics']
                        if metrics['n_out'] != config['n'] or not math.isfinite(metrics['p2s']) or metrics['p2s'] <= 0:
                            failures.append({'cell': list(key), 'error': 'invalid point count or primary metric'})
                    cells[key] = cell
                if len(input_hashes) != 1:
                    raise SystemExit(f'Input digests differ for {shape}/{noise}/{seed}')
    ratios = {}
    review = {}
    if not failures:
        fixed = [f'fixed_ridge_{r:g}' for r in config['ridge_grid']]
        def p2s(shape, noise, seed, method):
            return cells[shape, noise, seed, method]['metrics']['p2s']
        def average(values):
            return sum(values) / len(values)
        ratios = {method: average([p2s(shape, noise, 0, method) / p2s(shape, noise, 0, 'none')
                                 for shape in config['shapes'] for noise in config['noises']]) for method in fixed}
        selected = min(fixed, key=lambda method: ratios[method])
        evaluation = [(shape, noise, seed) for shape in config['shapes']
                      for noise in config['noises'] for seed in config['seeds'] if seed != 0]
        adaptive_ratio = average([p2s(s, n, k, 'adaptive') / p2s(s, n, k, 'none') for s, n, k in evaluation])
        fixed_ratio = average([p2s(s, n, k, selected) / p2s(s, n, k, 'none') for s, n, k in evaluation])
        guards = {}
        for shape, baseline in (('plane', 'fixed_plane'), ('sphere', 'fixed_ridge_0.001'), ('torus', 'fixed_ridge_0.001')):
            guards[shape] = average([p2s(shape, noise, seed, 'adaptive') / p2s(shape, noise, seed, baseline) - 1
                                    for noise in config['noises'] for seed in config['seeds'] if seed != 0])
        review = {'selected_fixed': selected, 'adaptive_mean_ratio': adaptive_ratio,
                  'fixed_mean_ratio': fixed_ratio, 'mean_relative_degradation': guards,
                  'beats_fixed': adaptive_ratio < fixed_ratio,
                  'guardrails_pass': {shape: value <= 0.02 for shape, value in guards.items()}}
        review['development_pass'] = review['beats_fixed'] and all(review['guardrails_pass'].values())
    working_tree = provenance()['git']
    summary = {'role': 'development', 'design_sha256': sha(raw), 'n_cells': len(cells),
               'failed_cells': failures, 'fixed_selection_ratios': ratios, 'review': review,
               'cell_sha256': cell_hashes, 'source_sha256': source, 'working_tree': working_tree,
               'limitations': ['Development objects and seed 0 were used in a prior pilot.',
                               'CGAL Jet was not run.',
                               'RSS is the Python process high-water mark in platform-native units and excludes IPOL subprocess peak.',
                               'Timing ran on a shared machine and is not a controlled benchmark.']}
    args.source_snapshot.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.source_snapshot, 'x', compression=zipfile.ZIP_DEFLATED) as archive:
        for path in sorted(package.glob('*.py')):
            archive.write(path, f'pfdenoise/{path.name}')
        archive.write(runner, 'scripts/run_adaptive_development.py')
        archive.write(Path(__file__).resolve(), 'scripts/summarize_adaptive_development.py')
        archive.write(package.parent / 'LICENSE', 'LICENSE')
        archive.writestr('design.json', raw)
    summary['source_snapshot_sha256'] = sha(args.source_snapshot.read_bytes())
    with args.summary.open('x', encoding='utf-8') as stream:
        json.dump(summary, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps({'n_cells': len(cells), 'failures': len(failures), 'review': review}, ensure_ascii=False))


if __name__ == '__main__':
    main()
