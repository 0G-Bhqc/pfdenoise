"""Repeat the three slowest successful pilot cells for timing, without tuning."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

from pfdenoise.adaptive_quadric import adaptive_quadric
from pfdenoise.exchange import provenance
from pfdenoise.protocol import prepare_observation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", type=Path, required=True)
    parser.add_argument("--cells", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing to overwrite {args.out}")
    raw = args.design.read_bytes()
    design = json.loads(raw)
    design_hash = hashlib.sha256(raw).hexdigest()
    paths = sorted(args.cells.glob('*/*.json'))
    cells = [json.loads(path.read_text()) for path in paths]
    if len(cells) != len(design['shapes']) * len(design['methods']):
        raise SystemExit('Incomplete pilot cells')
    if any(c['design_sha256'] != design_hash or c['status'] != 'ok' for c in cells):
        raise SystemExit('Pilot contains failed or mismatched cells')
    slowest = sorted(cells, key=lambda c: c['seconds'], reverse=True)[:3]
    records = []
    for cell in slowest:
        if cell['method'] != 'adaptive':
            raise SystemExit('Unexpected slowest method; repeat method implementation needs review')
        obs = prepare_observation(cell['shape'], design['n'], design['noise'], design['seed'], dense_mult=design['dense_mult'])
        if obs['noise_record']['noisy_sha256'] != cell['input_sha256']:
            raise SystemExit('Input digest mismatch')
        start = time.perf_counter()
        out, info = adaptive_quadric(obs['Pn'], candidates=design['ridge_grid'], penalty=design['complexity_penalty'],
                                     k=design['k'], alpha=design['alpha'], return_info=True)
        elapsed = time.perf_counter() - start
        records.append({'shape': cell['shape'], 'method': cell['method'], 'seconds': elapsed,
                        'prior_seconds': cell['seconds'], 'input_sha256': cell['input_sha256'],
                        'output_sha256': hashlib.sha256(out.tobytes()).hexdigest(),
                        'selected_ridge_sha256': hashlib.sha256(info['ridge'].tobytes()).hexdigest()})
        print(cell['shape'], round(elapsed, 3), flush=True)
    package = Path(__file__).resolve().parents[1] / 'pfdenoise'
    source_hashes = {name: hashlib.sha256((package/name).read_bytes()).hexdigest()
                     for name in ('adaptive_quadric.py', 'quadric.py', 'noise.py', 'protocol.py', 'shapes.py')}
    payload = {'design_sha256': design_hash, 'repeat_script_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
               'source_sha256': source_hashes, 'provenance': provenance(), 'records': records}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('x', encoding='utf-8') as stream:
        json.dump(payload, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
