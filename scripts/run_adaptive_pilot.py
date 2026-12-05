"""Run the registered development timing pilot and save each method cell."""
import argparse
import hashlib
import json
import os
import tempfile
import time
from pathlib import Path

import numpy as np

from pfdenoise.adaptive_quadric import adaptive_quadric
from pfdenoise.exchange import provenance
from pfdenoise.protocol import prepare_observation
from pfdenoise.quadric import denoise_xyz
from pfdenoise.shapes import source_layer_distance, surface_distance


def write_atomic(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        name = stream.name
        try:
            stream.write(raw)
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            os.unlink(name)
            raise
    os.replace(name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--design", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    raw = args.design.read_bytes()
    config = json.loads(raw)
    design_hash = hashlib.sha256(raw).hexdigest()
    script_hash = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for shape in config["shapes"]:
        obs = prepare_observation(shape, config["n"], config["noise"], config["seed"], dense_mult=config["dense_mult"])
        points = obs["Pn"]
        layer = np.where(obs["P_ref"][:, 2] > 0, 1, -1) if shape == "bilayer" else None
        for method in config["methods"]:
            dest = args.out / shape / f"{method}.json"
            if dest.exists():
                raise SystemExit(f"Refusing to overwrite {dest}")
            started = time.perf_counter()
            info = None
            try:
                if method == "none":
                    output = points.copy()
                elif method == "fixed_plane":
                    output = denoise_xyz(points, model="plane", k=config["k"], alpha=config["alpha"])
                elif method.startswith("fixed_ridge_"):
                    ridge = float(method.removeprefix("fixed_ridge_"))
                    output = denoise_xyz(points, ridge=ridge, k=config["k"], alpha=config["alpha"])
                elif method == "adaptive":
                    output, info = adaptive_quadric(points, candidates=config["ridge_grid"], penalty=config["complexity_penalty"],
                                                     k=config["k"], alpha=config["alpha"], return_info=True)
                else:
                    raise ValueError(f"Unknown method {method}")
                elapsed = time.perf_counter() - started
                if output.shape != points.shape or not np.isfinite(output).all():
                    raise ValueError("invalid output shape or non-finite coordinates")
                dist = surface_distance(shape, output)
                metrics = {"p2s": float(np.mean(dist)), "p2s_p95": float(np.percentile(dist, 95)),
                           "mean_displacement": float(np.linalg.norm(output - points, axis=1).mean())}
                if layer is not None:
                    metrics["source_layer_p2s"] = float(source_layer_distance(output, layer).mean())
                    metrics["source_layer_cross_rate"] = float(np.mean(np.where(output[:, 2] >= 0, 1, -1) != layer))
                if info is not None:
                    chosen = info["ridge"]
                    metrics["selected_ridge_fraction"] = {str(r): float(np.mean(chosen == r)) for r in config["ridge_grid"]}
                    metrics["not_selected_fraction"] = float(np.mean(~np.isfinite(chosen)))
                result = {"status": "ok", "seconds": elapsed, "metrics": metrics}
            except Exception as exc:
                result = {"status": "error", "seconds": time.perf_counter() - started,
                          "error": f"{type(exc).__name__}: {exc}"}
            cell = {"design_sha256": design_hash, "script_sha256": script_hash, "shape": shape,
                    "method": method, "input_sha256": obs["noise_record"]["noisy_sha256"],
                    "provenance": provenance(), **result}
            write_atomic(dest, cell)
            print(shape, method, result["status"], round(result["seconds"], 3), flush=True)


if __name__ == "__main__":
    main()
