"""Reproduce the 24-input G2 development matrix without touching confirmation seed 7."""

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np

from pfdenoise.exchange import provenance
from pfdenoise.ipol_external import binary_path, ipol_bilateral, status
from pfdenoise.protocol import prepare_observation
from pfdenoise.quadric import FROZEN_ALPHA, FROZEN_K, RIDGE, denoise_xyz
from pfdenoise.shapes import BILAYER_GAP, source_layer_distance, surface_distance

SHAPES = ("plane", "sphere", "torus", "bilayer")
NOISES = ("gaussian", "gaussian_hi")
SEEDS = (0, 1, 2)
N = 10_000
COVERAGE = 0.75
TOLERANCE = 1e-4
STRENGTHS = (0.25, 0.5, 1.0)


def score(shape, out, noisy, original_dist, layer):
    p2s = surface_distance(shape, out)
    source_dist = p2s if layer is None else source_layer_distance(out, layer)
    steps = np.linalg.norm(out - noisy, axis=1)
    row = {
        "p2s": float(p2s.mean()),
        "p2s_p95": float(np.percentile(p2s, 95)),
        "mis_move_rate": float(np.mean(source_dist > original_dist + TOLERANCE)),
        "coverage": float(np.mean(steps > TOLERANCE)),
        "mean_displacement": float(steps.mean()),
        "n_out": len(out),
    }
    if layer is not None:
        row["source_layer_p2s"] = float(source_dist.mean())
        row["cross_layer_rate"] = float(np.mean(np.where(out[:, 2] >= 0, 1, -1) != layer))
    return row


def retained_step(noisy, full, selected):
    out = noisy.copy()
    out[selected] = full[selected]
    return out


def run_cell(shape, noise, seed):
    obs = prepare_observation(shape, N, noise, seed, dense_mult=1)
    noisy = obs["Pn"]
    layer = np.where(obs["P_ref"][:, 2] > 0, 1, -1) if shape == "bilayer" else None
    original_dist = (surface_distance(shape, noisy) if layer is None
                     else source_layer_distance(noisy, layer))

    def measure(out):
        return score(shape, out, noisy, original_dist, layer)

    started = time.perf_counter()
    plane = denoise_xyz(noisy, model="plane")
    plane_seconds = time.perf_counter() - started
    started = time.perf_counter()
    full, info = denoise_xyz(noisy, return_info=True)
    diagnostic_seconds = time.perf_counter() - started
    move = full - noisy
    lengths = np.linalg.norm(move, axis=1)
    # Compare the three rankings on the same eligible set and at exactly the same count.
    eligible = np.flatnonzero(lengths > TOLERANCE)
    count = int(COVERAGE * len(eligible))
    q = np.where(np.isfinite(info["q"]), info["q"], np.inf)
    by_q = eligible[np.argsort(q[eligible], kind="stable")[:count]]
    by_length = eligible[np.argsort(-lengths[eligible], kind="stable")[:count]]
    random = np.random.default_rng(10_000 + seed).permutation(eligible)[:count]
    rows = {
        "none": measure(noisy),
        "fixed_plane": dict(measure(plane), seconds=plane_seconds),
        "fixed_quadric": measure(full),
        "low_q_75": measure(retained_step(noisy, full, by_q)),
        "long_step_75": measure(retained_step(noisy, full, by_length)),
        "random_75": measure(retained_step(noisy, full, random)),
    }
    for strength in STRENGTHS:
        if strength != 1.0:
            rows[f"uniform_{strength:g}"] = measure(noisy + strength * move)
    started = time.perf_counter()
    try:
        external = ipol_bilateral(noisy, None)
        distances = surface_distance(shape, external)
        rows["ipol_bilateral"] = {
            "p2s": float(distances.mean()),
            "p2s_p95": float(np.percentile(distances, 95)),
            "n_out": len(external),
            "seconds": time.perf_counter() - started,
        }
    except (RuntimeError, ValueError) as exc:
        rows["ipol_bilateral"] = {"error": str(exc)}
    return {
        "shape": shape, "noise": noise, "seed": seed,
        "input_sha256": obs["noise_record"]["noisy_sha256"],
        "eligible": len(eligible), "retained": count,
        "quadric_with_diagnostics_seconds": diagnostic_seconds, "rows": rows,
    }


def summarize(cells):
    uniform_names = ("uniform_0.25", "uniform_0.5", "fixed_quadric")
    tuning = [cell["rows"] for cell in cells if cell["seed"] == 0]
    strength = min(uniform_names, key=lambda key: np.mean([
        rows[key]["p2s"] / rows["none"]["p2s"] for rows in tuning
    ]))
    checks = [cell["rows"] for cell in cells if cell["seed"] != 0]
    wins = sum(
        rows["low_q_75"]["p2s"] < rows[strength]["p2s"]
        and all(rows["low_q_75"]["mis_move_rate"] < rows[key]["mis_move_rate"]
                for key in ("long_step_75", "random_75"))
        for rows in checks
    )
    return {
        "best_uniform_on_seed_0": strength,
        "development_checks": len(checks),
        "joint_gate_wins": wins,
        "external_failures": sum("error" in c["rows"]["ipol_bilateral"] for c in cells),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.out.exists():
        parser.error(f"Output already exists: {args.out}")
    ipol = binary_path()
    if ipol is None:
        parser.error("Set PF_IPOL_BILATERAL to the built IPOL 2017.179 executable")
    cells = []
    for shape in SHAPES:
        for noise in NOISES:
            for seed in SEEDS:
                cell = run_cell(shape, noise, seed)
                cells.append(cell)
                print(shape, noise, seed, "q75", cell["rows"]["low_q_75"]["p2s"],
                      "long75", cell["rows"]["long_step_75"]["p2s"], flush=True)
    doc = {
        "role": "development",
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "config": {
            "n": N, "shapes": SHAPES, "noises": NOISES, "seeds": SEEDS,
            "k": FROZEN_K, "alpha": FROZEN_ALPHA, "ridge": RIDGE,
            "coverage_of_eligible": COVERAGE, "distance_tolerance": TOLERANCE,
            "uniform_strengths": STRENGTHS, "bilayer_gap": BILAYER_GAP,
        },
        "provenance": provenance(),
        "external_baseline": dict(
            status(), sha256=hashlib.sha256(ipol.read_bytes()).hexdigest(),
        ),
        "summary": summarize(cells),
        "cells": cells,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        json.dump(doc, file, ensure_ascii=False, indent=2, allow_nan=False)
        file.write("\n")


if __name__ == "__main__":
    main()
