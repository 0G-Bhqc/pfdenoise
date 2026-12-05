"""Collect a preselected set of Google Scanned Objects for provenance review."""

import argparse
import hashlib
import json
import platform
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from pfdenoise.mesh_io import load_obj

# Chosen by provider titles before downloading geometry or running denoisers.
OBJECTS = (
    "Weisshai_Great_White_Shark",
    "Vtech_Roll_Learn_Turtle",
    "Vtech_Cruise_Learn_Car_25_Years",
    "Victor_Reversible_Bookend",
    "Utana_5_Porcelain_Ramekin_Large",
    "Ubisoft_RockSmith_Real_Tone_Cable_Xbox_360",
    "TriStar_Products_PPC_Power_Pressure_Cooker_XL_in_Black",
    "Toysmith_Windem_Up_Flippin_Animals_Dog",
    "Toys_R_Us_Treat_Dispenser_Smart_Puzzle_Foobler",
    "Top_Paw_Dog_Bowl_Blue_Paw_Bone_Ceramic_25_fl_oz_total",
    "Threshold_Tray_Rectangle_Porcelain",
    "Threshold_Salad_Plate_Square_Rim_Porcelain",
    "Threshold_Porcelain_Teapot_White",
    "Threshold_Porcelain_Pitcher_White",
    "Threshold_Porcelain_Coffee_Mug_All_Over_Bead_White",
    "Threshold_Textured_Damask_Bath_Towel_Pink",
    "Threshold_Basket_Natural_Finish_Fabric_Liner_Small",
    "Threshold_Bamboo_Ceramic_Soap_Dish",
    "Sushi_Mat",
    "Shurtape_Tape_Purple_CP28",
)
BASE = "https://fuel.gazebosim.org/1.0/GoogleResearch/models/"


def fetch(url):
    request = urllib.request.Request(url, headers={"User-Agent": "pfdenoise-research/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response:
        return response.read()


def collect(name, root):
    base = BASE + urllib.parse.quote(name, safe="")
    try:
        metadata_raw = fetch(base)
        metadata = json.loads(metadata_raw)
        if (metadata.get("name") != name or metadata.get("owner") != "GoogleResearch"
                or metadata.get("version") != 1 or metadata.get("license_id") != 2):
            raise ValueError("provider metadata has unexpected identity, version or license")
        source_url = base + "/1/files/meshes/model.obj"
        mesh = fetch(source_url)
        object_dir = root / name
        object_dir.mkdir()
        (object_dir / "provider-metadata.json").write_bytes(metadata_raw)
        mesh_path = object_dir / "model.obj"
        mesh_path.write_bytes(mesh)
        vertices, _, faces = load_obj(mesh_path)
        if faces is None or not len(faces):
            raise ValueError("mesh has no triangles")
        triangles = vertices[faces]
        area2 = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0],
                                        triangles[:, 2] - triangles[:, 0]), axis=1)
        diagonal = float(np.linalg.norm(np.ptp(vertices, axis=0)))
        return {
            "id": name, "identity": "gso:" + name,
            "status": "pending_review", "source_url": source_url,
            "provider_metadata_url": base, "provider_version": 1,
            "license_name": metadata["license_name"],
            "license_url": "https://creativecommons.org/licenses/by/4.0/",
            "path": f"{name}/model.obj", "sha256": hashlib.sha256(mesh).hexdigest(),
            "provider_metadata_sha256": hashlib.sha256(metadata_raw).hexdigest(),
            "bytes": len(mesh), "vertices": len(vertices), "faces": len(faces),
            "zero_area_faces": int(np.count_nonzero(area2 == 0)),
            "bbox_diagonal": diagonal,
        }
    except Exception as exc:  # Preserve all candidate failures for review.
        return {"id": name, "status": "download_or_parse_failed",
                "error": f"{type(exc).__name__}: {exc}"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    script_path = Path(__file__)
    mesh_io_path = script_path.resolve().parents[1] / "pfdenoise/mesh_io.py"
    script_sha = hashlib.sha256(script_path.read_bytes()).hexdigest()
    mesh_io_sha = hashlib.sha256(mesh_io_path.read_bytes()).hexdigest()
    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=5) as executor:
        results = list(executor.map(lambda name: collect(name, args.out), OBJECTS))
    report = {
        "schema": "pfdenoise.mesh-candidates/1",
        "role": "unreviewed candidates; no denoising or confirmation",
        "selection": "fixed provider titles chosen before geometry download",
        "provider": "Google Scanned Objects by Google Research",
        "provider_url": "https://research.google/blog/scanned-objects-by-google-research-a-dataset-of-3d-scanned-common-household-items/",
        "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "script_sha256": script_sha,
        "mesh_io_sha256": mesh_io_sha,
        "source_unchanged": (
            script_sha == hashlib.sha256(script_path.read_bytes()).hexdigest()
            and mesh_io_sha == hashlib.sha256(mesh_io_path.read_bytes()).hexdigest()
        ),
        "collected_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(), "numpy": np.__version__,
        "seconds": time.monotonic() - started,
        "candidates": results,
    }
    (args.out / "candidates.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    passed = sum(item["status"] == "pending_review" for item in results)
    print(f"{passed}/{len(results)} downloaded and parsed; all remain unreviewed")
    if passed != len(results) or not report["source_unchanged"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
