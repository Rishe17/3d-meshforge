"""Baseline tests for Milestone 1 core pipeline."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import open3d as o3d

from generate_sample import generate_samples
from meshforge.pipeline import (
    intensity_to_rgb,
    load_point_cloud,
    preprocess_point_cloud,
    reconstruct_mesh,
    run_conversion_pipeline,
)


def _write_ascii_intensity_ply(path: Path) -> None:
    pts = np.array(
        [
            [0.0, 0.0, 0.0, 0.1],
            [0.1, 0.0, 0.0, 0.3],
            [0.2, 0.0, 0.0, 0.6],
            [0.0, 0.1, 0.0, 0.9],
            [0.1, 0.1, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    lines = [
        "ply",
        "format ascii 1.0",
        f"element vertex {len(pts)}",
        "property float x",
        "property float y",
        "property float z",
        "property float intensity",
        "end_header",
    ]
    for row in pts:
        lines.append(f"{row[0]} {row[1]} {row[2]} {row[3]}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_generate_sample_and_ingest(tmp_path: Path) -> None:
    ref_path, mod_path = generate_samples(tmp_path)
    assert ref_path.exists()
    assert mod_path.exists()

    pcd = load_point_cloud(ref_path)
    assert len(pcd.points) > 5000
    assert pcd.has_colors()


def test_intensity_fallback_ply_and_colormap(tmp_path: Path) -> None:
    ply_path = tmp_path / "intensity_only.ply"
    _write_ascii_intensity_ply(ply_path)

    pcd = load_point_cloud(ply_path, colormap="turbo")
    assert len(pcd.points) == 5
    assert pcd.has_colors()

    colors = intensity_to_rgb(np.array([0.0, 0.5, 1.0]), colormap="viridis")
    assert colors.shape == (3, 3)
    assert np.all((colors >= 0.0) & (colors <= 1.0))


def test_ingest_pcd(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path)
    pcd = o3d.io.read_point_cloud(str(ref_path))
    pcd_path = tmp_path / "scene.pcd"
    o3d.io.write_point_cloud(str(pcd_path), pcd)

    loaded = load_point_cloud(pcd_path)
    assert len(loaded.points) == len(pcd.points)


def test_preprocess_and_reconstruct_bpa_and_poisson(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path)
    raw = load_point_cloud(ref_path)
    clean, stats = preprocess_point_cloud(raw, voxel_size=0.04)
    assert clean.has_normals()
    assert stats["clean_points"] > 100

    bpa_mesh, bpa_stats = reconstruct_mesh(clean, algo="bpa", base_spacing=stats["spacing"])
    assert len(bpa_mesh.triangles) > 100
    assert bpa_stats["algo"] == "bpa"
    assert len(bpa_stats["radii"]) == 3

    poi_mesh, poi_stats = reconstruct_mesh(clean, algo="poisson", depth=6)
    assert len(poi_mesh.triangles) > 100
    assert poi_stats["algo"] == "poisson"
    assert poi_stats["trimmed_vertices"] >= 0


def test_run_conversion_pipeline_exports_and_report(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    events: list[tuple[str, float, float]] = []

    report = run_conversion_pipeline(
        ref_path,
        tmp_path / "out",
        algo="poisson",
        voxel_size=0.05,
        depth=6,
        smooth_iterations=2,
        target_triangles=2000,
        progress_cb=lambda stage, pct, ram_mb: events.append((stage, pct, ram_mb)),
    )

    out_dir = tmp_path / "out"
    for ext in ("glb", "obj", "stl"):
        assert (out_dir / f"mesh.{ext}").exists()
        assert (out_dir / f"mesh.{ext}").stat().st_size > 0

    report_path = out_dir / "report.json"
    assert report_path.exists()
    loaded = json.loads(report_path.read_text(encoding="utf-8"))
    for key in (
        "vertex_count",
        "triangle_count",
        "bounding_box",
        "is_watertight",
        "timings_s",
        "peak_ram_mb",
    ):
        assert key in loaded
    assert report["triangle_count"] > 100
    assert len(events) > 0
    assert all(ram > 0.0 for _, _, ram in events)
