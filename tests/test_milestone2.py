"""Tests for Milestone 2 Tier-3 modules: tiling, segmentation, and QA compare."""

from __future__ import annotations

import json
from pathlib import Path

import trimesh

from generate_sample import generate_samples
from meshforge.pipeline import (
    build_spatial_tiles,
    compare_geometries,
    load_point_cloud,
    preprocess_point_cloud,
    run_tiled_streaming,
    segment_point_cloud,
)


def test_tiling_streaming_and_lods(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    raw = load_point_cloud(ref_path)
    clean, _ = preprocess_point_cloud(raw, voxel_size=0.05)

    tiles = build_spatial_tiles(clean, tile_size=1.8, overlap_ratio=0.05)
    assert len(tiles) >= 2

    out_dir = tmp_path / "tiled"
    result = run_tiled_streaming(
        clean,
        out_dir,
        tile_size=1.8,
        overlap_ratio=0.05,
        algo="poisson",
        depth=6,
    )
    assert result["tile_count"] >= 2
    assert result["workers"] <= 4
    for lod_name in ("lod_high.glb", "lod_medium.glb", "lod_low.glb"):
        lod_file = out_dir / lod_name
        assert lod_file.exists()
        assert lod_file.stat().st_size > 0
    assert (
        result["lod_triangles"]["low"]
        <= result["lod_triangles"]["medium"]
        <= result["lod_triangles"]["high"]
    )


def test_segmentation_multinode_glb_and_json(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    raw = load_point_cloud(ref_path)
    clean, _ = preprocess_point_cloud(raw, voxel_size=0.04)

    out_dir = tmp_path / "segmented"
    summary = segment_point_cloud(clean, out_dir)

    assert summary["plane_count"] >= 1
    assert summary["object_count"] >= 2

    glb_path = out_dir / "segmented_scene.glb"
    assert glb_path.exists()
    scene = trimesh.load(str(glb_path), force="scene")
    node_names = set(scene.geometry.keys())
    assert any(name.startswith("plane_") for name in node_names)
    assert any(name.startswith("object_") for name in node_names)

    segments_json = json.loads((out_dir / "segments.json").read_text(encoding="utf-8"))
    for seg in segments_json["segments"]:
        for key in ("id", "type", "point_count", "dimensions", "surface_area", "volume"):
            assert key in seg


def test_compare_fpfh_ransac_icp_heatmap(tmp_path: Path) -> None:
    ref_path, mod_path = generate_samples(tmp_path / "input")
    out_dir = tmp_path / "qa"

    report = compare_geometries(
        ref_path,
        mod_path,
        out_dir,
        tolerance_mm=15.0,
        preprocess_voxel=0.04,
    )

    assert (out_dir / "deviation_heatmap.glb").exists()
    qa_json = json.loads((out_dir / "qa_report.json").read_text(encoding="utf-8"))
    for key in (
        "rmse_mm",
        "max_deviation_mm",
        "pct_within_tolerance",
        "alignment_fitness",
    ):
        assert key in qa_json

    assert report["alignment_fitness"] > 0.6
    assert report["max_deviation_mm"] > 20.0
    assert 0.0 < report["pct_within_tolerance"] <= 100.0
