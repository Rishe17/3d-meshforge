"""Mesh cleanup, decimation, Taubin smoothing, export, and report generation."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import open3d as o3d
import trimesh

from .ingest import load_point_cloud
from .preprocess import preprocess_point_cloud
from .reconstruct import reconstruct_mesh
from .telemetry import ProgressCallback, emit_progress


def cleanup_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Remove degenerate, duplicated, non-manifold, and unreferenced geometry."""
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_duplicated_vertices()
    mesh.remove_non_manifold_edges()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def decimate_and_smooth(
    mesh: o3d.geometry.TriangleMesh,
    *,
    target_triangles: Optional[int] = None,
    smooth_iterations: int = 5,
    progress_cb: Optional[ProgressCallback] = None,
) -> o3d.geometry.TriangleMesh:
    """Apply optional quadric decimation, Taubin smoothing, and mesh cleanup."""
    emit_progress(progress_cb, "postprocess", 0.0)
    out = cleanup_mesh(mesh)

    if target_triangles is not None and target_triangles > 0 and len(out.triangles) > target_triangles:
        out = out.simplify_quadric_decimation(target_number_of_triangles=int(target_triangles))

    emit_progress(progress_cb, "postprocess", 45.0)

    if smooth_iterations > 0 and len(out.triangles) > 0:
        out = out.filter_smooth_taubin(number_of_iterations=int(smooth_iterations))

    out = cleanup_mesh(out)
    emit_progress(progress_cb, "postprocess", 80.0)
    return out


def open3d_to_trimesh(mesh: o3d.geometry.TriangleMesh) -> trimesh.Trimesh:
    """Convert an Open3D TriangleMesh into a Trimesh preserving vertex colors."""
    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    vertex_normals = (
        np.asarray(mesh.vertex_normals, dtype=np.float64)
        if mesh.has_vertex_normals() and len(mesh.vertex_normals) == len(vertices)
        else None
    )
    vertex_colors = None
    if mesh.has_vertex_colors() and len(mesh.vertex_colors) == len(vertices):
        rgb = np.clip(np.asarray(mesh.vertex_colors, dtype=np.float64), 0.0, 1.0)
        alpha = np.ones((len(rgb), 1), dtype=np.float64)
        vertex_colors = np.round(np.hstack((rgb, alpha)) * 255.0).astype(np.uint8)

    return trimesh.Trimesh(
        vertices=vertices,
        faces=faces,
        vertex_normals=vertex_normals,
        vertex_colors=vertex_colors,
        process=False,
    )


def export_mesh(
    mesh: o3d.geometry.TriangleMesh,
    output_dir: Path | str,
    *,
    stem: str = "mesh",
    formats: tuple[str, ...] = ("glb", "obj", "stl"),
) -> dict[str, Path]:
    """Export an Open3D TriangleMesh to .glb, .obj, and/or .stl files."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tm = open3d_to_trimesh(mesh)

    exported: dict[str, Path] = {}
    for fmt in formats:
        ext = fmt.lower().lstrip(".")
        target = out_dir / f"{stem}.{ext}"
        if ext in {"glb", "obj", "stl"}:
            tm.export(file_obj=str(target), file_type=ext)
            exported[ext] = target
        else:
            raise ValueError(f"Unsupported export format '{fmt}'.")
    return exported


def write_report(report: dict[str, Any], path: Path | str) -> Path:
    """Write a JSON pipeline report to disk."""
    report_path = Path(path)
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report_path


def _mesh_bounding_box(mesh: o3d.geometry.TriangleMesh) -> dict[str, list[float]]:
    if len(mesh.vertices) == 0:
        return {"min": [0.0, 0.0, 0.0], "max": [0.0, 0.0, 0.0], "extents": [0.0, 0.0, 0.0]}
    bbox = mesh.get_axis_aligned_bounding_box()
    return {
        "min": [round(float(v), 6) for v in bbox.get_min_bound()],
        "max": [round(float(v), 6) for v in bbox.get_max_bound()],
        "extents": [round(float(v), 6) for v in bbox.get_extent()],
    }


def run_conversion_pipeline(
    input_path: Path | str,
    output_dir: Path | str,
    *,
    algo: str = "imls",
    voxel_size: Optional[float] = None,
    target_points: int = 2_000_000,
    depth: int = 9,
    imls_resolution: int = 96,
    density_trim_quantile: float = 0.05,
    target_triangles: Optional[int] = None,
    smooth_iterations: int = 3,
    colormap: str = "viridis",
    export_surfel_cloud: bool = True,
    formats: tuple[str, ...] = ("glb", "obj", "stl"),
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Execute ingest -> preprocess -> surfels -> reconstruct -> postprocess -> export + report.json."""
    from .surfels import export_surfels

    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    timings: dict[str, float] = {}
    peak_ram = 0.0

    t_in = time.perf_counter()
    raw_pcd = load_point_cloud(input_path, colormap=colormap, progress_cb=progress_cb)
    timings["ingest"] = round(time.perf_counter() - t_in, 4)

    clean_pcd, prep_stats = preprocess_point_cloud(
        raw_pcd,
        voxel_size=voxel_size,
        target_points=target_points,
        progress_cb=progress_cb,
    )
    del raw_pcd
    timings["preprocess"] = prep_stats["duration_s"]
    peak_ram = max(peak_ram, prep_stats["peak_ram_mb"])

    surfel_meta: Optional[dict[str, Any]] = None
    if export_surfel_cloud:
        surfel_meta = export_surfels(
            clean_pcd,
            out_dir,
            stem="surfels",
            progress_cb=progress_cb,
        )
        timings["surfels"] = surfel_meta["duration_s"]
        peak_ram = max(peak_ram, surfel_meta["peak_ram_mb"])

    mesh, recon_stats = reconstruct_mesh(
        clean_pcd,
        algo=algo,
        depth=depth,
        imls_resolution=imls_resolution,
        density_trim_quantile=density_trim_quantile,
        base_spacing=prep_stats["spacing"],
        progress_cb=progress_cb,
    )
    del clean_pcd
    timings["reconstruct"] = recon_stats["duration_s"]
    peak_ram = max(peak_ram, recon_stats["peak_ram_mb"])

    t_post = time.perf_counter()
    mesh = decimate_and_smooth(
        mesh,
        target_triangles=target_triangles,
        smooth_iterations=smooth_iterations,
        progress_cb=progress_cb,
    )
    exported = export_mesh(mesh, out_dir, stem="mesh", formats=formats)
    timings["postprocess"] = round(time.perf_counter() - t_post, 4)
    peak_ram = max(peak_ram, emit_progress(progress_cb, "postprocess", 100.0))

    tm = open3d_to_trimesh(mesh)
    report: dict[str, Any] = {
        "input_file": str(Path(input_path)),
        "algo": algo,
        "input_points": prep_stats["input_points"],
        "clean_points": prep_stats["clean_points"],
        "vertex_count": len(mesh.vertices),
        "triangle_count": len(mesh.triangles),
        "bounding_box": _mesh_bounding_box(mesh),
        "is_watertight": bool(tm.is_watertight),
        "timings_s": timings,
        "total_duration_s": round(sum(timings.values()), 4),
        "peak_ram_mb": round(peak_ram, 2),
        "outputs": {k: str(v) for k, v in exported.items()},
        "preprocess": prep_stats,
        "reconstruct": recon_stats,
    }
    if surfel_meta is not None:
        report["surfels"] = {
            "count": surfel_meta["count"],
            "file": surfel_meta["file"],
            "median_radius": surfel_meta["median_radius"],
        }
        report["outputs"]["surfels_bin"] = surfel_meta["bin_path"]
        report["outputs"]["surfels_meta"] = surfel_meta["meta_path"]
    report_path = write_report(report, out_dir / "report.json")
    report["report_path"] = str(report_path)
    return report
