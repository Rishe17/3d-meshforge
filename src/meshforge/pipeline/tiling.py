"""Out-of-core 3D spatial grid tiling and progressive LOD export."""

from __future__ import annotations

import os
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Optional

import numpy as np
import open3d as o3d

from .ingest import load_point_cloud
from .postprocess import cleanup_mesh, export_mesh
from .preprocess import estimate_spacing, preprocess_point_cloud
from .reconstruct import reconstruct_mesh
from .telemetry import ProgressCallback, emit_progress


def _max_workers() -> int:
    return min(4, os.cpu_count() or 1)


def _process_tile_worker(payload: dict[str, Any]) -> Optional[dict[str, Any]]:
    """Reconstruct a single spatial tile in a worker process and save it to disk."""
    points = np.asarray(payload["points"], dtype=np.float64)
    if len(points) < 20:
        return None

    colors = payload.get("colors")
    normals = payload.get("normals")
    core_min = np.asarray(payload["core_min"], dtype=np.float64)
    core_max = np.asarray(payload["core_max"], dtype=np.float64)
    tile_path = Path(payload["tile_path"])
    algo = str(payload["algo"])
    depth = int(payload["depth"])
    spacing = float(payload["spacing"])

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points)
    if colors is not None:
        pcd.colors = o3d.utility.Vector3dVector(np.asarray(colors, dtype=np.float64))
    if normals is not None:
        pcd.normals = o3d.utility.Vector3dVector(np.asarray(normals, dtype=np.float64))
    else:
        radius = max(spacing * 3.0, 1e-3)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=25)
        )

    mesh, _ = reconstruct_mesh(
        pcd,
        algo=algo,
        depth=depth,
        density_trim_quantile=0.05,
        base_spacing=spacing,
    )
    del pcd

    if len(mesh.triangles) == 0:
        return None

    # Crop reconstructed vertices back to the non-overlapping core cell
    verts = np.asarray(mesh.vertices, dtype=np.float64)
    inside = np.all((verts >= core_min) & (verts <= core_max), axis=1)
    if np.any(~inside):
        mesh.remove_vertices_by_mask(~inside)

    if len(mesh.triangles) == 0:
        return None

    mesh = cleanup_mesh(mesh)
    tile_path.parent.mkdir(parents=True, exist_ok=True)
    o3d.io.write_triangle_mesh(str(tile_path), mesh)
    return {
        "tile_id": payload["tile_id"],
        "tile_path": str(tile_path),
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
    }


def build_spatial_tiles(
    pcd: o3d.geometry.PointCloud,
    *,
    tile_size: float = 2.0,
    overlap_ratio: float = 0.05,
    min_points_per_tile: int = 25,
) -> list[dict[str, Any]]:
    """Partition a point cloud into overlapping 3D grid tiles."""
    if tile_size <= 0.0:
        raise ValueError("tile_size must be positive.")
    if not (0.0 <= overlap_ratio < 0.5):
        raise ValueError("overlap_ratio must be in [0.0, 0.5).")

    points = np.asarray(pcd.points, dtype=np.float64)
    if len(points) == 0:
        return []

    colors = np.asarray(pcd.colors, dtype=np.float64) if pcd.has_colors() else None
    normals = np.asarray(pcd.normals, dtype=np.float64) if pcd.has_normals() else None

    min_bound = points.min(axis=0)
    max_bound = points.max(axis=0)
    pad = tile_size * overlap_ratio
    eps = 1e-6

    grid_counts = np.maximum(np.ceil((max_bound - min_bound) / tile_size).astype(int), 1)
    tiles: list[dict[str, Any]] = []

    for ix in range(int(grid_counts[0])):
        for iy in range(int(grid_counts[1])):
            for iz in range(int(grid_counts[2])):
                core_min = min_bound + np.array([ix, iy, iz], dtype=np.float64) * tile_size
                core_max = core_min + tile_size
                if ix == grid_counts[0] - 1:
                    core_max[0] = max_bound[0] + eps
                if iy == grid_counts[1] - 1:
                    core_max[1] = max_bound[1] + eps
                if iz == grid_counts[2] - 1:
                    core_max[2] = max_bound[2] + eps

                padded_min = core_min - pad
                padded_max = core_max + pad
                mask = np.all((points >= padded_min) & (points <= padded_max), axis=1)
                count = int(np.sum(mask))
                if count < min_points_per_tile:
                    continue

                tile: dict[str, Any] = {
                    "tile_id": f"tile_{ix}_{iy}_{iz}",
                    "points": points[mask].copy(),
                    "colors": colors[mask].copy() if colors is not None else None,
                    "normals": normals[mask].copy() if normals is not None else None,
                    "core_min": core_min.copy(),
                    "core_max": core_max.copy(),
                }
                tiles.append(tile)

    return tiles


def _export_lods(
    merged_mesh: o3d.geometry.TriangleMesh,
    output_dir: Path,
    *,
    medium_ratio: float = 0.35,
    low_ratio: float = 0.10,
) -> tuple[dict[str, Path], dict[str, int]]:
    """Export lod_high.glb, lod_medium.glb, and lod_low.glb from a merged mesh."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    high_tri = len(merged_mesh.triangles)

    high_path = export_mesh(merged_mesh, out_dir, stem="lod_high", formats=("glb",))["glb"]

    med_target = max(int(high_tri * medium_ratio), min(high_tri, 200))
    if high_tri > med_target > 0:
        med_mesh = cleanup_mesh(merged_mesh.simplify_quadric_decimation(med_target))
    else:
        med_mesh = merged_mesh
    med_path = export_mesh(med_mesh, out_dir, stem="lod_medium", formats=("glb",))["glb"]
    med_tri = len(med_mesh.triangles)

    low_target = max(int(high_tri * low_ratio), min(high_tri, 100))
    if med_tri > low_target > 0:
        low_mesh = cleanup_mesh(med_mesh.simplify_quadric_decimation(low_target))
    else:
        low_mesh = med_mesh
    low_path = export_mesh(low_mesh, out_dir, stem="lod_low", formats=("glb",))["glb"]
    low_tri = len(low_mesh.triangles)

    if med_mesh is not merged_mesh:
        del med_mesh
    if low_mesh is not merged_mesh:
        del low_mesh

    return (
        {"high": high_path, "medium": med_path, "low": low_path},
        {"high": high_tri, "medium": med_tri, "low": low_tri},
    )


def run_tiled_streaming(
    input_or_pcd: Path | str | o3d.geometry.PointCloud,
    output_dir: Path | str,
    *,
    tile_size: float = 2.0,
    overlap_ratio: float = 0.05,
    algo: str = "poisson",
    depth: int = 7,
    voxel_size: Optional[float] = None,
    target_points: int = 2_000_000,
    colormap: str = "viridis",
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Reconstruct a point cloud out-of-core across spatial tiles and export LOD GLBs."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peak_ram = emit_progress(progress_cb, "tiling", 0.0)

    if isinstance(input_or_pcd, (str, Path)):
        raw_pcd = load_point_cloud(input_or_pcd, colormap=colormap, progress_cb=progress_cb)
        clean_pcd, prep_stats = preprocess_point_cloud(
            raw_pcd,
            voxel_size=voxel_size,
            target_points=target_points,
            progress_cb=progress_cb,
        )
        del raw_pcd
        spacing = float(prep_stats["spacing"])
    else:
        clean_pcd = input_or_pcd
        spacing = estimate_spacing(clean_pcd)

    tiles = build_spatial_tiles(
        clean_pcd,
        tile_size=tile_size,
        overlap_ratio=overlap_ratio,
    )
    if not tiles:
        raise ValueError("No valid spatial tiles could be generated from point cloud.")

    del clean_pcd
    peak_ram = max(peak_ram, emit_progress(progress_cb, "tiling", 15.0))

    workers = _max_workers()
    tile_results: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="meshforge_tiles_") as tmp_str:
        tmp_dir = Path(tmp_str)
        payloads: list[dict[str, Any]] = []
        for tile in tiles:
            tile["tile_path"] = str(tmp_dir / f"{tile['tile_id']}.ply")
            tile["algo"] = algo
            tile["depth"] = depth
            tile["spacing"] = spacing
            payloads.append(tile)

        completed = 0
        total = len(payloads)
        with ProcessPoolExecutor(max_workers=workers) as executor:
            futures = [executor.submit(_process_tile_worker, payload) for payload in payloads]
            for fut in as_completed(futures):
                completed += 1
                res = fut.result()
                if res is not None:
                    tile_results.append(res)
                pct = 15.0 + 65.0 * (completed / max(total, 1))
                peak_ram = max(peak_ram, emit_progress(progress_cb, "tiling", pct))

        del payloads
        del tiles

        if not tile_results:
            raise RuntimeError("All spatial tiles failed to produce triangles.")

        merged = o3d.geometry.TriangleMesh()
        for res in tile_results:
            part = o3d.io.read_triangle_mesh(res["tile_path"])
            merged += part
            del part

    merged = cleanup_mesh(merged)
    peak_ram = max(peak_ram, emit_progress(progress_cb, "tiling", 85.0))

    lod_paths, lod_tris = _export_lods(merged, out_dir)
    vertex_count = len(merged.vertices)
    del merged

    peak_ram = max(peak_ram, emit_progress(progress_cb, "tiling", 100.0))
    return {
        "tile_size": tile_size,
        "overlap_ratio": overlap_ratio,
        "workers": workers,
        "tile_count": len(tile_results),
        "vertex_count": vertex_count,
        "triangle_count": lod_tris["high"],
        "lod_triangles": lod_tris,
        "lod_paths": {k: str(v) for k, v in lod_paths.items()},
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": round(peak_ram, 2),
    }
