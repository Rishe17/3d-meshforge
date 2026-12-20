"""Surface reconstruction via Multi-Radius BPA and Screened Poisson."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import open3d as o3d

from .preprocess import estimate_spacing
from .telemetry import ProgressCallback, emit_progress


def _ensure_normals(pcd: o3d.geometry.PointCloud, spacing: float) -> None:
    if not pcd.has_normals():
        radius = max(spacing * 3.0, 1e-3)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
        )


def reconstruct_bpa(
    pcd: o3d.geometry.PointCloud,
    *,
    radii_multipliers: tuple[float, ...] = (1.0, 2.0, 4.0),
    base_spacing: Optional[float] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Reconstruct a triangle mesh using Multi-Radius Ball Pivoting ([d, 2d, 4d])."""
    t0 = time.perf_counter()
    peak_ram = emit_progress(progress_cb, "reconstruct_bpa", 0.0)

    spacing = base_spacing if (base_spacing is not None and base_spacing > 0.0) else estimate_spacing(pcd)
    _ensure_normals(pcd, spacing)
    radii = [spacing * float(m) for m in radii_multipliers]

    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_bpa", 30.0))
    mesh = o3d.geometry.TriangleMesh.create_from_point_cloud_ball_pivoting(
        pcd,
        o3d.utility.DoubleVector(radii),
    )
    mesh.compute_vertex_normals()
    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_bpa", 100.0))

    stats = {
        "algo": "bpa",
        "radii": [round(r, 6) for r in radii],
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": peak_ram,
    }
    return mesh, stats


def reconstruct_poisson(
    pcd: o3d.geometry.PointCloud,
    *,
    depth: int = 9,
    density_trim_quantile: float = 0.05,
    progress_cb: Optional[ProgressCallback] = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Reconstruct a triangle mesh using Screened Poisson with bottom-5% density trimming."""
    t0 = time.perf_counter()
    peak_ram = emit_progress(progress_cb, "reconstruct_poisson", 0.0)

    spacing = estimate_spacing(pcd)
    _ensure_normals(pcd, spacing)
    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_poisson", 25.0))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd,
        depth=int(depth),
    )
    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_poisson", 75.0))

    density_arr = np.asarray(densities, dtype=np.float64)
    trimmed_vertices = 0
    if 0.0 < density_trim_quantile < 1.0 and density_arr.size > 0:
        threshold = float(np.quantile(density_arr, density_trim_quantile))
        remove_mask = density_arr < threshold
        trimmed_vertices = int(np.sum(remove_mask))
        mesh.remove_vertices_by_mask(remove_mask)

    mesh.compute_vertex_normals()
    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_poisson", 100.0))

    stats = {
        "algo": "poisson",
        "depth": int(depth),
        "density_trim_quantile": density_trim_quantile,
        "trimmed_vertices": trimmed_vertices,
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": peak_ram,
    }
    return mesh, stats


def reconstruct_mesh(
    pcd: o3d.geometry.PointCloud,
    *,
    algo: str = "imls",
    depth: int = 9,
    density_trim_quantile: float = 0.05,
    base_spacing: Optional[float] = None,
    imls_resolution: int = 96,
    progress_cb: Optional[ProgressCallback] = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Dispatch surface reconstruction to edge-aware IMLS Marching Cubes (default), BPA, or Poisson."""
    normalized = algo.lower().strip()
    if normalized in {"imls", "rimls"}:
        from .imls import reconstruct_imls

        return reconstruct_imls(
            pcd,
            resolution=imls_resolution,
            base_spacing=base_spacing,
            progress_cb=progress_cb,
        )
    if normalized == "bpa":
        return reconstruct_bpa(pcd, base_spacing=base_spacing, progress_cb=progress_cb)
    if normalized == "poisson":
        return reconstruct_poisson(
            pcd,
            depth=depth,
            density_trim_quantile=density_trim_quantile,
            progress_cb=progress_cb,
        )
    raise ValueError(
        f"Unsupported reconstruction algorithm '{algo}'. Choose 'imls', 'bpa', or 'poisson'."
    )
