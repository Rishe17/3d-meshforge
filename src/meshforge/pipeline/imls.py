"""Edge-aware RIMLS/IMLS implicit signed distance field + Marching Cubes reconstruction.

Zero Ball Pivoting, zero Screened Poisson: evaluates a narrow-band Robust Implicit
Moving Least Squares (RIMLS) field on an adaptive 3D grid and extracts crisp,
hole-free surfaces with Marching Cubes plus inverse-distance color transfer.
"""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from .preprocess import estimate_spacing
from .telemetry import ProgressCallback, emit_progress


def _ensure_normals(pcd: o3d.geometry.PointCloud, spacing: float) -> None:
    if not pcd.has_normals():
        radius = max(spacing * 3.0, 1e-3)
        pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=radius, max_nn=30)
        )
        if len(pcd.points) >= 10:
            if len(pcd.points) <= 50_000:
                try:
                    pcd.orient_normals_consistent_tangent_plane(min(15, len(pcd.points) - 1))
                except RuntimeError:
                    pcd.orient_normals_to_align_with_direction(
                        np.array([0.0, 0.0, 1.0], dtype=np.float64)
                    )
            else:
                pcd.orient_normals_to_align_with_direction(
                    np.array([0.0, 0.0, 1.0], dtype=np.float64)
                )


def _compute_grid_shape(
    extents: np.ndarray,
    max_resolution: int,
) -> tuple[np.ndarray, float]:
    max_extent = float(np.max(extents))
    if max_extent <= 1e-9:
        return np.array([16, 16, 16], dtype=np.int32), 0.01
    cell_size = max_extent / float(max(max_resolution - 1, 16))
    shape = np.maximum(np.ceil(extents / cell_size).astype(np.int32) + 1, 8)
    return shape, cell_size


def _evaluate_rimls_chunk(
    query_pts: np.ndarray,
    points: np.ndarray,
    normals: np.ndarray,
    tree: cKDTree,
    *,
    k_neighbors: int,
    sigma_spatial: float,
    sigma_normal: float,
    irls_iters: int,
) -> np.ndarray:
    """Evaluate edge-aware Robust IMLS signed distance at a batch of grid points."""
    dists, idx = tree.query(query_pts, k=k_neighbors)
    if k_neighbors == 1:
        dists = dists[:, None]
        idx = idx[:, None]

    nbr_p = points[idx]        # (M, K, 3)
    nbr_n = normals[idx]       # (M, K, 3)
    diff = query_pts[:, None, :] - nbr_p  # (M, K, 3)
    proj = np.sum(nbr_n * diff, axis=2)   # (M, K) signed distance along each normal

    inv_s2 = 1.0 / max(sigma_spatial * sigma_spatial, 1e-12)
    w_spatial = np.exp(-0.5 * (dists * dists) * inv_s2)

    # Initial IMLS pass
    w = w_spatial
    w_sum = np.maximum(np.sum(w, axis=1), 1e-12)
    f_val = np.sum(w * proj, axis=1) / w_sum

    if irls_iters > 0:
        inv_n2 = 1.0 / max(sigma_normal * sigma_normal, 1e-6)
        sigma_r = max(sigma_spatial * 0.45, 1e-4)
        inv_r2 = 1.0 / (sigma_r * sigma_r)
        for _ in range(irls_iters):
            # Local weighted average normal (sharp-edge aware weighting)
            n_avg = np.sum(w[:, :, None] * nbr_n, axis=1)
            n_norm = np.maximum(np.linalg.norm(n_avg, axis=1, keepdims=True), 1e-12)
            n_avg = n_avg / n_norm

            n_diff = nbr_n - n_avg[:, None, :]
            n_diff_sq = np.sum(n_diff * n_diff, axis=2)
            res = proj - f_val[:, None]

            w_normal = np.exp(-0.5 * n_diff_sq * inv_n2)
            w_res = np.exp(-0.5 * (res * res) * inv_r2)
            w = w_spatial * w_normal * w_res
            w_sum = np.maximum(np.sum(w, axis=1), 1e-12)
            f_val = np.sum(w * proj, axis=1) / w_sum

    return f_val


def reconstruct_imls(
    pcd: o3d.geometry.PointCloud,
    *,
    resolution: int = 96,
    k_neighbors: int = 18,
    irls_iters: int = 2,
    sigma_normal: float = 0.45,
    base_spacing: Optional[float] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> tuple[o3d.geometry.TriangleMesh, dict[str, Any]]:
    """Reconstruct a crisp triangle mesh via narrow-band edge-aware RIMLS + Marching Cubes."""
    t0 = time.perf_counter()
    peak_ram = emit_progress(progress_cb, "reconstruct_imls", 0.0)

    n_pts = len(pcd.points)
    if n_pts < 4:
        raise ValueError("Need at least 4 points for IMLS Marching Cubes reconstruction.")

    spacing = (
        float(base_spacing)
        if (base_spacing is not None and base_spacing > 0.0)
        else estimate_spacing(pcd)
    )
    _ensure_normals(pcd, spacing)

    points = np.asarray(pcd.points, dtype=np.float64)
    normals = np.asarray(pcd.normals, dtype=np.float64)
    norm_lens = np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-12)
    normals = normals / norm_lens
    colors = np.asarray(pcd.colors, dtype=np.float64) if pcd.has_colors() else None

    tree = cKDTree(points)
    min_pt = points.min(axis=0)
    max_pt = points.max(axis=0)

    k = min(int(k_neighbors), n_pts)
    pad = max(spacing * 3.0, float(np.max(max_pt - min_pt)) * 0.035)
    grid_min = min_pt - pad
    grid_max = max_pt + pad
    extents = grid_max - grid_min

    res = int(max(24, min(resolution, 180)))
    shape, cell_size = _compute_grid_shape(extents, res)
    sigma_spatial = max(spacing * 1.45, cell_size * 1.15)
    band_radius = max(cell_size * 2.2, spacing * 2.8)
    trim_radius = max(cell_size * 1.85, spacing * 2.35)

    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_imls", 15.0))

    # Build sparse narrow-band voxel mask directly from point bounds (memory-safe)
    active_mask = np.zeros(tuple(shape.tolist()), dtype=bool)
    band_cells = max(int(np.ceil(band_radius / cell_size)), 2)
    p_idx = np.clip(np.round((points - grid_min) / cell_size).astype(np.int32), 0, shape - 1)

    for ox in range(-band_cells, band_cells + 1):
        for oy in range(-band_cells, band_cells + 1):
            for oz in range(-band_cells, band_cells + 1):
                if ox * ox + oy * oy + oz * oz > band_cells * band_cells + 1:
                    continue
                sx = np.clip(p_idx[:, 0] + ox, 0, shape[0] - 1)
                sy = np.clip(p_idx[:, 1] + oy, 0, shape[1] - 1)
                sz = np.clip(p_idx[:, 2] + oz, 0, shape[2] - 1)
                active_mask[sx, sy, sz] = True

    active_indices = np.argwhere(active_mask)
    active_count = len(active_indices)
    sdf = np.full(tuple(shape.tolist()), np.float32(band_radius), dtype=np.float32)

    chunk_size = 25_000
    for start in range(0, active_count, chunk_size):
        end = min(start + chunk_size, active_count)
        q_idx = active_indices[start:end]
        q_pts = grid_min + q_idx.astype(np.float64) * cell_size
        vals = _evaluate_rimls_chunk(
            q_pts,
            points,
            normals,
            tree,
            k_neighbors=k,
            sigma_spatial=sigma_spatial,
            sigma_normal=sigma_normal,
            irls_iters=irls_iters,
        )
        sdf[q_idx[:, 0], q_idx[:, 1], q_idx[:, 2]] = vals.astype(np.float32)
        pct = 15.0 + 60.0 * (end / max(active_count, 1))
        peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_imls", pct))

    # Extract zero-isosurface via Marching Cubes
    has_neg = bool(np.any(sdf < 0.0))
    has_pos = bool(np.any(sdf > 0.0))
    if not (has_neg and has_pos):
        raise RuntimeError("IMLS field did not cross zero; ensure input normals are oriented.")

    verts_local, faces, mc_normals, _ = marching_cubes(
        sdf,
        level=0.0,
        spacing=(cell_size, cell_size, cell_size),
        allow_degenerate=False,
    )
    del sdf, active_mask
    verts = verts_local + grid_min
    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_imls", 85.0))

    # Trim any triangles far from real scanned points (eliminates ballooning artifacts)
    tri_centroids = verts[faces].mean(axis=1)
    c_dists, _ = tree.query(tri_centroids, k=1)
    keep_tri = c_dists <= trim_radius
    faces = faces[keep_tri]

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    mesh.triangles = o3d.utility.Vector3iVector(faces.astype(np.int32))
    mesh.remove_unreferenced_vertices()

    if len(mesh.vertices) > 0 and colors is not None:
        m_verts = np.asarray(mesh.vertices, dtype=np.float64)
        ck = min(4, n_pts)
        cd, ci = tree.query(m_verts, k=ck)
        if ck == 1:
            cd = cd[:, None]
            ci = ci[:, None]
        w_col = 1.0 / np.maximum(cd, 1e-6)
        w_col /= np.sum(w_col, axis=1, keepdims=True)
        v_colors = np.sum(colors[ci] * w_col[:, :, None], axis=1)
        mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(v_colors, 0.0, 1.0))

    mesh.compute_vertex_normals()
    del mc_normals
    peak_ram = max(peak_ram, emit_progress(progress_cb, "reconstruct_imls", 100.0))

    stats = {
        "algo": "imls",
        "grid_shape": shape.tolist(),
        "cell_size": round(cell_size, 6),
        "active_voxels": int(active_count),
        "k_neighbors": int(k),
        "irls_iters": int(irls_iters),
        "vertices": len(mesh.vertices),
        "triangles": len(mesh.triangles),
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": round(peak_ram, 2),
    }
    return mesh, stats
