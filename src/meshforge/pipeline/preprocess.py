"""Adaptive voxel downsampling, SOR denoising, and normal estimation."""

from __future__ import annotations

import time
from typing import Any, Optional

import numpy as np
import open3d as o3d

from .telemetry import ProgressCallback, emit_progress


def estimate_spacing(pcd: o3d.geometry.PointCloud, sample_size: int = 10_000) -> float:
    """Estimate typical nearest-neighbor spacing d in the point cloud."""
    n_points = len(pcd.points)
    if n_points < 2:
        return 0.01

    if n_points > sample_size:
        rng = np.random.default_rng(42)
        indices = rng.choice(n_points, size=sample_size, replace=False)
        sub = pcd.select_by_index(indices.tolist())
        dists = np.asarray(sub.compute_nearest_neighbor_distance(), dtype=np.float64)
        del sub
    else:
        dists = np.asarray(pcd.compute_nearest_neighbor_distance(), dtype=np.float64)

    finite = dists[np.isfinite(dists) & (dists > 0.0)]
    if finite.size == 0:
        return 0.01
    return float(np.median(finite))


def _initial_voxel_estimate(pcd: o3d.geometry.PointCloud, target_points: int) -> float:
    """Estimate a starting voxel size from bounding-box surface area proxy."""
    bbox = pcd.get_axis_aligned_bounding_box()
    extents = np.maximum(np.asarray(bbox.get_extent(), dtype=np.float64), 1e-6)
    area_proxy = 2.0 * (
        extents[0] * extents[1] + extents[1] * extents[2] + extents[2] * extents[0]
    ) / 3.0
    if area_proxy <= 1e-12:
        return 0.01
    return float(np.sqrt(area_proxy / max(target_points, 1)))


def adaptive_downsample(
    pcd: o3d.geometry.PointCloud,
    *,
    voxel_size: Optional[float] = None,
    target_points: int = 2_000_000,
) -> tuple[o3d.geometry.PointCloud, float]:
    """Downsample using an explicit voxel size or adaptively to fit target_points."""
    if voxel_size is not None and voxel_size > 0.0:
        return pcd.voxel_down_sample(voxel_size=float(voxel_size)), float(voxel_size)

    if len(pcd.points) <= target_points:
        return pcd, 0.0

    current_voxel = _initial_voxel_estimate(pcd, target_points)
    down = pcd.voxel_down_sample(voxel_size=current_voxel)
    for _ in range(6):
        n_down = len(down.points)
        if n_down == 0 or n_down <= target_points:
            break
        scale = float(np.sqrt(n_down / target_points)) * 1.05
        current_voxel *= max(scale, 1.05)
        del down
        down = pcd.voxel_down_sample(voxel_size=current_voxel)
    return down, current_voxel


def preprocess_point_cloud(
    pcd: o3d.geometry.PointCloud,
    *,
    voxel_size: Optional[float] = None,
    target_points: int = 2_000_000,
    sor_neighbors: int = 20,
    sor_std_ratio: float = 2.0,
    normal_k: int = 30,
    progress_cb: Optional[ProgressCallback] = None,
) -> tuple[o3d.geometry.PointCloud, dict[str, Any]]:
    """Run adaptive voxel downsampling, SOR denoising, and oriented normal estimation."""
    t0 = time.perf_counter()
    input_points = len(pcd.points)
    ram_mb = emit_progress(progress_cb, "preprocess", 0.0)
    peak_ram = ram_mb

    down_pcd, voxel_used = adaptive_downsample(
        pcd,
        voxel_size=voxel_size,
        target_points=target_points,
    )
    down_points = len(down_pcd.points)
    peak_ram = max(peak_ram, emit_progress(progress_cb, "preprocess", 35.0))

    if down_points > max(sor_neighbors, 5):
        clean_pcd, _ = down_pcd.remove_statistical_outlier(
            nb_neighbors=sor_neighbors,
            std_ratio=sor_std_ratio,
        )
        if len(clean_pcd.points) == 0:
            clean_pcd = down_pcd
    else:
        clean_pcd = down_pcd

    if clean_pcd is not down_pcd and down_pcd is not pcd:
        del down_pcd

    clean_points = len(clean_pcd.points)
    peak_ram = max(peak_ram, emit_progress(progress_cb, "preprocess", 65.0))

    spacing = estimate_spacing(clean_pcd)
    search_radius = max(spacing * 3.0, 1e-3)
    max_nn = min(normal_k, max(clean_points - 1, 3))
    clean_pcd.estimate_normals(
        search_param=o3d.geometry.KDTreeSearchParamHybrid(
            radius=search_radius,
            max_nn=max_nn,
        )
    )

    if clean_points >= 10:
        if clean_points <= 50_000:
            try:
                clean_pcd.orient_normals_consistent_tangent_plane(min(15, clean_points - 1))
            except RuntimeError:
                clean_pcd.orient_normals_to_align_with_direction(
                    np.array([0.0, 0.0, 1.0], dtype=np.float64)
                )
        else:
            clean_pcd.orient_normals_to_align_with_direction(
                np.array([0.0, 0.0, 1.0], dtype=np.float64)
            )

    peak_ram = max(peak_ram, emit_progress(progress_cb, "preprocess", 100.0))
    stats = {
        "input_points": input_points,
        "downsampled_points": down_points,
        "clean_points": clean_points,
        "voxel_size_used": round(voxel_used, 6),
        "spacing": round(spacing, 6),
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": peak_ram,
    }
    return clean_pcd, stats
