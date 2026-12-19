"""FPFH + RANSAC + Point-to-Plane ICP QA comparison and tolerance heatmap export."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from .ingest import SUPPORTED_EXTENSIONS, load_point_cloud
from .postprocess import cleanup_mesh, export_mesh
from .preprocess import preprocess_point_cloud
from .reconstruct import reconstruct_mesh
from .telemetry import ProgressCallback, emit_progress

MESH_EXTENSIONS = {".glb", ".obj", ".stl", ".off"}

COLOR_GREEN = np.array([0.15, 0.82, 0.30], dtype=np.float64)
COLOR_YELLOW = np.array([0.96, 0.78, 0.12], dtype=np.float64)
COLOR_RED = np.array([0.90, 0.20, 0.18], dtype=np.float64)


def _load_geometry_as_pcd_and_mesh(
    path: Path,
    *,
    sample_points: int = 8000,
    voxel_size: Optional[float] = None,
    reconstruct_if_pcd: bool = False,
) -> tuple[o3d.geometry.PointCloud, Optional[o3d.geometry.TriangleMesh]]:
    ext = path.suffix.lower()
    if ext in MESH_EXTENSIONS:
        mesh = o3d.io.read_triangle_mesh(str(path))
        if len(mesh.vertices) == 0:
            raise ValueError(f"Loaded mesh is empty: {path}")
        mesh.compute_vertex_normals()
        pcd = mesh.sample_points_uniformly(number_of_points=max(sample_points, len(mesh.vertices)))
        return pcd, mesh

    if ext in SUPPORTED_EXTENSIONS:
        raw_pcd = load_point_cloud(path)
        pcd, stats = preprocess_point_cloud(raw_pcd, voxel_size=voxel_size)
        del raw_pcd
        mesh = None
        if reconstruct_if_pcd:
            mesh, _ = reconstruct_mesh(
                pcd,
                algo="poisson",
                depth=7,
                density_trim_quantile=0.05,
                base_spacing=stats["spacing"],
            )
            mesh = cleanup_mesh(mesh)
        return pcd, mesh

    raise ValueError(f"Unsupported QA input format '{ext}': {path}")


def _compute_fpfh(
    pcd: o3d.geometry.PointCloud,
    voxel_size: float,
) -> tuple[o3d.geometry.PointCloud, o3d.pipelines.registration.Feature]:
    down = pcd.voxel_down_sample(voxel_size)
    down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.5, max_nn=30)
    )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5.0, max_nn=100),
    )
    return down, fpfh


def _register_fpfh_ransac_icp(
    source_pcd: o3d.geometry.PointCloud,
    target_ref_pcd: o3d.geometry.PointCloud,
    *,
    feature_voxel: float,
) -> tuple[np.ndarray, float, float]:
    """Align source_pcd to target_ref_pcd using FPFH+RANSAC then Point-to-Plane ICP."""
    src_down, src_fpfh = _compute_fpfh(source_pcd, feature_voxel)
    ref_down, ref_fpfh = _compute_fpfh(target_ref_pcd, feature_voxel)

    dist_thresh = feature_voxel * 1.8
    ransac_result = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down,
        ref_down,
        src_fpfh,
        ref_fpfh,
        mutual_filter=True,
        max_correspondence_distance=dist_thresh,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_thresh),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(50_000, 0.999),
    )
    del src_down, ref_down, src_fpfh, ref_fpfh

    if not target_ref_pcd.has_normals():
        target_ref_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=feature_voxel * 2.5, max_nn=30)
        )
    if not source_pcd.has_normals():
        source_pcd.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=feature_voxel * 2.5, max_nn=30)
        )

    icp_dist = max(feature_voxel * 1.0, 0.04)
    icp_result = o3d.pipelines.registration.registration_icp(
        source_pcd,
        target_ref_pcd,
        icp_dist,
        ransac_result.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=60),
    )

    if icp_result.fitness >= ransac_result.fitness * 0.85:
        return (
            np.asarray(icp_result.transformation, dtype=np.float64),
            float(icp_result.fitness),
            float(icp_result.inlier_rmse),
        )
    return (
        np.asarray(ransac_result.transformation, dtype=np.float64),
        float(ransac_result.fitness),
        float(ransac_result.inlier_rmse),
    )


def _colorize_by_tolerance(distances_mm: np.ndarray, tolerance_mm: float) -> np.ndarray:
    """Assign Green (<=tol), Yellow (<=2*tol), Red (>2*tol) vertex colors."""
    colors = np.empty((len(distances_mm), 3), dtype=np.float64)
    green_mask = distances_mm <= tolerance_mm
    yellow_mask = (distances_mm > tolerance_mm) & (distances_mm <= 2.0 * tolerance_mm)
    red_mask = distances_mm > 2.0 * tolerance_mm
    colors[green_mask] = COLOR_GREEN
    colors[yellow_mask] = COLOR_YELLOW
    colors[red_mask] = COLOR_RED
    return colors


def compare_geometries(
    reference_path: Path | str,
    target_path: Path | str,
    output_dir: Path | str,
    *,
    tolerance_mm: float = 10.0,
    feature_voxel: Optional[float] = None,
    preprocess_voxel: Optional[float] = None,
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Align target to reference, colorize tolerance heatmap GLB, and write qa_report.json."""
    t0 = time.perf_counter()
    if tolerance_mm <= 0.0:
        raise ValueError("tolerance_mm must be positive.")

    ref_file = Path(reference_path)
    tgt_file = Path(target_path)
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peak_ram = emit_progress(progress_cb, "compare", 0.0)

    ref_pcd, ref_mesh = _load_geometry_as_pcd_and_mesh(
        ref_file,
        voxel_size=preprocess_voxel,
        reconstruct_if_pcd=False,
    )
    tgt_pcd, tgt_mesh = _load_geometry_as_pcd_and_mesh(
        tgt_file,
        voxel_size=preprocess_voxel,
        reconstruct_if_pcd=True,
    )
    peak_ram = max(peak_ram, emit_progress(progress_cb, "compare", 25.0))

    if feature_voxel is None or feature_voxel <= 0.0:
        bbox = ref_pcd.get_axis_aligned_bounding_box()
        diag = float(np.linalg.norm(bbox.get_extent()))
        feature_voxel = max(diag / 36.0, 0.03)

    transform, fitness, inlier_rmse = _register_fpfh_ransac_icp(
        tgt_pcd,
        ref_pcd,
        feature_voxel=feature_voxel,
    )
    peak_ram = max(peak_ram, emit_progress(progress_cb, "compare", 65.0))

    if tgt_mesh is None:
        tgt_mesh, _ = reconstruct_mesh(tgt_pcd, algo="poisson", depth=7)
        tgt_mesh = cleanup_mesh(tgt_mesh)

    tgt_mesh.transform(transform)
    tgt_vertices = np.asarray(tgt_mesh.vertices, dtype=np.float64)

    ref_points = (
        np.asarray(ref_mesh.sample_points_uniformly(max(20_000, len(tgt_vertices))).points)
        if ref_mesh is not None
        else np.asarray(ref_pcd.points, dtype=np.float64)
    )
    tree = cKDTree(ref_points)
    distances_m, _ = tree.query(tgt_vertices, k=1)
    distances_mm = distances_m * 1000.0

    rmse_mm = float(np.sqrt(np.mean(distances_mm ** 2)))
    max_dev_mm = float(np.max(distances_mm)) if distances_mm.size > 0 else 0.0
    mean_dev_mm = float(np.mean(distances_mm)) if distances_mm.size > 0 else 0.0
    pct_within = (
        float(np.mean(distances_mm <= tolerance_mm) * 100.0)
        if distances_mm.size > 0
        else 0.0
    )

    tgt_mesh.vertex_colors = o3d.utility.Vector3dVector(
        _colorize_by_tolerance(distances_mm, tolerance_mm)
    )
    heatmap_path = export_mesh(tgt_mesh, out_dir, stem="deviation_heatmap", formats=("glb",))["glb"]

    del ref_pcd, tgt_pcd, ref_mesh, tgt_mesh
    peak_ram = max(peak_ram, emit_progress(progress_cb, "compare", 95.0))

    qa_report: dict[str, Any] = {
        "reference_file": str(ref_file),
        "target_file": str(tgt_file),
        "tolerance_mm": round(float(tolerance_mm), 3),
        "rmse_mm": round(rmse_mm, 3),
        "mean_deviation_mm": round(mean_dev_mm, 3),
        "max_deviation_mm": round(max_dev_mm, 3),
        "pct_within_tolerance": round(pct_within, 2),
        "alignment_fitness": round(fitness, 4),
        "inlier_rmse_mm": round(inlier_rmse * 1000.0, 3),
        "vertex_count": int(len(tgt_vertices)),
        "transformation": np.round(transform, 6).tolist(),
        "heatmap_path": str(heatmap_path),
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": round(peak_ram, 2),
    }
    report_path = out_dir / "qa_report.json"
    report_path.write_text(json.dumps(qa_report, indent=2), encoding="utf-8")
    qa_report["report_path"] = str(report_path)

    emit_progress(progress_cb, "compare", 100.0)
    return qa_report
