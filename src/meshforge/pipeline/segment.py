"""RANSAC planar + DBSCAN object segmentation into a multi-node trimesh.Scene."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any, Optional

import matplotlib
import numpy as np
import open3d as o3d
import trimesh

from .postprocess import cleanup_mesh, open3d_to_trimesh
from .preprocess import estimate_spacing
from .reconstruct import reconstruct_mesh
from .telemetry import ProgressCallback, emit_progress


def _segment_color(index: int, seg_type: str) -> tuple[float, float, float]:
    cmap_name = "Pastel1" if seg_type == "plane" else "tab10"
    cmap = matplotlib.colormaps[cmap_name]
    rgba = cmap(index % cmap.N)
    return (float(rgba[0]), float(rgba[1]), float(rgba[2]))


def _mesh_for_segment(
    seg_pcd: o3d.geometry.PointCloud,
    *,
    seg_type: str,
    spacing: float,
) -> o3d.geometry.TriangleMesh:
    """Build a lightweight TriangleMesh for an extracted plane or object segment."""
    if len(seg_pcd.points) < 10:
        return o3d.geometry.TriangleMesh()

    if not seg_pcd.has_normals():
        seg_pcd.estimate_normals(
            search_param=o3d.geometry.KDTreeSearchParamHybrid(
                radius=max(spacing * 3.0, 1e-3),
                max_nn=25,
            )
        )

    mesh: o3d.geometry.TriangleMesh
    if seg_type == "plane":
        mesh, _ = reconstruct_mesh(
            seg_pcd,
            algo="bpa",
            base_spacing=spacing,
        )
        if len(mesh.triangles) < 4:
            mesh, _ = seg_pcd.compute_convex_hull()
    else:
        mesh, _ = reconstruct_mesh(
            seg_pcd,
            algo="poisson",
            depth=6,
            density_trim_quantile=0.05,
        )
        if len(mesh.triangles) < 8:
            mesh, _ = seg_pcd.compute_convex_hull()

    if len(mesh.triangles) > 0:
        mesh = cleanup_mesh(mesh)
    return mesh


def _compute_segment_metrics(
    seg_id: str,
    seg_type: str,
    seg_pcd: o3d.geometry.PointCloud,
    tm: trimesh.Trimesh,
    color_rgb: tuple[float, float, float],
) -> dict[str, Any]:
    bbox = seg_pcd.get_axis_aligned_bounding_box()
    extents = [round(float(v), 5) for v in bbox.get_extent()]
    center = [round(float(v), 5) for v in bbox.get_center()]
    surface_area = round(float(tm.area), 6) if len(tm.faces) > 0 else 0.0

    volume = 0.0
    if seg_type == "object" and len(tm.faces) >= 4:
        if tm.is_watertight:
            volume = abs(float(tm.volume))
        else:
            try:
                volume = abs(float(tm.convex_hull.volume))
            except Exception:
                volume = 0.0

    return {
        "id": seg_id,
        "type": seg_type,
        "point_count": len(seg_pcd.points),
        "dimensions": extents,
        "centroid": center,
        "surface_area": surface_area,
        "volume": round(volume, 6),
        "triangle_count": len(tm.faces),
        "color": [round(c, 4) for c in color_rgb],
    }


def segment_point_cloud(
    pcd: o3d.geometry.PointCloud,
    output_dir: Path | str,
    *,
    plane_distance_threshold: Optional[float] = None,
    min_plane_points: int = 400,
    max_planes: int = 4,
    dbscan_eps: Optional[float] = None,
    dbscan_min_points: int = 30,
    min_cluster_points: int = 80,
    glb_name: str = "segmented_scene.glb",
    progress_cb: Optional[ProgressCallback] = None,
) -> dict[str, Any]:
    """Segment a point cloud via iterative RANSAC + DBSCAN into a multi-node GLB scene."""
    t0 = time.perf_counter()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    peak_ram = emit_progress(progress_cb, "segment", 0.0)

    spacing = estimate_spacing(pcd)
    plane_thresh = (
        float(plane_distance_threshold)
        if plane_distance_threshold is not None
        else max(spacing * 1.6, 0.015)
    )
    eps = float(dbscan_eps) if dbscan_eps is not None else max(spacing * 4.5, 0.06)

    remaining = o3d.geometry.PointCloud(pcd)
    scene = trimesh.Scene()
    segments_meta: list[dict[str, Any]] = []

    plane_idx = 0
    while plane_idx < max_planes and len(remaining.points) >= min_plane_points:
        _, inliers = remaining.segment_plane(
            distance_threshold=plane_thresh,
            ransac_n=3,
            num_iterations=600,
        )
        if len(inliers) < min_plane_points:
            break

        plane_pcd = remaining.select_by_index(inliers)
        next_remaining = remaining.select_by_index(inliers, invert=True)
        del remaining
        remaining = next_remaining

        seg_id = f"plane_{plane_idx}"
        color_rgb = _segment_color(plane_idx, "plane")
        plane_mesh = _mesh_for_segment(plane_pcd, seg_type="plane", spacing=spacing)
        if len(plane_mesh.triangles) > 0:
            plane_mesh.paint_uniform_color(color_rgb)
            tm = open3d_to_trimesh(plane_mesh)
            scene.add_geometry(tm, node_name=seg_id, geom_name=seg_id)
            segments_meta.append(
                _compute_segment_metrics(seg_id, "plane", plane_pcd, tm, color_rgb)
            )
        del plane_mesh
        del plane_pcd
        plane_idx += 1

    peak_ram = max(peak_ram, emit_progress(progress_cb, "segment", 50.0))

    if len(remaining.points) >= dbscan_min_points:
        labels = np.asarray(
            remaining.cluster_dbscan(eps=eps, min_points=dbscan_min_points),
            dtype=np.int64,
        )
        unique_labels = [int(lbl) for lbl in np.unique(labels) if lbl >= 0]
        obj_idx = 0
        for lbl in unique_labels:
            cluster_indices = np.where(labels == lbl)[0].tolist()
            if len(cluster_indices) < min_cluster_points:
                continue

            obj_pcd = remaining.select_by_index(cluster_indices)
            seg_id = f"object_{obj_idx}"
            color_rgb = _segment_color(obj_idx, "object")
            obj_mesh = _mesh_for_segment(obj_pcd, seg_type="object", spacing=spacing)
            if len(obj_mesh.triangles) > 0:
                if not obj_mesh.has_vertex_colors():
                    obj_mesh.paint_uniform_color(color_rgb)
                elif obj_pcd.has_colors():
                    mean_col = np.asarray(obj_pcd.colors, dtype=np.float64).mean(axis=0)
                    obj_mesh.paint_uniform_color(np.clip(mean_col, 0.0, 1.0))
                    color_rgb = (float(mean_col[0]), float(mean_col[1]), float(mean_col[2]))
                tm = open3d_to_trimesh(obj_mesh)
                scene.add_geometry(tm, node_name=seg_id, geom_name=seg_id)
                segments_meta.append(
                    _compute_segment_metrics(seg_id, "object", obj_pcd, tm, color_rgb)
                )
                obj_idx += 1
            del obj_mesh
            del obj_pcd

    del remaining
    peak_ram = max(peak_ram, emit_progress(progress_cb, "segment", 85.0))

    glb_path = out_dir / glb_name
    scene.export(file_obj=str(glb_path), file_type="glb")

    segments_path = out_dir / "segments.json"
    summary = {
        "glb_path": str(glb_path),
        "plane_count": sum(1 for s in segments_meta if s["type"] == "plane"),
        "object_count": sum(1 for s in segments_meta if s["type"] == "object"),
        "segments": segments_meta,
        "duration_s": round(time.perf_counter() - t0, 4),
        "peak_ram_mb": round(peak_ram, 2),
    }
    segments_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    summary["segments_path"] = str(segments_path)

    emit_progress(progress_cb, "segment", 100.0)
    return summary
