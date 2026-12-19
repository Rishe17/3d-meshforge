"""Generate synthetic point cloud fixtures for 3d-meshforge testing."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import open3d as o3d


def _sample_floor(rng: np.random.Generator, count: int = 3500) -> tuple[np.ndarray, np.ndarray]:
    xs = rng.uniform(-1.5, 1.5, size=count)
    ys = rng.uniform(-1.5, 1.5, size=count)
    zs = np.zeros(count, dtype=np.float64) + rng.normal(0.0, 0.001, size=count)
    pts = np.column_stack((xs, ys, zs))
    colors = np.tile(np.array([[0.58, 0.60, 0.63]]), (count, 1))
    return pts, colors


def _sample_box(
    center: tuple[float, float, float],
    size: tuple[float, float, float],
    color: tuple[float, float, float],
    n_points: int = 1800,
) -> tuple[np.ndarray, np.ndarray]:
    mesh = o3d.geometry.TriangleMesh.create_box(width=size[0], height=size[1], depth=size[2])
    mesh.translate(
        (
            center[0] - size[0] / 2.0,
            center[1] - size[1] / 2.0,
            center[2],
        )
    )
    pcd = mesh.sample_points_uniformly(number_of_points=n_points)
    pts = np.asarray(pcd.points, dtype=np.float64)
    colors = np.tile(np.array([color], dtype=np.float64), (len(pts), 1))
    return pts, colors


def _sample_cylinder(
    center: tuple[float, float, float],
    radius: float,
    height: float,
    color: tuple[float, float, float],
    n_points: int = 1800,
) -> tuple[np.ndarray, np.ndarray]:
    mesh = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=height, resolution=24)
    mesh.translate((center[0], center[1], center[2] + height / 2.0))
    pcd = mesh.sample_points_uniformly(number_of_points=n_points)
    pts = np.asarray(pcd.points, dtype=np.float64)
    colors = np.tile(np.array([color], dtype=np.float64), (len(pts), 1))
    return pts, colors


def _build_base_scene(seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    floor_pts, floor_col = _sample_floor(rng)
    box_pts, box_col = _sample_box(
        center=(-0.55, -0.25, 0.0),
        size=(0.45, 0.45, 0.50),
        color=(0.86, 0.28, 0.22),
    )
    cyl_pts, cyl_col = _sample_cylinder(
        center=(0.60, 0.30, 0.0),
        radius=0.24,
        height=0.65,
        color=(0.20, 0.55, 0.88),
    )
    pts = np.vstack((floor_pts, box_pts, cyl_pts))
    colors = np.vstack((floor_col, box_col, cyl_col))
    return pts, colors


def _apply_rotation_and_dent(
    points: np.ndarray,
    *,
    angle_deg: float = 3.5,
    dent_center: tuple[float, float, float] = (-0.55, -0.25, 0.50),
    dent_radius: float = 0.22,
    dent_depth: float = 0.08,
    translation: tuple[float, float, float] = (0.04, -0.02, 0.01),
) -> np.ndarray:
    pts = points.copy()
    center = np.array(dent_center, dtype=np.float64)
    dists = np.linalg.norm(pts - center, axis=1)
    mask = dists < dent_radius
    if np.any(mask):
        falloff = np.cos((dists[mask] / dent_radius) * (np.pi / 2.0)) ** 2
        pts[mask, 2] -= dent_depth * falloff

    theta = np.deg2rad(angle_deg)
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    return (pts @ rot.T) + np.array(translation, dtype=np.float64)


def generate_samples(output_dir: Path | str, seed: int = 42) -> tuple[Path, Path]:
    """Write sample_scene.ply and sample_scene_modified.ply into output_dir."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pts, colors = _build_base_scene(seed=seed)

    ref_pcd = o3d.geometry.PointCloud()
    ref_pcd.points = o3d.utility.Vector3dVector(pts)
    ref_pcd.colors = o3d.utility.Vector3dVector(colors)
    ref_path = out_dir / "sample_scene.ply"
    o3d.io.write_point_cloud(str(ref_path), ref_pcd, write_ascii=False)

    mod_pts = _apply_rotation_and_dent(pts)
    mod_pcd = o3d.geometry.PointCloud()
    mod_pcd.points = o3d.utility.Vector3dVector(mod_pts)
    mod_pcd.colors = o3d.utility.Vector3dVector(colors)
    mod_path = out_dir / "sample_scene_modified.ply"
    o3d.io.write_point_cloud(str(mod_path), mod_pcd, write_ascii=False)

    return ref_path, mod_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic 3D test point clouds.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path(__file__).resolve().parent / "fixtures",
        help="Output directory for sample_scene.ply and sample_scene_modified.ply",
    )
    args = parser.parse_args()
    ref_path, mod_path = generate_samples(args.out)
    print(f"Generated: {ref_path} and {mod_path}")


if __name__ == "__main__":
    main()
