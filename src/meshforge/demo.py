"""High-detail synthetic industrial scene generator for instant live demos."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import open3d as o3d


def _sample_mesh(
    mesh: o3d.geometry.TriangleMesh,
    color: tuple[float, float, float],
    n_points: int,
    *,
    noise: float = 0.0012,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    pcd = mesh.sample_points_uniformly(number_of_points=n_points)
    pts = np.asarray(pcd.points, dtype=np.float64)
    if noise > 0.0:
        pts = pts + rng.normal(0.0, noise, size=pts.shape)
    col = np.tile(np.array([color], dtype=np.float64), (len(pts), 1))
    col = np.clip(col + rng.normal(0.0, 0.015, size=col.shape), 0.0, 1.0)
    return pts, col


def build_demo_scene_ply(output_path: Path, seed: int = 7) -> Path:
    """Create a rich sharp-edged industrial scan fixture (.ply) for live inspection."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)

    parts_pts: list[np.ndarray] = []
    parts_col: list[np.ndarray] = []

    # 1. Ground slab with subtle architectural grid color bands
    fx = rng.uniform(-1.8, 1.8, size=7000)
    fy = rng.uniform(-1.6, 1.6, size=7000)
    fz = rng.normal(0.0, 0.001, size=7000)
    floor_pts = np.column_stack((fx, fy, fz))
    grid_line = ((np.abs(np.mod(fx + 0.02, 0.6)) < 0.03) | (np.abs(np.mod(fy + 0.02, 0.6)) < 0.03))
    floor_col = np.where(
        grid_line[:, None],
        np.array([[0.32, 0.37, 0.44]]),
        np.array([[0.48, 0.52, 0.58]]),
    )
    parts_pts.append(floor_pts)
    parts_col.append(floor_col)

    # 2. Stepped equipment plinth + crimson turbine housing box
    plinth = o3d.geometry.TriangleMesh.create_box(0.86, 0.66, 0.14)
    plinth.translate((-1.15, -0.58, 0.0))
    p, c = _sample_mesh(plinth, (0.28, 0.33, 0.40), 2200, rng=rng)
    parts_pts.append(p)
    parts_col.append(c)

    housing = o3d.geometry.TriangleMesh.create_box(0.62, 0.46, 0.58)
    housing.translate((-1.03, -0.48, 0.14))
    h_pts, h_col = _sample_mesh(housing, (0.86, 0.30, 0.24), 3800, rng=rng)
    parts_pts.append(h_pts)
    parts_col.append(h_col)

    # Top hatch frame for crisp step detail
    hatch = o3d.geometry.TriangleMesh.create_box(0.38, 0.28, 0.08)
    hatch.translate((-0.91, -0.39, 0.72))
    p, c = _sample_mesh(hatch, (0.95, 0.68, 0.18), 1100, rng=rng)
    parts_pts.append(p)
    parts_col.append(c)

    # 3. Flanged pressure tank + cooling fins (sharp concentric rims)
    tank = o3d.geometry.TriangleMesh.create_cylinder(radius=0.30, height=0.92, resolution=40)
    tank.translate((0.68, 0.22, 0.46))
    p, c = _sample_mesh(tank, (0.18, 0.60, 0.88), 4600, rng=rng)
    parts_pts.append(p)
    parts_col.append(c)

    for z_fin in (0.12, 0.38, 0.64, 0.88):
        flange = o3d.geometry.TriangleMesh.create_cylinder(radius=0.37, height=0.055, resolution=40)
        flange.translate((0.68, 0.22, z_fin))
        p, c = _sample_mesh(flange, (0.76, 0.82, 0.89), 1100, rng=rng)
        parts_pts.append(p)
        parts_col.append(c)

    # 4. Control pedestal tower with bevel cap
    ped = o3d.geometry.TriangleMesh.create_box(0.36, 0.36, 1.05)
    ped.translate((0.02, -0.95, 0.0))
    p, c = _sample_mesh(ped, (0.20, 0.76, 0.56), 2600, rng=rng)
    parts_pts.append(p)
    parts_col.append(c)

    cap = o3d.geometry.TriangleMesh.create_cylinder(radius=0.14, height=0.16, resolution=28)
    cap.translate((0.20, -0.77, 1.13))
    p, c = _sample_mesh(cap, (0.94, 0.84, 0.26), 900, rng=rng)
    parts_pts.append(p)
    parts_col.append(c)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack(parts_pts))
    pcd.colors = o3d.utility.Vector3dVector(np.vstack(parts_col))
    o3d.io.write_point_cloud(str(output_path), pcd, write_ascii=False)
    return output_path
