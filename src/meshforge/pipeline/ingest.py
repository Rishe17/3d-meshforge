"""Point cloud ingestion for .e57, .ply, and .pcd with intensity-to-RGB fallback."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import matplotlib
import numpy as np
import open3d as o3d

from .telemetry import ProgressCallback, emit_progress

SUPPORTED_EXTENSIONS = {".e57", ".ply", ".pcd"}
VALID_COLORMAPS = {"viridis", "turbo"}


def intensity_to_rgb(intensity: np.ndarray, colormap: str = "viridis") -> np.ndarray:
    """Map a 1D scalar intensity array to RGB colors in [0, 1]."""
    if colormap not in VALID_COLORMAPS:
        raise ValueError(f"Unsupported colormap '{colormap}'. Choose from {sorted(VALID_COLORMAPS)}.")
    values = np.asarray(intensity, dtype=np.float64).reshape(-1)
    if values.size == 0:
        return np.empty((0, 3), dtype=np.float64)

    finite_mask = np.isfinite(values)
    if not np.any(finite_mask):
        return np.full((values.size, 3), 0.5, dtype=np.float64)

    vmin = float(np.min(values[finite_mask]))
    vmax = float(np.max(values[finite_mask]))
    if vmax - vmin <= 1e-12:
        norm = np.full(values.size, 0.5, dtype=np.float64)
    else:
        norm = np.clip((values - vmin) / (vmax - vmin), 0.0, 1.0)
        norm = np.where(finite_mask, norm, 0.0)

    cmap = matplotlib.colormaps[colormap]
    return np.asarray(cmap(norm)[:, :3], dtype=np.float64)


def _extract_ply_intensity(path: Path) -> Optional[np.ndarray]:
    """Read scalar intensity from an ASCII or little-endian binary PLY if present."""
    with path.open("rb") as fh:
        fmt: Optional[str] = None
        vertex_count = 0
        in_vertex = False
        props: list[tuple[str, str]] = []
        while True:
            raw_line = fh.readline()
            if not raw_line:
                return None
            line = raw_line.decode("ascii", errors="ignore").strip()
            if line == "end_header":
                break
            tokens = line.split()
            if not tokens:
                continue
            if tokens[0] == "format" and len(tokens) >= 2:
                fmt = tokens[1]
            elif tokens[0] == "element" and len(tokens) >= 3:
                in_vertex = tokens[1] == "vertex"
                if in_vertex:
                    vertex_count = int(tokens[2])
            elif tokens[0] == "property" and in_vertex:
                if tokens[1] == "list":
                    return None
                props.append((tokens[1], tokens[2]))

        if vertex_count <= 0:
            return None

        intensity_names = {"intensity", "scalar_intensity", "reflectance"}
        idx = next(
            (i for i, (_, name) in enumerate(props) if name.lower() in intensity_names),
            None,
        )
        if idx is None:
            return None

        if fmt == "ascii":
            values = np.empty(vertex_count, dtype=np.float64)
            for row_i in range(vertex_count):
                parts = fh.readline().decode("ascii", errors="ignore").split()
                if len(parts) <= idx:
                    return None
                values[row_i] = float(parts[idx])
            return values

        if fmt == "binary_little_endian":
            ply_dtypes = {
                "char": "<i1",
                "int8": "<i1",
                "uchar": "<u1",
                "uint8": "<u1",
                "short": "<i2",
                "int16": "<i2",
                "ushort": "<u2",
                "uint16": "<u2",
                "int": "<i4",
                "int32": "<i4",
                "uint": "<u4",
                "uint32": "<u4",
                "float": "<f4",
                "float32": "<f4",
                "double": "<f8",
                "float64": "<f8",
            }
            dt_fields = []
            for ptype, pname in props:
                if ptype not in ply_dtypes:
                    return None
                dt_fields.append((pname, ply_dtypes[ptype]))
            struct_dt = np.dtype(dt_fields)
            data = np.fromfile(fh, dtype=struct_dt, count=vertex_count)
            if data.size != vertex_count:
                return None
            return np.asarray(data[props[idx][1]], dtype=np.float64)

    return None


def _extract_pcd_intensity(path: Path) -> Optional[np.ndarray]:
    """Read scalar intensity from an ASCII PCD file if present."""
    with path.open("rb") as fh:
        fields: list[str] = []
        points = 0
        data_mode = ""
        while True:
            raw_line = fh.readline()
            if not raw_line:
                return None
            line = raw_line.decode("ascii", errors="ignore").strip()
            if not line or line.startswith("#"):
                continue
            tokens = line.split()
            key = tokens[0].upper()
            if key == "FIELDS":
                fields = [t.lower() for t in tokens[1:]]
            elif key == "POINTS" and len(tokens) >= 2:
                points = int(tokens[1])
            elif key == "DATA" and len(tokens) >= 2:
                data_mode = tokens[1].lower()
                break

        if points <= 0 or data_mode != "ascii":
            return None
        intensity_names = {"intensity", "scalar_intensity", "reflectance"}
        idx = next((i for i, name in enumerate(fields) if name in intensity_names), None)
        if idx is None:
            return None

        values = np.empty(points, dtype=np.float64)
        for row_i in range(points):
            parts = fh.readline().decode("ascii", errors="ignore").split()
            if len(parts) <= idx:
                return None
            values[row_i] = float(parts[idx])
        return values


def _load_e57(path: Path, colormap: str) -> o3d.geometry.PointCloud:
    """Load all scans from an E57 file using pye57."""
    import pye57

    e57 = pye57.E57(str(path))
    try:
        all_xyz: list[np.ndarray] = []
        all_rgb: list[np.ndarray] = []
        all_intensity: list[np.ndarray] = []
        has_all_rgb = True
        has_any_intensity = False

        for scan_idx in range(e57.scan_count):
            data = e57.read_scan(
                scan_idx,
                intensity=True,
                colors=True,
                ignore_missing_fields=True,
                transform=True,
            )
            xyz = np.column_stack((data["cartesianX"], data["cartesianY"], data["cartesianZ"]))
            all_xyz.append(xyz.astype(np.float64, copy=False))

            if {"colorRed", "colorGreen", "colorBlue"}.issubset(data.keys()):
                rgb = np.column_stack(
                    (data["colorRed"], data["colorGreen"], data["colorBlue"])
                ).astype(np.float64, copy=False)
                if rgb.size > 0 and float(np.max(rgb)) > 1.0:
                    rgb = np.clip(rgb / 255.0, 0.0, 1.0)
                all_rgb.append(rgb)
            else:
                has_all_rgb = False

            if "intensity" in data:
                has_any_intensity = True
                all_intensity.append(np.asarray(data["intensity"], dtype=np.float64))
            else:
                all_intensity.append(np.full(len(xyz), np.nan, dtype=np.float64))
    finally:
        e57.close()

    if not all_xyz:
        raise ValueError(f"E57 file contains no scans: {path}")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.vstack(all_xyz))

    if has_all_rgb and all_rgb:
        pcd.colors = o3d.utility.Vector3dVector(np.vstack(all_rgb))
    elif has_any_intensity and all_intensity:
        intensities = np.concatenate(all_intensity)
        pcd.colors = o3d.utility.Vector3dVector(intensity_to_rgb(intensities, colormap=colormap))

    return pcd


def load_point_cloud(
    path: Path | str,
    *,
    colormap: str = "viridis",
    progress_cb: Optional[ProgressCallback] = None,
) -> o3d.geometry.PointCloud:
    """Load a .e57, .ply, or .pcd point cloud with intensity-to-RGB fallback."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"Point cloud file not found: {file_path}")

    ext = file_path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported format '{ext}'. Supported: {sorted(SUPPORTED_EXTENSIONS)}"
        )

    emit_progress(progress_cb, "ingest", 0.0)

    if ext == ".e57":
        pcd = _load_e57(file_path, colormap=colormap)
    else:
        pcd = o3d.io.read_point_cloud(str(file_path))
        if not pcd.has_colors():
            intensity = (
                _extract_ply_intensity(file_path)
                if ext == ".ply"
                else _extract_pcd_intensity(file_path)
            )
            if intensity is not None and intensity.size == len(pcd.points):
                pcd.colors = o3d.utility.Vector3dVector(
                    intensity_to_rgb(intensity, colormap=colormap)
                )

    if len(pcd.points) == 0:
        raise ValueError(f"Loaded point cloud is empty: {file_path}")

    emit_progress(progress_cb, "ingest", 100.0)
    return pcd
