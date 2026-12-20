"""Core 3D point-cloud processing pipeline and Tier-3 modules."""

from .compare import compare_geometries
from .imls import reconstruct_imls
from .ingest import intensity_to_rgb, load_point_cloud
from .postprocess import (
    cleanup_mesh,
    decimate_and_smooth,
    export_mesh,
    open3d_to_trimesh,
    run_conversion_pipeline,
    write_report,
)
from .preprocess import adaptive_downsample, estimate_spacing, preprocess_point_cloud
from .reconstruct import reconstruct_bpa, reconstruct_mesh, reconstruct_poisson
from .segment import segment_point_cloud
from .surfels import export_surfels
from .tiling import build_spatial_tiles, run_tiled_streaming

__all__ = [
    "adaptive_downsample",
    "build_spatial_tiles",
    "cleanup_mesh",
    "compare_geometries",
    "decimate_and_smooth",
    "estimate_spacing",
    "export_mesh",
    "export_surfels",
    "intensity_to_rgb",
    "load_point_cloud",
    "open3d_to_trimesh",
    "preprocess_point_cloud",
    "reconstruct_bpa",
    "reconstruct_imls",
    "reconstruct_mesh",
    "reconstruct_poisson",
    "run_conversion_pipeline",
    "run_tiled_streaming",
    "segment_point_cloud",
    "write_report",
]
