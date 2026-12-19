---
trigger: glob
glob: "src/meshforge/pipeline/**/*.py"
---

# 3D Pipeline Rules

- **Ingestion (`ingest.py`):** Support `.e57`, `.ply`, and `.pcd` using `pathlib.Path`. If RGB colors are absent and scalar intensity exists, map normalized intensity to RGB via `matplotlib` `viridis` or `turbo` colormap.
- **Preprocess (`preprocess.py`):** Adaptive voxel downsampling (default 2M point budget), Statistical Outlier Removal (SOR), and consistently oriented normal estimation.
- **Reconstruction (`reconstruct.py`):**
  - Multi-Radius BPA using radii `[d, 2d, 4d]` derived from nearest-neighbor spacing `d`.
  - Screened Poisson with `depth=9` and bottom-5% vertex density trimming.
- **Memory & Concurrency:** Release intermediate point clouds immediately (`del pcd`). For out-of-core tiling (`tiling.py`), use `ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1))` with `overlap_ratio=0.05` and export `lod_high.glb`, `lod_medium.glb`, `lod_low.glb`.
- **Segmentation (`segment.py`):** Iterative RANSAC (`plane_0`, `plane_1`, ...) + DBSCAN clustering (`object_0`, `object_1`, ...) exported as a multi-node `trimesh.Scene` `.glb` plus `segments.json`.
- **QA Compare (`compare.py`):** FPFH + RANSAC global registration -> Point-to-Plane ICP -> per-vertex distance -> vertex-color tolerance heatmap (Green `<= tol`, Yellow `<= 2*tol`, Red `> 2*tol`) -> `deviation_heatmap.glb` + `qa_report.json`.
- **Telemetry:** Accept optional `progress_cb(stage: str, pct: float, ram_mb: float)` and report RSS memory via `psutil`. Never call `open3d.visualization.draw_geometries`.
