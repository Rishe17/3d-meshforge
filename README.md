# 3d-meshforge

Headless, cross-platform **Spatial Digital Twin & QA Inspection Engine** converting raw point clouds (`.e57`, `.ply`, `.pcd`) into clean meshes, progressive LODs, segmented multi-node scenes, and alignment deviation heatmaps.

## Architecture

```mermaid
flowchart LR
    A["Input Point Cloud<br/>(.e57 / .ply / .pcd)"] --> B["Ingest<br/>(intensity->RGB fallback)"]
    B --> C["Preprocess<br/>(Adaptive Voxel + SOR + Normals)"]
    C --> D["Reconstruct<br/>(Multi-Radius BPA / Screened Poisson)"]
    C --> E["Out-of-Core Tiling<br/>(ProcessPoolExecutor <= 4)"]
    C --> F["Segment<br/>(RANSAC + DBSCAN)"]
    D --> G["Postprocess<br/>(Decimate + Taubin + Cleanup)"]
    E --> H["Progressive LODs<br/>(low / medium / high GLB)"]
    F --> I["Multi-Node Scene<br/>(segmented_scene.glb + segments.json)"]
    G --> J["Exports<br/>(.glb / .obj / .stl + report.json)"]
    A --> K["QA Compare<br/>(FPFH+RANSAC -> ICP -> Heatmap)"]
    K --> L["deviation_heatmap.glb<br/>+ qa_report.json"]
    H --> M["FastAPI + WebSocket<br/>& Three.js Viewer"]
    I --> M
    J --> M
    L --> M
```

## Features
- **Ingestion:** `.e57` (via `pye57`), `.ply`, and `.pcd` loading with automatic `viridis`/`turbo` intensity-to-RGB mapping when RGB colors are absent.
- **Core Pipeline:** Adaptive voxel downsampling (2M point budget), Statistical Outlier Removal (SOR), consistent normal orientation, Multi-Radius BPA (`[d, 2d, 4d]`), Screened Poisson (`depth=9`, bottom-5% density trim), quadric decimation, Taubin smoothing, `.glb`/`.obj`/`.stl` export, and `report.json`.
- **Out-of-Core Tiling (`--streaming`):** 3D spatial grid chunking (`overlap_ratio=0.05`) using bounded `ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1))` exporting `lod_low.glb`, `lod_medium.glb`, and `lod_high.glb`.
- **Semantic Segmentation (`--segment`):** Iterative RANSAC (`plane_*`) + DBSCAN (`object_*`) exported as a multi-node `trimesh.Scene` `.glb` and `segments.json`.
- **QA Deviation Inspection (`compare`):** FPFH + RANSAC global registration, Point-to-Plane ICP fine alignment, and vertex-color tolerance heatmap (Green `<= tol`, Yellow `<= 2*tol`, Red `> 2*tol`) with `qa_report.json`.
- **Web Digital Twin UI:** Zero-build Three.js ES module viewer with Convert tab, Scene Outliner, X/Y/Z cross-section clipping planes, 3D raycaster tape measure, progressive LOD swapping without camera reset, live WebSocket RAM/progress telemetry, and QA Compare tab.

## Quickstart

### Docker Compose (Recommended)
```bash
docker compose up --build
```
Open `http://localhost:8000` in your browser.

### Local Python (3.11+)
```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .\.venv\Scripts\Activate.ps1
pip install -e .
```

### Generate Synthetic Test Data
```bash
python tests/generate_sample.py --out outputs/sample
```

### CLI Usage
```bash
# Standard conversion (Screened Poisson + exports + report.json)
meshforge convert outputs/sample/sample_scene.ply --algo poisson --out outputs/convert

# Multi-Radius BPA with segmentation
meshforge convert outputs/sample/sample_scene.ply --algo bpa --segment --out outputs/segmented

# Out-of-core tiled streaming with progressive LODs
meshforge convert outputs/sample/sample_scene.ply --streaming --out outputs/tiled

# QA deviation comparison (10 mm tolerance)
meshforge compare outputs/sample/sample_scene.ply outputs/sample/sample_scene_modified.ply --tolerance-mm 10 --out outputs/qa

# Launch FastAPI server + Three.js viewer
meshforge serve --host 0.0.0.0 --port 8000
```

## API Endpoints
| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Health check |
| `POST` | `/api/jobs/convert` | Upload point cloud and queue conversion job |
| `POST` | `/api/jobs/compare` | Upload reference + target and queue QA comparison |
| `GET` | `/api/jobs/{job_id}` | Poll job status and download URLs |
| `GET` | `/api/jobs/{job_id}/files/{filename}` | Download generated `.glb`/`.obj`/`.stl`/`.json` |
| `WS` | `/api/ws/jobs/{job_id}` | Stream live `{stage, pct, ram_mb, status}` telemetry |

## Verification
```bash
python .agents/skills/meshforge-verify/scripts/verify.py
```
Runs the headless constraint check (no `draw_geometries`), `compileall`, and `pytest`.
