<div align="center">

# 3d-meshforge

A headless, cross-platform spatial digital twin and QA inspection pipeline engineered for industrial LiDAR and laser-scan point clouds. Seamlessly pairs **Edge-Aware RIMLS meshes** with **lossless 2-pass EDL oriented surfels**.

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![Mesh Path](https://img.shields.io/badge/Mesh%20Path-RIMLS%20%2B%20Marching%20Cubes-E65100?logo=scipy&logoColor=white)
![Detail Path](https://img.shields.io/badge/Detail%20Path-40B%20EDL%20Surfels-C62828?logo=webgl&logoColor=white)
![Scan Ingest](https://img.shields.io/badge/Ingest-E57%20%C2%B7%20PLY%20%C2%B7%20PCD-F59E0B?logo=numpy&logoColor=white)
![API](https://img.shields.io/badge/API-FastAPI%20%2B%20WebSocket-009688?logo=fastapi&logoColor=white)
![Viewer](https://img.shields.io/badge/Viewer-Three.js%20ESM%20%2B%20GLSL-049EF4?logo=threedotjs&logoColor=white)
![Deploy](https://img.shields.io/badge/Deploy-Docker%20Multi--Stage-2496ED?logo=docker&logoColor=white)

</div>

---

## Why `3d-meshforge`?

Classic point-cloud-to-mesh pipelines force an ugly compromise:
- **Ball Pivoting (BPA)** drops triangles and leaves holes wherever scan density varies.
- **Screened Poisson** balloons over open boundaries and rounds off sharp 90° architectural & mechanical edges.
- **Open3D desktop viewers** (`draw_geometries`) crash in headless Linux/Docker environments.

`3d-meshforge` solves this with a **dual-representation architecture**:
1. **Sharp Mesh Export (`imls.py`):** Narrow-band **Robust Implicit Moving Least Squares (RIMLS)** signed distance field with normal-aware IRLS weighting + Lewiner Marching Cubes (`scikit-image`) + centroid distance trimming + IDW color transfer. *(Legacy `bpa` and `poisson` remain selectable.)*
2. **Lossless Inspection (`surfels.py` + `frontend/index.html`):** Packs every raw point into a **40-byte interleaved `float32` binary** (`surfels.bin`) rendered in WebGL via a **2-pass GLSL Eye-Dome Lighting (EDL)** shader with a `DepthTexture` render target — keeping 100% of raw LiDAR detail at 60 FPS with live X/Y/Z clipping.

---

## System Architecture

```mermaid
flowchart TB
    subgraph Clients["Clients & Entry Points"]
        UI["Three.js WebGL Studio<br/>(frontend/index.html — Zero npm)"]
        CLI["Typer CLI + Rich<br/>(src/meshforge/cli.py)"]
        DROP["Drag-and-Drop / REST Upload<br/>(.e57 / .ply / .pcd)"]
    end

    subgraph Control["Orchestration Layer"]
        API["FastAPI Server (api/app.py)<br/>REST + Static UI + File Guard"]
        JM["JobManager (api/jobs.py)<br/>Background Thread -> asyncio.Queue"]
        TEL["Telemetry (pipeline/telemetry.py)<br/>psutil RSS MB + Stage %"]
    end

    subgraph Core["Headless 3D Pipeline (src/meshforge/pipeline/)"]
        ING["ingest.py<br/>PyE57 multi-scan / Open3D<br/>ASCII & Binary Intensity -> RGB"]
        PRE["preprocess.py<br/>Adaptive Voxel (2M budget)<br/>SOR Denoising + Normals"]
        SUR["surfels.py<br/>40B/pt float32 pack<br/>surfels.bin + meta.json"]
        REC["reconstruct.py"]
        IMLS["imls.py (Default)<br/>Narrow-Band RIMLS +<br/>Marching Cubes + IDW Color"]
        LEG["Legacy: Multi-Radius BPA<br/>[d, 2d, 4d] / Poisson (depth=9)"]
        POST["postprocess.py<br/>Quadric Decimate + Taubin Smooth<br/>Cleanup + glTF/OBJ/STL + report.json"]
        TILE["tiling.py (--streaming)<br/>Spatial Grid (5% overlap)<br/>ProcessPoolExecutor (<=4)"]
        SEG["segment.py (--segment)<br/>Iterative RANSAC + DBSCAN<br/>Multi-Node trimesh.Scene"]
        CMP["compare.py (QA)<br/>FPFH + RANSAC -> Point-to-Plane ICP<br/>cKDTree Deviation Heatmap"]
    end

    subgraph Artifacts["Generated Artifacts"]
        A1["mesh.glb / .obj / .stl<br/>report.json"]
        A2["surfels.bin<br/>surfels_meta.json"]
        A3["lod_low / medium / high.glb"]
        A4["segmented_scene.glb<br/>segments.json"]
        A5["deviation_heatmap.glb<br/>qa_report.json"]
    end

    UI <-->|WS /api/ws/jobs/id| JM
    DROP --> API
    API --> JM
    CLI --> ING
    JM --> ING
    ING --> PRE
    PRE --> SUR --> A2
    PRE --> REC
    REC --> IMLS --> POST --> A1
    REC --> LEG --> POST
    PRE --> TILE --> A3
    PRE --> SEG --> A4
    ING --> CMP --> A5
    TEL -.->|stage, pct, ram_mb| JM
    TEL -.-> CLI
    A1 & A2 & A3 & A4 & A5 -->|Streamed / Downloaded| UI
```

### Key Architectural Flow

1. **Ingestion (`ingest.py`):** Loads multi-scan `.e57` files via `pye57` (applying scan poses), `.ply`, and `.pcd`. Because Open3D silently drops custom scalar reflectance fields on PLY/PCD files, lightweight ASCII & little-endian binary struct parsers extract `intensity`/`reflectance` and map it via `viridis` or `turbo`.
2. **Preprocessing (`preprocess.py`):** Estimates initial voxel size using a **2D surface-area proxy** (accurate for rooms/structures rather than volumetric boxes) to fit a 2M-point budget, denoises with Statistical Outlier Removal (SOR), estimates median spacing `d`, and computes oriented normals (`del raw_pcd` immediately frees RAM).
3. **Dual Surface Output (`surfels.py` & `imls.py`):**
   - **Surfels:** Packs `[px, py, pz, nx, ny, nz, r, g, b, radius]` into a contiguous little-endian `float32` binary (40 bytes/surfel) with clamped k-NN radii (`[0.7·p5, 1.4·p95]`).
   - **IMLS Mesh:** Builds a sparse narrow-band voxel mask, evaluates signed tangent-plane distances in `25,000`-voxel chunks with 2 IRLS bilateral normal/residual iterations (`sigma_normal=0.45`), extracts the zero-isosurface via Lewiner Marching Cubes, trims triangles outside `trim_radius`, and transfers vertex colors via 4-NN inverse-distance weighting.
4. **Tier-3 Engines (`tiling.py`, `segment.py`, `compare.py`):**
   - **Out-of-Core Tiling:** Spatial grid chunking (`overlap_ratio=0.05`) using `spawn`-safe NumPy payloads across `min(4, os.cpu_count() or 1)` worker processes, writing temp tile `.ply` files before merging and exporting `lod_high` (100%) / `lod_medium` (35%) / `lod_low` (10%).
   - **Segmentation:** Iterative RANSAC plane extraction (`plane_0..N`) + DBSCAN clustering (`object_0..M`) exported as named nodes inside a `trimesh.Scene` `.glb` plus `segments.json` (dimensions, centroid, area, volume).
   - **QA Compare:** 33-D FPFH descriptors + RANSAC mutual-filter global alignment → Point-to-Plane ICP fine alignment (with fitness-drop fallback guard) → `cKDTree` per-vertex distances → Green (`≤ tol`), Yellow (`≤ 2·tol`), Red (`> 2·tol`) heatmap GLB + `qa_report.json`.
5. **Thread-to-Asyncio Telemetry (`api/jobs.py`):** Synchronous Open3D/SciPy work runs in background threads; `progress_cb(stage, pct, ram_mb)` safely pushes updates into each WebSocket subscriber's `asyncio.Queue` via `loop.call_soon_threadsafe`. On connect, the server immediately sends a state snapshot to avoid race conditions with fast jobs.

### 2-Pass GLSL Eye-Dome Lighting Pipeline (`frontend/index.html`)

```mermaid
flowchart LR
    B["surfels.bin<br/>(40B/pt Float32Array)"] --> P1["Pass 1: Surfel Shader<br/>Circle discard + 2-sided Blinn-Phong<br/>+ GLSL X/Y/Z clipping"]
    P1 --> RT["WebGLRenderTarget<br/>Color Texture + DepthTexture"]
    RT --> P2["Pass 2: Fullscreen EDL Shader<br/>Linearized log2(depth)<br/>8-tap positive depth delta"]
    P2 --> OUT["Screen Composite<br/>Studio Radial Gradient +<br/>Dock / Gizmo / Measure Overlay"]
```

---

## Binary Surfel Layout (`surfels.bin`)

Each surfel is **10 contiguous little-endian `float32` values (40 bytes)**:

| Float Offset | Field | Description |
| --- | --- | --- |
| `0..2` | `px, py, pz` | 3D position |
| `3..5` | `nx, ny, nz` | Unit-length oriented surface normal |
| `6..8` | `r, g, b` | Normalized RGB color in `[0, 1]` |
| `9` | `radius` | Local disk radius derived from k-NN spacing |

Paired with `surfels_meta.json` (`format`, `count`, `stride_bytes`, `bounds`, `avg_spacing`, `median_radius`).

---

## Repository Structure

```text
3d-meshforge/
├── pyproject.toml                   # Python 3.11+, deps, `meshforge` console script
├── Dockerfile / docker-compose.yml  # Multi-stage python:3.11-slim + headless OpenGL/OpenMP libs
├── frontend/
│   └── index.html                   # Single-page Three.js ESM + 2-pass GLSL EDL studio (no npm)
├── src/meshforge/
│   ├── cli.py                       # Typer CLI: convert, compare, serve
│   ├── demo.py                      # Synthetic sharp-edged industrial scan generator
│   ├── api/
│   │   ├── app.py                   # FastAPI REST, WS telemetry, upload/download guards, static UI
│   │   └── jobs.py                  # Thread-safe JobManager & asyncio subscriber pub/sub
│   └── pipeline/
│       ├── telemetry.py             # Cross-platform psutil RSS memory + callback emitter
│       ├── ingest.py                # .e57 / .ply / .pcd loader + intensity-to-RGB fallback
│       ├── preprocess.py            # Surface-area adaptive voxel, SOR, spacing & normals
│       ├── surfels.py               # Lossless 40-byte interleaved surfel exporter
│       ├── imls.py                  # Default: narrow-band RIMLS SDF + Marching Cubes + IDW color
│       ├── reconstruct.py           # Dispatcher: imls (default) | bpa | poisson
│       ├── postprocess.py           # Cleanup, quadric decimation, Taubin smooth, exports, report.json
│       ├── tiling.py                # Spatial chunking, bounded ProcessPoolExecutor, LODs
│       ├── segment.py               # Iterative RANSAC + DBSCAN -> multi-node trimesh.Scene
│       └── compare.py               # FPFH+RANSAC -> Point-to-Plane ICP -> tolerance heatmap
├── tests/
│   ├── generate_sample.py           # Synthetic ref + rotated/dented target fixtures
│   ├── test_milestone1.py           # Core ingestion, intensity fallback, BPA/Poisson, exports
│   ├── test_milestone2.py           # Tiling/LODs, segmentation, QA compare
│   ├── test_milestone3.py           # CLI, FastAPI jobs, WebSocket, path-traversal guard
│   └── test_imls_surfels.py         # IMLS, surfels.bin byte layout, demo endpoint
└── .agents/
    ├── rules/                       # Scoped pipeline & WebGL conventions
    └── skills/meshforge-verify/     # Black-box verify gate (no draw_geometries, compileall, pytest)
```

---

## Quickstart

### Docker Compose (Recommended)
```bash
docker compose up --build
```
Open **http://localhost:8000** — the studio loads directly onto an interactive **procedural EDL oriented surfel showcase** (never a blank screen).

### Local Python (3.11+)
```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .\.venv\Scripts\Activate.ps1
pip install -e .

# Launch FastAPI backend + Three.js studio
meshforge serve --host 127.0.0.1 --port 8000
```
Open **http://localhost:8000** and click **⚡ Run Live Industrial Demo** to run the full backend IMLS + Surfels + Segmentation pipeline with live WebSocket progress and RAM sparkline telemetry.

### CLI Usage
```bash
# Generate synthetic reference + dented target point clouds
python tests/generate_sample.py --out outputs/sample

# Default conversion: Edge-Aware IMLS Marching Cubes + lossless EDL surfels + .glb/.obj/.stl
meshforge convert outputs/sample/sample_scene.ply --resolution 96 --out outputs/convert

# Skip surfels or pick legacy algorithms
meshforge convert outputs/sample/sample_scene.ply --algo bpa --no-surfels --out outputs/bpa
meshforge convert outputs/sample/sample_scene.ply --algo poisson --depth 9 --out outputs/poisson

# Out-of-core spatial tiling -> lod_low.glb / lod_medium.glb / lod_high.glb
meshforge convert outputs/sample/sample_scene.ply --streaming --tile-size 2.0 --out outputs/tiled

# Semantic segmentation -> segmented_scene.glb + segments.json
meshforge convert outputs/sample/sample_scene.ply --segment --out outputs/segmented

# QA deviation heatmap (FPFH+RANSAC -> Point-to-Plane ICP -> 10 mm tolerance bands)
meshforge compare outputs/sample/sample_scene.ply outputs/sample/sample_scene_modified.ply \
  --tolerance-mm 10 --out outputs/qa
```

---

## Studio UI Features
- **Zero-build ES Module frontend** (no Node, npm, or bundler).
- **View Modes:** `Surfel EDL` | `IMLS Mesh` | `Wireframe` | `Overlay` via floating bottom dock.
- **Live GPU Shading Controls:** `Splat Scale`, `EDL Strength` (crease pop), and `Normal Micro-Shading`.
- **Inspection Tools:** Real-time X/Y/Z cross-section clipping planes (applied to both GLB materials and GLSL surfel shaders), raycaster 3D Tape Measure (`m` and `mm`), Scene Outliner (`segments.json` visibility + focus), camera presets (`Iso`/`Top`/`Front`/`Side`), live FPS/bounds/count HUD, synced XYZ orientation gizmo, drag-and-drop upload, and RAM sparkline.
- **Progressive LOD Swapping:** Swaps `lod_low.glb` → `lod_medium.glb` → `lod_high.glb` in place without resetting camera position, quaternion, or orbit target.

---

## API Reference

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/api/health` | Service health check (used by Docker `HEALTHCHECK`) |
| `POST` | `/api/jobs/convert` | Upload `.e57`/`.ply`/`.pcd` and queue conversion (`algo`, `imls_resolution`, `export_surfels`, `streaming`, `segment`, `voxel_size`, `colormap`) |
| `POST` | `/api/jobs/demo` | Generate and process the sharp-edged industrial demo scene live |
| `POST` | `/api/jobs/compare` | Upload `reference` + `target` and queue QA deviation inspection (`tolerance_mm`) |
| `GET` | `/api/jobs/{job_id}` | Poll job status, metrics, and artifact download URLs |
| `GET` | `/api/jobs/{job_id}/files/{filename}` | Download artifacts with strict path-traversal validation |
| `WS` | `/api/ws/jobs/{job_id}` | Stream live `{status, stage, pct, ram_mb}` telemetry |

---

## Verification Gate

```bash
python .agents/skills/meshforge-verify/scripts/verify.py
```

Enforces three checks in one command:
1. No forbidden `draw_geometries` calls anywhere inside `src/meshforge/`.
2. `python -m compileall -q src/meshforge`.
3. `python -m pytest -q --tb=short --maxfail=2`.

---

## Engineering Notes & Roadmap
Current known trade-offs targeted for next iterations:
- `tiling.py` defaults to `poisson` when invoked directly and does not yet forward `imls_resolution` or emit `surfels.bin`; boundary cropping leaves narrow seams between independently reconstructed tiles.
- Enabling `--segment` currently re-ingests and re-preprocesses the input cloud rather than reusing `clean_pcd`.
- Normal orientation falls back to `+Z` alignment above 50k points to bound MST latency (can flip overhangs/undersides on closed scans).
- `JobManager` keeps state in-process with daemon threads; production multi-user deployment should migrate to a bounded worker queue (Redis/Celery) + object storage (S3/GCS) + TTL eviction + upload size caps.

---

## License
MIT (or repository owner's chosen license).
