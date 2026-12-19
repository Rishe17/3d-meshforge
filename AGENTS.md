# 3d-meshforge — Agent Context

## Stack
- Python 3.11+, FastAPI, Uvicorn, Typer, Rich, psutil, pytest
- 3D: Open3D (headless), PyE57, Trimesh, NumPy, SciPy, Matplotlib
- Frontend: Three.js via ES module CDN (zero npm/bundler)

## Hard Constraints
- **NEVER** call `open3d.visualization.draw_geometries` anywhere in `src/meshforge/`.
- Use `pathlib.Path` everywhere for filesystem paths.
- Cap `ProcessPoolExecutor(max_workers=min(4, os.cpu_count() or 1))` and release intermediate point clouds (`del pcd`).
- Emit `progress_cb(stage, pct, ram_mb)` callbacks across pipeline stages when provided.

## Token & Rewind Protocol
- Plan in **3 bullets max** before each milestone.
- Execute **one milestone per turn** -> run `/meshforge-verify` -> `git commit`.
- **2-Strike Rewind Rule:** If a fix fails twice, stop immediately, state the root cause in 2 sentences, and ask the user to run `/rewind`.
- Never dump full file contents in chat; summarize edits concisely.
