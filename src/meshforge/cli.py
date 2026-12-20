"""Typer CLI for 3d-meshforge."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import typer
from rich.console import Console
from rich.table import Table

from .pipeline import (
    compare_geometries,
    load_point_cloud,
    preprocess_point_cloud,
    run_conversion_pipeline,
    run_tiled_streaming,
    segment_point_cloud,
)

app = typer.Typer(
    name="meshforge",
    help="Spatial Digital Twin & QA Inspection Engine.",
    add_completion=False,
)
console = Console()


def _rich_progress(stage: str, pct: float, ram_mb: float) -> None:
    console.print(f"[cyan]{stage:<20}[/] {pct:5.1f}%  [dim]RAM: {ram_mb:.1f} MB[/]")


@app.command("convert")
def convert_cmd(
    input_file: Path = typer.Argument(..., exists=True, readable=True, help="Input .e57/.ply/.pcd file"),
    algo: str = typer.Option("imls", "--algo", help="Reconstruction algorithm: imls (default, sharp), bpa, or poisson"),
    voxel_size: Optional[float] = typer.Option(None, "--voxel-size", help="Explicit voxel size override"),
    resolution: int = typer.Option(96, "--resolution", help="IMLS Marching Cubes grid resolution"),
    no_surfels: bool = typer.Option(False, "--no-surfels", help="Skip exporting surfels.bin for EDL viewer"),
    streaming: bool = typer.Option(False, "--streaming", help="Enable out-of-core spatial tiling & LODs"),
    tile_size: float = typer.Option(2.0, "--tile-size", help="Spatial tile edge length for streaming mode"),
    segment: bool = typer.Option(False, "--segment", help="Run RANSAC + DBSCAN segmentation"),
    depth: int = typer.Option(9, "--depth", help="Screened Poisson octree depth (legacy mode)"),
    colormap: str = typer.Option("viridis", "--colormap", help="Intensity fallback colormap (viridis/turbo)"),
    out: Path = typer.Option(Path("outputs/convert"), "--out", help="Output directory"),
) -> None:
    """Convert a point cloud into sharp IMLS meshes, lossless EDL surfels, LODs, and segments."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)

    console.print(f"[bold green]Converting[/] {input_file} -> {out_dir} (algo={algo})")
    if streaming:
        report = run_tiled_streaming(
            input_file,
            out_dir,
            tile_size=tile_size,
            algo=algo,
            depth=min(depth, 8),
            voxel_size=voxel_size,
            colormap=colormap,
            progress_cb=_rich_progress,
        )
    else:
        report = run_conversion_pipeline(
            input_file,
            out_dir,
            algo=algo,
            voxel_size=voxel_size,
            depth=depth,
            imls_resolution=resolution,
            export_surfel_cloud=not no_surfels,
            colormap=colormap,
            progress_cb=_rich_progress,
        )

    seg_summary = None
    if segment:
        raw_pcd = load_point_cloud(input_file, colormap=colormap)
        clean_pcd, _ = preprocess_point_cloud(raw_pcd, voxel_size=voxel_size)
        del raw_pcd
        seg_summary = segment_point_cloud(clean_pcd, out_dir, progress_cb=_rich_progress)
        del clean_pcd

    table = Table(title="Conversion Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Vertices", str(report.get("vertex_count", 0)))
    table.add_row("Triangles", str(report.get("triangle_count", 0)))
    if streaming:
        table.add_row("Tiles", str(report.get("tile_count", 0)))
        table.add_row("LOD Triangles", str(report.get("lod_triangles", {})))
    else:
        table.add_row("Watertight", str(report.get("is_watertight", False)))
        table.add_row("Total Time (s)", str(report.get("total_duration_s", 0)))
    if seg_summary is not None:
        table.add_row("Planes", str(seg_summary["plane_count"]))
        table.add_row("Objects", str(seg_summary["object_count"]))
    table.add_row("Peak RAM (MB)", str(report.get("peak_ram_mb", 0)))
    table.add_row("Output Dir", str(out_dir))
    console.print(table)


@app.command("compare")
def compare_cmd(
    ref: Path = typer.Argument(..., exists=True, readable=True, help="Reference point cloud or mesh"),
    target: Path = typer.Argument(..., exists=True, readable=True, help="Target point cloud or mesh"),
    tolerance_mm: float = typer.Option(10.0, "--tolerance-mm", help="Tolerance threshold in millimeters"),
    voxel_size: Optional[float] = typer.Option(None, "--voxel-size", help="Optional preprocess voxel size"),
    out: Path = typer.Option(Path("outputs/compare"), "--out", help="Output directory"),
) -> None:
    """Compare target against reference and emit a deviation heatmap GLB + qa_report.json."""
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    console.print(f"[bold green]Comparing[/] {target} vs {ref} (tol={tolerance_mm} mm)")

    report = compare_geometries(
        ref,
        target,
        out_dir,
        tolerance_mm=tolerance_mm,
        preprocess_voxel=voxel_size,
        progress_cb=_rich_progress,
    )

    table = Table(title="QA Inspection Summary")
    table.add_column("Metric", style="bold")
    table.add_column("Value")
    table.add_row("Tolerance (mm)", str(report["tolerance_mm"]))
    table.add_row("RMSE (mm)", str(report["rmse_mm"]))
    table.add_row("Max Deviation (mm)", str(report["max_deviation_mm"]))
    table.add_row("Within Tolerance (%)", f"{report['pct_within_tolerance']}%")
    table.add_row("Alignment Fitness", str(report["alignment_fitness"]))
    table.add_row("Heatmap GLB", str(report["heatmap_path"]))
    table.add_row("Peak RAM (MB)", str(report["peak_ram_mb"]))
    console.print(table)


@app.command("serve")
def serve_cmd(
    host: str = typer.Option("0.0.0.0", "--host", help="Bind address"),
    port: int = typer.Option(8000, "--port", help="Bind port"),
) -> None:
    """Start the FastAPI backend and Three.js digital twin UI."""
    import uvicorn

    uvicorn.run("meshforge.api.app:app", host=host, port=port)


if __name__ == "__main__":
    app()
