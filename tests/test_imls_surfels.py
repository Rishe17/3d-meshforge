"""Tests for edge-aware IMLS Marching Cubes, lossless EDL surfels, and demo endpoint."""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from generate_sample import generate_samples
from meshforge.api.app import create_app
from meshforge.pipeline import (
    export_surfels,
    load_point_cloud,
    preprocess_point_cloud,
    reconstruct_mesh,
    run_conversion_pipeline,
)


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 90.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.2)
    raise TimeoutError(f"Job {job_id} timed out")


def test_imls_reconstruction_default_and_colors(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    raw = load_point_cloud(ref_path)
    clean, stats = preprocess_point_cloud(raw, voxel_size=0.05)

    mesh, recon = reconstruct_mesh(clean, imls_resolution=56, base_spacing=stats["spacing"])
    assert recon["algo"] == "imls"
    assert recon["active_voxels"] > 0
    assert len(mesh.vertices) > 200
    assert len(mesh.triangles) > 300
    assert mesh.has_vertex_colors()


def test_export_surfels_binary_layout(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    raw = load_point_cloud(ref_path)
    clean, _ = preprocess_point_cloud(raw, voxel_size=0.05)

    out_dir = tmp_path / "surfels"
    meta = export_surfels(clean, out_dir)
    bin_path = Path(meta["bin_path"])
    assert bin_path.exists()
    assert meta["stride_bytes"] == 40
    assert bin_path.stat().st_size == meta["count"] * 40

    arr = np.fromfile(str(bin_path), dtype=np.float32).reshape(meta["count"], 10)
    assert np.all(np.isfinite(arr))
    assert np.all(arr[:, 9] > 0.0)  # positive radii
    assert (out_dir / "surfels_meta.json").exists()


def test_default_pipeline_exports_imls_and_surfels(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    out_dir = tmp_path / "out"
    report = run_conversion_pipeline(
        ref_path,
        out_dir,
        voxel_size=0.05,
        imls_resolution=56,
        smooth_iterations=2,
    )
    assert report["algo"] == "imls"
    assert (out_dir / "mesh.glb").exists()
    assert (out_dir / "surfels.bin").exists()
    assert (out_dir / "surfels_meta.json").exists()
    loaded = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert "surfels" in loaded


def test_api_demo_endpoint_and_ui_features(tmp_path: Path) -> None:
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs"))
    html = client.get("/")
    assert html.status_code == 200
    assert "uEdlStrength" in html.text
    assert "buildInstantShowcaseSurfels" in html.text

    resp = client.post("/api/jobs/demo", data={"imls_resolution": "56", "segment": "true"})
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]
    data = _wait_for_job(client, job_id)
    assert data["status"] == "completed", data.get("error")
    assert "mesh.glb" in data["files"]
    assert "surfels.bin" in data["files"]
    assert "segments.json" in data["files"]
