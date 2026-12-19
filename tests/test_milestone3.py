"""Tests for Milestone 3 CLI, FastAPI jobs, downloads, WebSocket, and frontend."""

from __future__ import annotations

import json
import time
from pathlib import Path

from fastapi.testclient import TestClient
from typer.testing import CliRunner

from generate_sample import generate_samples
from meshforge.api.app import create_app
from meshforge.cli import app as cli_app

runner = CliRunner()


def _wait_for_job(client: TestClient, job_id: str, timeout_s: float = 60.0) -> dict:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        resp = client.get(f"/api/jobs/{job_id}")
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in {"completed", "failed"}:
            return data
        time.sleep(0.15)
    raise TimeoutError(f"Job {job_id} did not finish within {timeout_s}s")


def test_cli_convert_and_compare(tmp_path: Path) -> None:
    ref_path, mod_path = generate_samples(tmp_path / "input")

    conv_out = tmp_path / "cli_convert"
    res_conv = runner.invoke(
        cli_app,
        [
            "convert",
            str(ref_path),
            "--algo",
            "poisson",
            "--voxel-size",
            "0.05",
            "--depth",
            "6",
            "--segment",
            "--out",
            str(conv_out),
        ],
    )
    assert res_conv.exit_code == 0, res_conv.output
    assert (conv_out / "mesh.glb").exists()
    assert (conv_out / "report.json").exists()
    assert (conv_out / "segmented_scene.glb").exists()
    assert (conv_out / "segments.json").exists()

    cmp_out = tmp_path / "cli_compare"
    res_cmp = runner.invoke(
        cli_app,
        [
            "compare",
            str(ref_path),
            str(mod_path),
            "--tolerance-mm",
            "15",
            "--voxel-size",
            "0.05",
            "--out",
            str(cmp_out),
        ],
    )
    assert res_cmp.exit_code == 0, res_cmp.output
    assert (cmp_out / "deviation_heatmap.glb").exists()
    assert (cmp_out / "qa_report.json").exists()


def test_api_convert_websocket_and_download(tmp_path: Path) -> None:
    ref_path, _ = generate_samples(tmp_path / "input")
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs"))

    assert client.get("/api/health").status_code == 200
    root = client.get("/")
    assert root.status_code == 200
    assert "localClippingEnabled" in root.text

    with ref_path.open("rb") as fh:
        resp = client.post(
            "/api/jobs/convert",
            files={"file": ("sample_scene.ply", fh, "application/octet-stream")},
            data={"algo": "poisson", "voxel_size": "0.05", "depth": "6"},
        )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    ws_messages = []
    with client.websocket_connect(f"/api/ws/jobs/{job_id}") as ws:
        while True:
            msg = ws.receive_json()
            ws_messages.append(msg)
            if msg.get("status") in {"completed", "failed"}:
                break

    assert ws_messages[-1]["status"] == "completed"
    assert any("ram_mb" in m for m in ws_messages)

    dl_glb = client.get(f"/api/jobs/{job_id}/files/mesh.glb")
    assert dl_glb.status_code == 200
    assert len(dl_glb.content) > 0

    dl_report = client.get(f"/api/jobs/{job_id}/files/report.json")
    assert dl_report.status_code == 200
    report = json.loads(dl_report.text)
    assert report["triangle_count"] > 0

    # Reject path traversal
    assert client.get(f"/api/jobs/{job_id}/files/..%2Fsecret").status_code in {400, 404}


def test_api_compare_job(tmp_path: Path) -> None:
    ref_path, mod_path = generate_samples(tmp_path / "input")
    client = TestClient(create_app(jobs_dir=tmp_path / "jobs"))

    with ref_path.open("rb") as fref, mod_path.open("rb") as ftgt:
        resp = client.post(
            "/api/jobs/compare",
            files={
                "reference": ("sample_scene.ply", fref, "application/octet-stream"),
                "target": ("sample_scene_modified.ply", ftgt, "application/octet-stream"),
            },
            data={"tolerance_mm": "15", "voxel_size": "0.05"},
        )
    assert resp.status_code == 202
    job_id = resp.json()["job_id"]

    data = _wait_for_job(client, job_id)
    assert data["status"] == "completed", data.get("error")
    assert "deviation_heatmap.glb" in data["files"]
    assert "qa_report.json" in data["files"]
