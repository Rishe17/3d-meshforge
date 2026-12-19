"""Black-box verification gate for 3d-meshforge."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
SRC_DIR = ROOT / "src" / "meshforge"


def _tail(text: str, lines: int = 15) -> str:
    parts = text.strip().splitlines()
    return "\n".join(parts[-lines:])


def check_no_draw_geometries() -> bool:
    if not SRC_DIR.exists():
        print("[PASS] no draw_geometries (src/meshforge not created yet)")
        return True
    hits: list[str] = []
    for py_file in sorted(SRC_DIR.rglob("*.py")):
        content = py_file.read_text(encoding="utf-8", errors="ignore")
        for lineno, line in enumerate(content.splitlines(), start=1):
            if "draw_geometries" in line:
                hits.append(f"{py_file.relative_to(ROOT)}:{lineno}: {line.strip()}")
    if hits:
        print("[FAIL] forbidden draw_geometries reference found")
        print(_tail("\n".join(hits)))
        return False
    print("[PASS] no draw_geometries")
    return True


def check_compileall() -> bool:
    if not SRC_DIR.exists():
        print("[PASS] compileall (src/meshforge not created yet)")
        return True
    proc = subprocess.run(
        [sys.executable, "-m", "compileall", "-q", str(SRC_DIR)],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("[FAIL] compileall")
        combined = "\n".join(filter(None, [proc.stdout, proc.stderr]))
        print(_tail(combined))
        return False
    print("[PASS] compileall")
    return True


def check_pytest() -> bool:
    proc = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "--tb=short", "--maxfail=2"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print("[FAIL] pytest")
        combined = "\n".join(filter(None, [proc.stdout, proc.stderr]))
        print(_tail(combined))
        return False
    print("[PASS] pytest")
    return True


def main() -> int:
    ok = (
        check_no_draw_geometries()
        and check_compileall()
        and check_pytest()
    )
    if ok:
        print("ALL CHECKS PASSED")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
