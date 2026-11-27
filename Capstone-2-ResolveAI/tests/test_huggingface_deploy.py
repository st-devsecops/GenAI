import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SPACE_PREPARER = PROJECT_ROOT / "deploy" / "huggingface" / "prepare_space.py"


def test_space_builder_creates_docker_space(tmp_path):
    destination = tmp_path / "space"
    result = subprocess.run(
        [sys.executable, str(SPACE_PREPARER), str(destination)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert (destination / "Dockerfile").is_file()
    assert (destination / "README.md").read_text(encoding="utf-8").startswith("---")
    assert (destination / "resolveai" / "__init__.py").is_file()
    assert (destination / "deploy" / "huggingface" / "start.sh").is_file()


def test_space_builder_refuses_source_tree():
    result = subprocess.run(
        [sys.executable, str(SPACE_PREPARER), str(PROJECT_ROOT)],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode != 0
    assert "overlaps project sources" in result.stderr
    assert (PROJECT_ROOT / "resolveai" / "__init__.py").is_file()
