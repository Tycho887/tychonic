"""Regression checks for releases built from a tag on an unbumped checkout."""

import shutil
import tomllib
from pathlib import Path
from zipfile import ZipFile

import pytest
from check_python_package import check_archive, version_from_tag
from prepare_python_release import prepare


@pytest.mark.parametrize(
    ("version", "binding"),
    [("9.8.7rc2", "9.8.7-rc.2"), ("9.8.7.dev1", "9.8.7-dev.1"), ("9.8.7", "9.8.7")],
)
def test_tag_sets_build_and_lock_versions(tmp_path, version, binding):
    root = Path(__file__).resolve().parents[1]
    names = ["pyproject.toml", "uv.lock", "python/Cargo.toml", "python/Cargo.lock"]
    (tmp_path / "python").mkdir()
    for name in names:
        shutil.copyfile(root / name, tmp_path / name)
    tag = version_from_tag(f"python-v{version}")
    prepare(tmp_path, tag)
    project, uv, cargo, lock = [
        tomllib.loads((tmp_path / n).read_text()) for n in names
    ]
    assert project["project"]["version"] == version
    assert cargo["package"]["version"] == binding
    for doc, name, expected in [
        (uv, "tychonic", version),
        (lock, "tychonic-python", binding),
    ]:
        assert [p["version"] for p in doc["package"] if p["name"] == name] == [expected]
    original_lock = tomllib.loads((root / "python/Cargo.lock").read_text())
    assert [p for p in lock["package"] if p["name"] != "tychonic-python"] == [
        p for p in original_lock["package"] if p["name"] != "tychonic-python"
    ]


def test_publish_rejects_wheel_with_stale_embedded_version(tmp_path):
    wheel = tmp_path / "tychonic-9.8.7rc2-py3-none-any.whl"
    with ZipFile(wheel, "w") as archive:
        archive.writestr(
            "tychonic-9.8.7rc2.dist-info/METADATA",
            "Name: tychonic\nVersion: 9.8.7rc1\n",
        )
    with pytest.raises(ValueError, match="9.8.7rc1"):
        check_archive(wheel, "9.8.7rc2")
