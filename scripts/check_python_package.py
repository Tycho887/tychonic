"""Check the release version and required contents of local distribution archives."""

import argparse
import tarfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path, PurePosixPath

from packaging.version import Version


def version_from_tag(tag: str) -> Version:
    if not tag.startswith("python-v"):
        raise ValueError("expected a python-v<VERSION> tag")
    return Version(tag.removeprefix("python-v"))


def check_metadata(stream, path, version):
    metadata = BytesParser().parse(stream, headersonly=True)
    if metadata["Name"] != "tychonic" or metadata["Version"] != version:
        raise ValueError(
            f"{path.name} declares {metadata['Name']} {metadata['Version']}, "
            f"expected tychonic {version}"
        )


def contents(path, version):
    if path.suffix == ".whl":
        with zipfile.ZipFile(path) as archive:
            names = set(archive.namelist())
            with archive.open(f"tychonic-{version}.dist-info/METADATA") as stream:
                check_metadata(stream, path, version)
        return (
            names,
            {
                "tychonic/api.py",
                "tychonic/gnss.py",
                "tychonic/verification.py",
                "tychonic/_oem.py",
                "tychonic/py.typed",
            },
            any(n.startswith("tychonic/_native.") and n.endswith(".so") for n in names),
        )
    with tarfile.open(path) as archive:
        with archive.extractfile(f"tychonic-{version}/PKG-INFO") as stream:
            check_metadata(stream, path, version)
        names = {"/".join(PurePosixPath(n).parts[1:]) for n in archive.getnames()}
    required = {
        "Cargo.toml",
        "src/lib.rs",
        "src/measurements/gnss.rs",
        "python/src/gnss.rs",
        "python/examples/verify_gnss.py",
        "python/tests/test_gnss_verification.py",
        "src/optim/constrained/solver.rs",
        "tests/support/constrained.rs",
        "python/Cargo.lock",
        "python/Cargo.toml",
        "python/src/lib.rs",
        "python/tychonic/api.py",
        "python/tests/data/two_contacts.json",
        "python/tests/data/ksat_a2.tdm",
        "pyproject.toml",
    }
    return names, required, True


def check_archive(path, version):
    if path.suffix == ".whl":
        filename_matches = path.name.startswith(f"tychonic-{version}-")
    else:
        filename_matches = path.name == f"tychonic-{version}.tar.gz"
    if not filename_matches:
        raise ValueError(f"unexpected release archive {path.name} for {version}")
    names, required, extension = contents(path, version)
    if not required <= names or not extension:
        raise ValueError(f"incomplete {path.name}: {required - names}")
    if any(
        set(PurePosixPath(n).parts) & {".aws", ".codex", "target", ".venv"}
        for n in names
    ):
        raise ValueError(f"unexpected local files in {path.name}")
    print(path.name)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", nargs="?", type=Path, help="archives to validate")
    parser.add_argument("--tag", type=version_from_tag, metavar="python-v<VERSION>")
    args = parser.parse_args()
    if args.directory is None and args.tag is None:
        parser.error("provide an archive directory or a release tag")
    project = Path(__file__).resolve().parents[1] / "pyproject.toml"
    checkout_version = tomllib.loads(project.read_text())["project"]["version"]
    if args.directory is None:
        if str(args.tag) != checkout_version:
            parser.error(
                f"tag {args.tag} does not match {project.name} {checkout_version}"
            )
        return
    version = str(args.tag) if args.tag is not None else checkout_version
    paths = [*args.directory.glob("*.whl"), *args.directory.glob("*.tar.gz")]
    if not paths:
        parser.error("no release archives found")
    try:
        for path in paths:
            check_archive(path, version)
    except (KeyError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
