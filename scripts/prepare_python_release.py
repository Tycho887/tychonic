"""Set the package versions in a release build checkout from its Git tag."""

import argparse
from pathlib import Path

import tomlkit
from check_python_package import version_from_tag
from packaging.version import Version


def binding_version(version: Version) -> str:
    """Express the Python release as a Cargo SemVer for the private binding crate."""
    base = ".".join(map(str, (version.release + (0, 0))[:3]))
    qualifiers = []
    if version.pre:
        phase, number = version.pre
        qualifiers.append(f"{phase}.{number}")
    if version.dev is not None:
        qualifiers.append(f"dev.{version.dev}")
    if qualifiers:
        base += "-" + ".".join(qualifiers)
    # SemVer has no equivalent precedence for epochs, post or fourth components.
    if version.epoch or version.post is not None or len(version.release) > 3:
        return base + "+" + str(version).replace("!", "-").replace("+", "-")
    return f"{base}+{version.local}" if version.local else base


def prepare(root: Path, version: Version) -> None:
    native_version = binding_version(version)
    files = {
        "pyproject.toml": ("project", "tychonic", str(version)),
        "uv.lock": ("package", "tychonic", str(version)),
        "python/Cargo.toml": ("package", "tychonic-python", native_version),
        "python/Cargo.lock": ("package", "tychonic-python", native_version),
    }
    updates = {}
    for name, (section, package, value) in files.items():
        path = root / name
        doc = tomlkit.parse(path.read_text())
        entries = doc[section] if path.suffix == ".lock" else [doc[section]]
        (entry,) = [item for item in entries if item["name"] == package]
        entry["version"] = value
        updates[path] = tomlkit.dumps(doc)
    for path, content in updates.items():
        path.write_text(content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tag", type=version_from_tag, metavar="python-v<VERSION>")
    version = parser.parse_args().tag
    prepare(Path(__file__).resolve().parents[1], version)
    print(f"Prepared Python {version} (binding crate {binding_version(version)})")
