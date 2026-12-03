#!/usr/bin/env python3
"""Record resolved dependency metadata and notices; not a legal determination.

Rust lockfiles include optional and non-Linux dependencies. NuGet assets
include restore/build packages. This intentionally conservative inventory
does not claim an exact list of linked components or complete corresponding
source. Missing metadata is explicitly marked for review.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import shutil
import tomllib
import xml.etree.ElementTree as ET

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("root", type=Path)
p.add_argument("build", type=Path)
p.add_argument("output", type=Path)
a = p.parse_args()
a.output.mkdir(parents=True, exist_ok=False)
notices = a.output / "notices"
notices.mkdir()
rows = []

def notice_files(path, group, name):
    out = notices / group / name
    found = []
    if path is not None and path.is_dir():
        for f in sorted(path.iterdir()):
            if (f.is_file() and not f.is_symlink()
                and f.name.lower().startswith(("license", "licence", "copying", "notice", "thirdpartynotice", "third-party-notice", "copyright"))
                and f.stat().st_size <= 4 * 1024 * 1024):
                out.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(f, out / f.name)
                found.append((out / f.name).relative_to(a.output).as_posix())
    return found

def row(group, name, version, source, license_value, files, checksum="", scope=""):
    rows.append(dict(ecosystem=group, name=name, version=version, source=source,
                     license=license_value or "UNKNOWN", notices=";".join(files),
                     integrity=checksum, scope=scope))

cargo = Path(os.environ.get("CARGO_HOME", str(Path.home() / ".cargo")))
registry = cargo / "registry/src"
git_cache = cargo / "git/checkouts"
# Index only resolved cache locations by package name/version. No paths,
# Cargo environment, credentials or user home names are included in reports.
roots = {}
for manifest in list(registry.glob("*/*/Cargo.toml")) + list(git_cache.glob("*/*/Cargo.toml")):
    try:
        pkg = tomllib.loads(manifest.read_text())["package"]
        if isinstance(pkg.get("version"), str):
            roots.setdefault((pkg["name"], pkg["version"]), []).append((manifest.parent, pkg))
    except (OSError, ValueError, KeyError):
        continue

for group in ("cli", "zluda"):
    lock = a.build / "src" / group / "Cargo.lock"
    shutil.copyfile(lock, a.output / (group + ".Cargo.lock"))
    for pkg in tomllib.loads(lock.read_text()).get("package", []):
        name, version = pkg["name"], pkg["version"]
        source = pkg.get("source", "")
        # Strip credentials/query strings; public lockfiles are already
        # shipped as build records. Only registry identity or git commit here.
        if source.startswith("registry+"):
            source_label = "registry"
        elif source.startswith("git+"):
            source_label = "git:" + source.rsplit("#", 1)[-1] if "#" in source else "git"
        else:
            source_label = "workspace/path"
        candidates = roots.get((name, version), [])
        path, meta = (candidates[0] if len(candidates) == 1 and source_label == "registry" else (None, {}))
        files = notice_files(path, "rust", name + "-" + version)
        declared = meta.get("license")
        if not isinstance(declared, str):
            declared = None
        row("rust-" + group, name, version, source_label, declared, files,
            pkg.get("checksum", ""), "lockfile; may include unused targets/features")

assets_path = a.root / "MangaJaNaiConverterGui/obj/project.assets.json"
assets = json.loads(assets_path.read_text())
folders = [Path(x) for x in assets.get("packageFolders", {})]
for key, lib in sorted(assets.get("libraries", {}).items()):
    if lib.get("type") != "package":
        continue
    name, version = key.rsplit("/", 1)
    rel = lib.get("path", "")
    path = next((x / rel for x in folders if (x / rel).is_dir()), None)
    license_value = None
    declared_file = None
    if path:
        for f in sorted(path.glob("*.nuspec")):
            meta = ET.parse(f).getroot()
            node = meta.find(".//{*}license")
            if node is not None and node.text:
                if node.get("type") == "expression":
                    license_value = node.text.strip()
                elif node.get("type") == "file":
                    declared_file = node.text.strip()
                    license_value = "license-file:" + declared_file
            if not license_value:
                node = meta.find(".//{*}licenseUrl")
                if node is not None and node.text:
                    license_value = "license-url:" + node.text.strip()
            break
    files = notice_files(path, "nuget", name + "-" + version)
    if path and declared_file:
        f = path / declared_file
        if f.is_file() and f.resolve().is_relative_to(path.resolve()) and f.stat().st_size <= 4 * 1024 * 1024:
            out = notices / "nuget" / (name + "-" + version)
            out.mkdir(parents=True, exist_ok=True)
            target = out / f.name
            shutil.copyfile(f, target)
            relpath = target.relative_to(a.output).as_posix()
            if relpath not in files:
                files.append(relpath)
    row("nuget", name, version, "NuGet restore", license_value, files,
        lib.get("sha512", ""), "resolved package; not necessarily shipped")

# Collect license and notice files that are actually present in dotnet output.
for f in sorted((a.build / "app").rglob("*")):
    if (f.is_file() and not f.is_symlink()
        and f.name.lower().startswith(("license", "thirdpartynotice", "third-party-notice", "notice", "copyright"))
        and f.stat().st_size <= 4 * 1024 * 1024):
        target = notices / "published-app" / f.relative_to(a.build / "app")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(f, target)

rows.sort(key=lambda x: (x["ecosystem"], x["name"], x["version"]))
with (a.output / "dependencies.json").open("w") as f:
    json.dump(rows, f, indent=2)
    f.write("\n")
with (a.output / "dependencies.tsv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter="\t")
    writer.writeheader()
    writer.writerows(rows)
unknown = [r for r in rows if r["license"] == "UNKNOWN"]
(a.output / "review-needed.json").write_text(json.dumps(unknown, indent=2) + "\n")
print(f"dependency_rows={len(rows)} unknown_license_rows={len(unknown)}")
print("status=dependency_inventory_created")
