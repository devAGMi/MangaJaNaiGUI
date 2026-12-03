#!/usr/bin/env bash
# Stage a CI test candidate; never publishes on its own.
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: stage_ci_candidate.sh BUILD_PREFIX ARCHIVE REPORT_DIR NEW_DEST" >&2; exit 2; }
root="$(cd "$(dirname "$0")/../.." && pwd)"
build="$(realpath -e "$1")"
archive="$(realpath -e "$2")"
report="$(realpath -e "$3")"
dest="$(realpath -m "$4")"
[[ ! -e "$dest" && ! -L "$dest" ]] || { echo "candidate destination already exists" >&2; exit 1; }
[[ "$(basename "$archive")" == MangaJaNaiGUI-linux-zluda-x64.tar.gz ]] || { echo "unexpected archive name" >&2; exit 1; }
# The build-only result has no user state or GPU models.
mkdir -p "$dest/tools/zluda" "$dest/build-info" "$dest/notices"
cp "$archive" "$dest/"
cp "$root"/{README.md,README.es.md,LICENSE} "$dest/"
cp "$root/tools/zluda/"{bootstrap_dev.sh,binary_bundle.py,register_desktop.py,DISTRIBUTION.md,README.md,build_native.sh,patch_cli.py,patch_zluda_sgeam.py,cuda-linux-x64.lock} "$dest/tools/zluda/"
cp "$root/tools/zluda/install_candidate.sh" "$dest/install.sh"
chmod +x "$dest/install.sh"
cp "$report/"{build-environment.txt,build-status.txt,elf-requirements.txt,bundle-size.txt} "$dest/build-info/"
for dependency in cli yosh zluda aji onnx; do
    printf '%s %s\n' "$dependency" "$(git -C "$build/src/$dependency" rev-parse HEAD)" >> "$dest/build-info/source-revisions.txt"
done
printf 'MangaJaNaiGUI %s\n' "$(git -C "$root" rev-parse HEAD)" >> "$dest/build-info/source-revisions.txt"
cp "$build/src/cli/Cargo.lock" "$dest/build-info/MangaJaNaiCLI.Cargo.lock"
cp "$build/src/zluda/Cargo.lock" "$dest/build-info/ZLUDA.Cargo.lock"
cp "$build/src/cli/LICENSE" "$dest/notices/MangaJaNaiCLI-LICENSE"
cp "$build/src/zluda/LICENSE-MIT" "$dest/notices/ZLUDA-LICENSE-MIT"
cp "$build/src/zluda/LICENSE-APACHE" "$dest/notices/ZLUDA-LICENSE-APACHE"
if [[ -n "${AJI_PROTOBUF_STATIC_SDK:-}" ]]; then
    pb_src="$(dirname "$AJI_PROTOBUF_STATIC_SDK")/src"
    printf 'protobuf %s\n' "$(git -C "$pb_src" rev-parse HEAD)" >> "$dest/build-info/source-revisions.txt"
    cp "$pb_src/LICENSE" "$dest/notices/Protobuf-LICENSE"
    cp "$root/tools/zluda/build_protobuf_static.sh" "$dest/tools/zluda/"
fi
# These are build records, NOT a complete corresponding-source archive.
# Public upload is separately gated by the maintainer.
(
    cd "$dest"
    sha256sum MangaJaNaiGUI-linux-zluda-x64.tar.gz > SHA256SUMS
    sha256sum -c SHA256SUMS
    cmp SHA256SUMS "$report/SHA256SUMS"
)
bash -n "$dest/install.sh"
bash "$dest/install.sh" --help
echo "status=ci_candidate_staged"
