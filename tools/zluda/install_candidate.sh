#!/usr/bin/env bash
# Entry point for a trusted, extracted CI test artifact.
set -euo pipefail
root="$(cd "$(dirname "$0")" && pwd)"
if [[ $# == 1 && ( "$1" == --help || "$1" == -h ) ]]; then
    echo "Usage: bash install.sh --prefix NEW_DIR [--gpu-arch gfx1010|gfx1200] [--rocm DIR | --rocm-archive FILE] [--models-dir DIR] [--register-desktop]"
    echo "Linux x86-64 candidate: gfx1010 validated; gfx1200 opt-in and unvalidated. Compiler-free install, runtime dependencies still required."
    echo "For gfx1200 supply a trusted ROCm 7.13.0 gfx120X SDK (--rocm DIR) or independently verified --rocm-sha256 HASH."
    echo "Only run artifacts from a trusted workflow; a matching SHA-256 is not a signature."
    exit 0
fi
# The candidate fixes the bundle and its expected digest.
for arg in "$@"; do
    case "$arg" in
        --bundle|--bundle-sha256|--build-only) echo "unsupported candidate option: $arg" >&2; exit 2;;
    esac
done
read -r sha name extra < "$root/SHA256SUMS"
[[ "$sha" =~ ^[0-9a-f]{64}$ && "$name" == MangaJaNaiGUI-linux-zluda-x64.tar.gz && -z "$extra" ]] || {
    echo "invalid candidate checksum manifest" >&2
    exit 1
}
exec bash "$root/tools/zluda/bootstrap_dev.sh" "$@" \
    --bundle "$root/$name" --bundle-sha256 "$sha"
