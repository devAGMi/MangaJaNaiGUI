#!/usr/bin/env bash
# Build matching protoc and PIC static libprotobuf for portable CI binaries.
set -euo pipefail
[[ $# == 1 ]] || { echo "usage: build_protobuf_static.sh NEW_DIR" >&2; exit 2; }
root="$(realpath -m "$1")"
[[ ! -e "$root" && ! -L "$root" ]] || { echo "Protobuf build directory already exists" >&2; exit 1; }
mkdir -p "$root"
git init -q "$root/src"
git -C "$root/src" remote add origin https://github.com/protocolbuffers/protobuf.git
git -C "$root/src" fetch --depth 1 origin refs/tags/v21.12
git -C "$root/src" checkout --detach FETCH_HEAD
[[ "$(git -C "$root/src" rev-parse HEAD)" == f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c ]]
cmake -S "$root/src" -B "$root/build" -G Ninja \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_STANDARD=17 \
    -DCMAKE_POSITION_INDEPENDENT_CODE=ON \
    -DCMAKE_INSTALL_PREFIX="$root/sdk" -DCMAKE_INSTALL_LIBDIR=lib \
    -Dprotobuf_BUILD_TESTS=OFF -Dprotobuf_BUILD_SHARED_LIBS=OFF \
    -Dprotobuf_BUILD_PROTOC_BINARIES=ON -Dprotobuf_WITH_ZLIB=OFF
cmake --build "$root/build" --parallel 2
cmake --install "$root/build"
[[ -f "$root/sdk/lib/libprotobuf.a" && -x "$root/sdk/bin/protoc" ]]
"$root/sdk/bin/protoc" --version
echo "status=protobuf_static_sdk_ready"
