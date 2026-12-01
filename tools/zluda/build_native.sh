#!/usr/bin/env bash
set -euo pipefail
# Required environment: AJI_SRC, ORT_INCLUDE, ORT_LIB.
# Optional AJI_PROTOBUF_STATIC_SDK: matching protoc/headers/PIC static archive.
if [[ $# != 1 ]]; then echo "usage: bash tools/zluda/build_native.sh /path/to/onnx.proto" >&2; exit 2; fi
schema="$(realpath "$1")"
[[ "$(basename "$schema")" == onnx.proto ]] || { echo "Expected official onnx.proto" >&2; exit 2; }
cd "$(dirname "$0")/../.."
output="$(realpath -m "${AJI_BUILD_DIR:-.}")"
mkdir -p "$output"
tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
if [[ -n "${AJI_PROTOBUF_STATIC_SDK:-}" ]]; then
    pb="$(realpath -e "$AJI_PROTOBUF_STATIC_SDK")"
    [[ -x "$pb/bin/protoc" && -f "$pb/lib/libprotobuf.a" && -f "$pb/include/google/protobuf/message.h" ]]
    "$pb/bin/protoc" -I"$(dirname "$schema")" --cpp_out="$tmp" "$schema"
    pb_cflags=(-I"$pb/include")
    pb_libs=("$pb/lib/libprotobuf.a" -Wl,--exclude-libs,libprotobuf.a)
else
    protoc -I"$(dirname "$schema")" --cpp_out="$tmp" "$schema"
    pkg-config --exists protobuf
    read -r -a pb_cflags <<< "$(pkg-config --cflags protobuf)"
    read -r -a pb_libs <<< "$(pkg-config --libs protobuf)"
fi
g++ -std=c++17 -O2 -shared -fPIC \
    tools/zluda/aji_img_zluda.cpp tools/zluda/onnx_rewrite.cpp "$tmp/onnx.pb.cc" \
    "$AJI_SRC/src/core/tiling.cpp" \
    -I"$tmp" -I"$AJI_SRC/include" -I"$AJI_SRC/src" -I"$ORT_INCLUDE" \
    "${pb_cflags[@]}" -L"$ORT_LIB" -Wl,-rpath,'$ORIGIN/../runtime/ort/runtimes/linux-x64/native' \
    -lonnxruntime "${pb_libs[@]}" -Wl,-z,defs -pthread -ldl -o "$output/libaji_zluda.so"
g++ -std=c++17 -O2 tools/zluda/aji_zluda_smoke.cpp \
    -I"$AJI_SRC/include" -L"$output" -Wl,-rpath-link,"$ORT_LIB" -Wl,-rpath,'$ORIGIN' -laji_zluda -o "$output/aji_zluda_smoke"
