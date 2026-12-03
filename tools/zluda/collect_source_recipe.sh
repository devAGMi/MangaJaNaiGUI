#!/usr/bin/env bash
# Source recipe with exact build revisions, applied patches and lockfiles.
# Does not redistribute dependency source trees or claim GPL clearance.
set -euo pipefail
[[ $# == 3 ]] || { echo "usage: collect_source_recipe.sh REPO BUILD_PREFIX NEW_DEST" >&2; exit 2; }
root="$(realpath -e "$1")"
build="$(realpath -e "$2")"
dest="$(realpath -m "$3")"
[[ ! -e "$dest" && ! -L "$dest" ]]
mkdir -p "$dest/patches" "$dest/locks"
printf 'MangaJaNaiGUI\t%s\t%s\n' "$(git -C "$root" rev-parse HEAD)" https://github.com/devAGMi/MangaJaNaiGUI > "$dest/source-revisions.tsv"
for name in cli yosh zluda aji onnx; do
    src="$build/src/$name"
    printf '%s\t%s\t%s\n' "$name" "$(git -C "$src" rev-parse HEAD)" "$(git -C "$src" remote get-url origin)" >> "$dest/source-revisions.tsv"
    # Tracked changes only; Cargo.toml path patch is normalized to sibling
    # source directory so the recipe is not tied to a runner path.
    git -C "$src" diff --binary HEAD -- . > "$dest/patches/$name.patch"
    if [[ -f "$src/Cargo.lock" ]]; then cp "$src/Cargo.lock" "$dest/locks/$name.Cargo.lock"; fi
    git -C "$src" submodule status --recursive > "$dest/$name.submodules.txt"
done
python3 - "$dest/patches/cli.patch" "$build/src/yosh" <<'PY'
import pathlib, sys
p = pathlib.Path(sys.argv[1])
p.write_text(p.read_text().replace(sys.argv[2], "../yosh"))
PY
if [[ -n "${AJI_PROTOBUF_STATIC_SDK:-}" ]]; then
    src="$(dirname "$AJI_PROTOBUF_STATIC_SDK")/src"
    printf 'protobuf\t%s\t%s\n' "$(git -C "$src" rev-parse HEAD)" https://github.com/protocolbuffers/protobuf >> "$dest/source-revisions.tsv"
fi
# Only a known public checkout of our project (tracked commit, no .git,
# local build trees or credentials). Other source comes from recorded URLs.
git -C "$root" archive --format=tar.gz --prefix=MangaJaNaiGUI/ HEAD > "$dest/MangaJaNaiGUI-source.tar.gz"
cp "$root/tools/zluda/cuda-linux-x64.lock" "$dest/locks/"
cat > "$dest/README.txt" <<'TXT'
Source recipe / provenance for this exact CI build.
MangaJaNaiGUI-source.tar.gz is the tracked project revision.
Other source-revisions.tsv entries refer to the exact upstream commits.
The bootstrap and static Protobuf scripts in the project archive reproduce
the source checkout and patches; patches here record the applied changes.
Use the resolved locks to audit dependencies. This is not a complete
Corresponding Source archive: external trees, submodule contents and
transitive dependency source are not bundled. Confirm rights and supply
the applicable complete source/notice materials before public release.
TXT
echo "status=source_recipe_created"
