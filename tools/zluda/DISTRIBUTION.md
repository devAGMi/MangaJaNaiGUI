# ZLUDA distribution review (pre-release)

Status: source bootstrap, same-host binary install, automatic model download,
hosted build and package roundtrip tested. The maintainer confirms GPLv3
for this fork and reports no licensing concerns. Third-party permission and
corresponding-source obligations must still be verified before distribution.

## Directly compiled dependencies

| Project / pinned revision | Evidence | Remaining action |
| --- | --- | --- |
| [MangaJaNaiGUI](../../LICENSE) | GNU GPL v3 license in repository | Preserve notices and make corresponding source available |
| [MangaJaNaiCLI v0.9.6](https://github.com/the-database/MangaJaNaiCLI/tree/a41ee4fe0b9641e69faebc58940134a3fc624e68) | GPL v3 LICENSE | Include corresponding source, local patch and resolved build information |
| [aji-runtime](https://github.com/the-database/aji-runtime/tree/b40539fd1c878c02e068b25ffb3f5ec0b0385) | GPL v3 LICENSE | Include applicable corresponding source |
| [ZLUDA v7-preview.21](https://github.com/vosen/ZLUDA/tree/eb89ae3b23b2abaf8480e496fdd5d51f0651d330) | LICENSE-MIT and LICENSE-APACHE present | Verify component terms, include notices and review transitive dependencies |
| [animejanai-inference v0.33.0](https://github.com/the-database/animejanai-inference/tree/5d2aa649052439d988306e0d94e768cfe5fbc116) | Complete pinned tree has no identified general license; TensorRT-RTX notice is not a license for the source | Confirm upstream terms or explicit permission for modified/compiled distribution; tiling.cpp is compiled into our backend |
| [yosh](https://github.com/the-database/yosh/tree/1c4e80e5f15548c49da5426da0556a02fda10c03) | Complete pinned tree has no identified general license; yosh-image manifest has no license declaration | Confirm upstream terms or explicit permission for modified/compiled distribution; yosh-image is linked into CLI |

A public repository and ability to fork are not by themselves a general
redistribution license. See [GitHub licensing documentation](https://docs.github.com/en/repositories/managing-your-repositorys-settings-and-features/customizing-your-repository/licensing-a-repository)
and [GPLv3 sections 1 and 6](https://www.gnu.org/licenses/gpl-3.0.en.html).
The review is preliminary, not legal advice. Upstream permission may exist
elsewhere; ask maintainers to clarify before public binary distribution.
Do not invent or add a license on their behalf.

## Separate runtime downloads

ROCm, ZLUDA release binaries, ONNX Runtime GPU, NVIDIA runtime wheels
and official ONNX model archives are fetched from their original sources.
This avoids repackaging them but does not itself resolve every license
or combined-work question. Check runtime terms and the applicable model
terms before a public release. Do not redistribute model archives or
NVIDIA/AMD binaries in the project bundle by default.

## Release checklist

- Clarify the two upstream code permissions.
- Inventory resolved Rust, NuGet and native dependencies; preserve licenses
  and notices (including .NET self-contained publish).
- Make corresponding source, patches, build scripts and applicable lockfiles
  available as required. Pin build tools and CUDA wheel hashes.
- Review ELF report and test CI-built package on a real AMD GPU with
  the documented ABI dependencies; other distributions remain untested.
- Validate automatic model downloads from the three official pinned packs.
- Only then enable public binary artifact/release upload.
- Keep upstream Windows/NVIDIA release workflow separate.

CI run [46561889538](https://github.com/devAGMi/MangaJaNaiGUI/actions/runs/46561889538)
succeeded; no hardware inference and no binary upload.

## CI hardware-test candidate (opt-in)

The project retains its original GPLv3 LICENSE unchanged. CI now stages an
installer candidate locally, containing the binary archive, SHA256SUMS,
installation scripts, build provenance, resolved CLI/ZLUDA Cargo lockfiles
and selected upstream notices. This is not a complete corresponding-source
archive or full license inventory. The candidate is not a GitHub Release.
Public artifact upload requires the repository variable
ZLUDA_ENABLE_BINARY_ARTIFACTS=true (Settings > Secrets and variables > Actions
> Variables), set by the maintainer only after confirming applicable rights
and satisfying distribution obligations. Reports are always retained.
A public repository's Actions artifacts are not private test storage.
No automatic publication or change to upstream license files.

## Static Protobuf candidate

Ubuntu-built first candidate failed to load on CachyOS because
libprotobuf.so.32 is not installed. The replacement CI links pinned
[Protobuf v21.12](https://github.com/protocolbuffers/protobuf/tree/f0dc78d7e6e331b8c6bb2d5283e06aa26883ca7c)
statically (BSD-style upstream LICENSE), records its revision and stages
its notice. Build recipe is build_protobuf_static.sh. Matching protoc and
headers come from the same source. Record the dependency as part of the
applicable corresponding-source/notice inventory. This does not clear the
existing distribution review. Hardware portability remains to be tested.

## Static candidate hardware-host result

Run 46571946414 succeeded, including the static Protobuf loader gate and
opt-in artifact upload. Tester confirms operation on CachyOS/RX5700XT.
Other distribution versions, additional GPUs, complete dependency/source
inventory and upstream permission review remain open. This is not a
release clearance. No license changes.

## Release preparation automation

CI now pins the exact Linux x86_64 CUDA wheels by PyPI SHA-256, pins
Rust 1.100.1 (observed successful build), collects resolved Rust lockfile
and NuGet restore metadata, copies identified license/notice files and
records unknown declarations for review. It generates a source recipe
with the project source archive, exact upstream revisions, submodule
revisions, applied patches and locks. This is not complete Corresponding
Source; dependency sources and permission review remain open. See
[RELEASE.md](RELEASE.md). CI-generated inventory is not a legal judgment.
No release is automatically published and no third-party license changed.

## Codec additions

The release-preparation CI run 47163753146 passed, including inventory and
source recipe. 867 rows, 518 UNKNOWN license metadata entries in the
conservative lockfile/restore inventory; not an exact linked dependency
list. JPEG XL vendored build is enabled; true lossless AVIF uses libavif-sys
0.17.0 and codec-aom. Review the resolved new native codec sources, their
licenses/notices (including AOM patent license and vendored JPEG XL and
transitive native dependencies) and applicable source obligations before
release. New CI validation pending. Existing permissions questions remain.
