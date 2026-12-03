# First experimental release procedure

Target: v0.1.0-zluda-alpha (proposed), Linux x86-64 gfx1010. The project
remains GNU GPL v3. Use only a tested CI commit, never a local developer
binary. No automatic release creation.

## Technical gate
- Build job green; static Protobuf loader and archive roundtrip passed.
- Download test candidate and verify inner SHA256SUMS.
- Install on actual supported GPU; record exact commit and results.
- Review dependency-inventory/dependencies.tsv and review-needed.json.
  These are conservative restore/lockfile inventories, not precise SBOMs.
- Review ELF dependencies, notices, exact source recipe and resolved locks.
- Confirm upstream rights for all compiled code and any redistribution
  terms. Provide applicable complete Corresponding Source and notices.
  The source-recipe directory alone is not complete Corresponding Source.
- Keep AMD/NVIDIA runtime and models as separate upstream downloads.
- Do not treat the Actions upload opt-in as a license determination.

## Release assets (after review and hardware test)
Extract the successful Actions ZIP. Keep the candidate contents together
(including install.sh, tools/zluda/cuda-linux-x64.lock, LICENSE, source
recipe and dependency records). Attach a single archive of the directory,
SHA256SUMS for the outer archive, and applicable complete source/notice
materials to a draft release targeting the tested experimental commit.
Verify the download and installation before publishing. Do not modify
the upstream deploy workflow or reuse an upstream Windows/NVIDIA tag.

Suggested notes:
- AMD Radeon RX 5700 XT (gfx1010), CachyOS x86-64 tested.
- Ubuntu 24.04 build; other GPU architectures/distributions not certified.
- No compilers required for binary installation. Runtime prerequisites
  and substantial storage remain necessary. Models downloaded by default.
- No automatic AMD updater yet; install upgrades into a fresh prefix.
- No guarantee that arbitrary ONNX models will work.
