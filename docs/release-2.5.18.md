# Wizza Engine v2.5.18

- Fixed Qwen4 multi-GPU Remote Cache routing that could return empty or truncated answers. Thanks to granolapunx for [PR #17](https://github.com/siriwiz/wizza-engine/pull/17).
- Added CUDA tests for top-8 and top-10 token layouts and a compatibility check for older workers.
- Added a [native build workflow and draft source notes](provenance.md).

Rebuild the native workers when updating from source. The server keeps helper caches enabled when a worker lacks the new routing flag and skips the unsafe optimized copy. The fix leaves generation limits and sampling settings unchanged.

Run `bash build-linux.sh --verify` on a supported Linux GPU. For an existing CMake build, build and run `check_remote_routing` for each geometry. The test uses one GPU to exercise the production reduction, mask and copy logic for all window widths, including full windows and nonzero offsets. A separate two-card inference run is needed to verify cross-device transport.
