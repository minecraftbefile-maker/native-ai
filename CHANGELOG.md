## Linux-only and Vulkan-only policy

This release is Linux-only and retains Vulkan as its sole optional GPU backend. CUDA, Metal, Windows, and macOS support paths were removed. See `GPU_BACKENDS.md` for the current supported configuration.

# NativeAI 3.2.0

NativeAI 3.2 focuses on reliable user-facing answers. Retrieval now abstains on weak lexical matches, handles common natural-language query wrappers, preserves curated answer coherence, and normalizes Arabic punctuation. Added dedicated answer-quality regression coverage.

See `CHANGELOG-3.2.md` and `QUALITY_REPORT.md`.

## GitHub preparation and portability fixes

- Corrected the main CLI version banner and added `nativeai --version`.
- Added a reproducible knowledge-database build helper; generated `.naidb` files are no longer assumed to exist in a fresh clone.
- Added Linux GitHub Actions jobs for CPU-only and Vulkan builds.
- Added explicit GPU-backend unavailable/error checks and bounded OpenMP test execution for predictable CI on small runners.
- Updated repository documentation, ignore rules, and contributor/security guidance.
- Standardized HTTP server socket handling on Linux POSIX APIs and `MSG_NOSIGNAL`.
- Explicitly report that the Windows port is not complete instead of advertising an unverified MSVC build.
