# NativeAI 3.2.0 — Linux/Vulkan release audit

Audit date: 2026-11-26

## Implemented release policy

- Supported operating system: Linux only. CMake rejects other operating systems.
- GPU backend: Vulkan only, optional at configure time.
- NVIDIA CUDA and Apple Metal implementation files and build options have been removed.
- Windows/macOS setup scripts, CMake presets, and CI jobs have been removed.
- CPU kernels remain available in every build and provide the fallback when Vulkan is disabled or unavailable.
- Runtime device policy accepts only `auto`, `vulkan`, and `cpu`.
- License: GNU GPL-3.0-only.

## Verified in this environment

- Clean Linux CMake Release configure completed.
- All project targets built successfully with GCC 14.2 and two build workers.
- CTest: **24/24 passed**.
- `nativeai --version` reports `NativeAI 3.2.0`.
- `nativeai-gpu-info` reports `CPU; Vulkan: not compiled` in the CPU-only build.
- CMake exposes only `linux-cpu-release` and `linux-vulkan-release` presets.
- Linux setup script is executable and requests consent before package installation/elevation.
- Removed CUDA and Metal backend names are rejected by the backend-selection regression test.

## Not verified in this environment

- Vulkan-enabled compilation and execution: Vulkan development headers and `glslc` are absent in this container. Installing the system packages timed out, so no Vulkan build or hardware result is claimed.
- Physical GPU performance and compatibility: not tested on a target Linux GPU/driver.
- GitHub Actions: workflow has been configured but has not yet run on the destination repository.

## Publication blockers

- Confirm redistribution rights for bundled training data and checkpoints.
- Supply the target GitHub repository URL/name.
- Run both Linux CI jobs after pushing and inspect their results.
- Create and review the initial Git commit before pushing.
