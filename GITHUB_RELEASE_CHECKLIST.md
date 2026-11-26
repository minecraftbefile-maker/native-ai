# NativeAI 3.2.0 — GitHub publication checklist

- [x] Linux-only platform policy enforced by CMake.
- [x] Windows and macOS setup/preset/CI paths removed.
- [x] NVIDIA CUDA implementation and build option removed.
- [x] Apple Metal implementation and build option removed.
- [x] Vulkan retained as the only optional GPU backend.
- [x] Native CPU kernels retained as the fallback.
- [x] Runtime backend selection limited to `auto`, `vulkan`, and `cpu`.
- [x] Linux CPU and Linux Vulkan GitHub Actions jobs configured.
- [x] Linux interactive setup script supports optional Vulkan dependencies with explicit consent.
- [x] GPL-3.0-only license retained.
- [x] Clean Linux CPU Release build completed; CTest 24/24 passed.
- [ ] Run a Vulkan-enabled build and test on a Linux Vulkan environment (SDK unavailable in this container).
- [ ] Review dataset/checkpoint redistribution rights.
- [ ] Confirm target GitHub repository URL/name.
- [ ] Create initial Git commit and push `main`.
