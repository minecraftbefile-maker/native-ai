# NativeAI 3.2.0 — GPU backend policy

- Retained Vulkan as the sole optional GPU compute backend.
- Removed NVIDIA CUDA source, build options, runtime selection, and documentation.
- Removed Apple Metal source, build options, runtime selection, and documentation.
- Simplified backend selection to `auto`, `vulkan`, and `cpu`.
- Retained native CPU kernels as the fallback when Vulkan is disabled or unavailable.
- Restricted the supported platform to Linux and removed Windows/macOS CI and setup paths.

Vulkan accelerates selected FP32 GEMM operations only. Other Transformer operations continue to execute on CPU. The project must not claim full GPU execution or hardware validation unless tested on the actual target device.
