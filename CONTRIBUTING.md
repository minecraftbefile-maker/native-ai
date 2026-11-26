# Contributing to NativeAI

Thanks for considering a contribution.

1. Open an issue for substantial changes so the intended behavior can be discussed first.
2. Keep the core runtime and training implementation in native C++20. Do not add a mandatory Python, PyTorch, or TensorFlow runtime dependency.
3. Keep retrieval behavior and Transformer generation clearly separated in code, tests, and documentation.
4. Add regression tests for bug fixes and new behavior.
5. Build with CMake and run `OMP_NUM_THREADS=1 ctest --test-dir build --output-on-failure` before submitting a pull request.
6. For GPU changes, document the required SDK and hardware. Do not claim a backend was tested on hardware unless it was actually run there.
7. Keep training/validation splits disjoint and record data sources and usage restrictions.

Please do not submit secrets, API keys, personal data, or datasets without clear redistribution rights.
