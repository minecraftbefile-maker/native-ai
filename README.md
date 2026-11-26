# NativeAI 3.2.0

NativeAI is a native C++20 machine-learning and knowledge-engineering project. It contains a retrieval assistant, an independently trained decoder-only Transformer, native tokenization/checkpoint tools, and CPU compute kernels. Its neural language models are experimental; the included small checkpoints are not general-purpose conversational models.

## Platform policy

**This release supports Linux only.** CMake deliberately rejects Windows, macOS, and other operating systems. The supported build path, setup scripts, CI, and documentation target Linux distributions. Windows and Apple platform backends and packaging have been removed from this release.

## Highlights

- Native C++20 implementation; no Python, PyTorch, TensorFlow, or external ML framework is required to build or run the engine.
- Decoder-only Transformer with training, evaluation, checkpoint save/resume, token sampling, and native byte-level BPE support.
- Separate JSONL knowledge ingestion, retrieval, search, and interactive CLI.
- CPU FP32 matrix kernels with optional OpenMP.
- Optional **Vulkan compute** acceleration for selected FP32 GEMM operations on Linux GPUs; native CPU kernels remain the fallback.
- Optional GGUF metadata/tensor inspection utilities. NativeAI's own `.naigpt` checkpoints remain its native training format.

## Requirements

- Linux (Ubuntu 22.04/24.04 or a compatible distribution recommended).
- CMake 3.16 or newer.
- GCC 10+ or Clang 12+ with C++20 support.
- Git and Bash for the full test suite.
- `jq` for the dataset-integrity test.
- Optional OpenMP (automatically detected).
- Optional Vulkan: Vulkan loader/development headers, a compatible Vulkan driver, and `glslc`.

## Setup and build

On Debian/Ubuntu:

```bash
./scripts/setup.sh
```

The setup script checks for CMake and a C++ compiler. It asks before using `sudo` to install missing packages. It does not request administrator privileges when the required tools are already installed. `jq` is optional and separately consented to.

Manual CPU-only build:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_ENABLE_VULKAN=OFF
cmake --build build --parallel 2
ctest --test-dir build --output-on-failure
```

On a low-memory computer, keep build parallelism at `2` or lower. `NATIVEAI_NATIVE_ARCH` is OFF by default so binaries remain portable across Linux CPUs.

## Vulkan acceleration (Linux only)

Vulkan is the **only GPU backend** in this release. CUDA and Apple Metal support have been removed. Vulkan is optional; CPU-only operation remains supported.

Install Vulkan development tools and `glslc` using your Linux distribution's package manager. On Ubuntu:

```bash
sudo apt update
sudo apt install build-essential cmake libvulkan-dev mesa-vulkan-drivers glslc
```

Build with Vulkan:

```bash
cmake -S . -B build-vulkan -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_ENABLE_VULKAN=ON
cmake --build build-vulkan --parallel 2
./build-vulkan/nativeai-gpu-info
```

Select the compute backend:

```bash
# Automatically use Vulkan when compiled and available; otherwise CPU
NATIVEAI_DEVICE=auto ./build-vulkan/nativeai-gpt-run model.naigpt generate 'Hello' 64

# Require Vulkan; an unavailable backend reports an error and the caller uses CPU fallback
NATIVEAI_DEVICE=vulkan ./build-vulkan/nativeai-gpt-run model.naigpt generate 'Hello' 64

# Force CPU execution
NATIVEAI_DEVICE=cpu ./build/nativeai-gpt-run model.naigpt generate 'Hello' 64
```

Vulkan currently accelerates selected FP32 dense matrix multiplication operations. Attention softmax, normalization, optimizer updates, tokenization, and data loading still execute on CPU. `auto` selects Vulkan if it is compiled and a compute device is available, otherwise NativeAI uses CPU kernels.

## Run the knowledge assistant

The database is generated locally from the checked-in JSONL corpus; generated `.naidb` files are intentionally not committed.

```bash
./scripts/build_knowledge.sh
./build/nativeai --version
./build/nativeai stats knowledge/nativeai-core-knowledge.naidb
./build/nativeai ask knowledge/nativeai-core-knowledge.naidb \
  'How many planets are in the Solar System?'
./build/nativeai chat knowledge/nativeai-core-knowledge.naidb
```

The retrieval engine can only answer from the records you ingest. Unsupported questions should receive an explicit uncertainty response rather than a fabricated fact.

## Train and run a NativeAI Transformer

A small English training/validation corpus and experimental checkpoints are included for reproducibility. To train a new checkpoint:

```bash
./scripts/train_language_model_en.sh models/pretraining-en/my-model.naigpt
```

To generate text:

```bash
./build/nativeai-gpt-run \
  models/pretraining-en/nativeai-en-qa-2L128-vocab512-2ep.naigpt \
  generate 'User: What is astronomy? Assistant:' 64 0.2 16 0.9 1.05 42
```

Generation is autoregressive Transformer inference, not retrieval. The included small checkpoints are research baselines and are **not** coherent general-purpose chat models. See `MODEL_CARD.md`, `KNOWLEDGE_MODEL.md`, and the report alongside the pretraining checkpoint.

## Tests

```bash
OMP_NUM_THREADS=1 ctest --test-dir build --output-on-failure
```

The suite covers retrieval quality, dataset integrity, CPU kernels, Transformer training/evaluation, BPE tokenization, checkpoint integrity/resume, generation sampling, Vulkan backend selection, and CLI version reporting. GitHub Actions builds and tests both the Linux CPU-only configuration and the Linux Vulkan configuration.

## Project structure

```text
include/       Public C++ headers
src/           NativeAI engines, CLI tools, and Vulkan backend
shaders/       Vulkan compute shaders
data/         Curated JSONL training and validation data
models/        Experimental native checkpoints and model reports
scripts/       Linux setup, build, and training helpers
tests/         C++ and Bash regression tests
knowledge/     Generated local retrieval databases (ignored by Git)
```

## Current limitations

- Linux is the only supported operating system for this release.
- Neural language quality is experimental; the small included corpora are not sufficient for broad language competence.
- Vulkan acceleration currently covers selected FP32 GEMM operations, not the entire Transformer execution graph.
- Vulkan compilation requires the Linux Vulkan development package and `glslc`; actual acceleration requires a working Vulkan driver/device. CPU fallback remains available.
- Large-scale distributed training, production serving, and a production-ready conversational model are not claimed.

## Project documents

- [Changelog](CHANGELOG.md)
- [Quality report](QUALITY_REPORT.md)
- [Vulkan backend guide](GPU_BACKENDS.md)
- [Model card](MODEL_CARD.md)
- [Knowledge model experiment](KNOWLEDGE_MODEL.md)
- [Data sources and limitations](data/SOURCES.md)

## License

NativeAI is licensed under the **GNU General Public License v3.0 only** (SPDX: `GPL-3.0-only`). See `LICENSE` for the complete license text. When distributing copies or modified versions, comply with GPL-3.0, including preserving applicable notices, providing corresponding source code, and licensing covered derivative works under GPL-3.0.
