#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
missing=()
command -v cmake >/dev/null 2>&1 || missing+=(cmake)
command -v c++ >/dev/null 2>&1 || missing+=(build-essential)

install_apt_packages() {
  local packages=("$@")
  command -v apt-get >/dev/null 2>&1 || {
    echo "Automatic package installation is supported only on Debian/Ubuntu. Install manually: ${packages[*]}" >&2
    return 1
  }
  command -v sudo >/dev/null 2>&1 || {
    echo "sudo is required to install system packages. Install manually: ${packages[*]}" >&2
    return 1
  }
  sudo -v
  sudo apt-get update
  sudo apt-get install -y "${packages[@]}"
}

if ((${#missing[@]})); then
  echo "Missing build prerequisites: ${missing[*]}"
  read -r -p "Install CMake and C++ build tools using administrator privileges? [y/N] " answer
  case "$answer" in
    y|Y|yes|YES) install_apt_packages cmake build-essential ;;
    *) echo "Installation cancelled. Install cmake and build-essential, then rerun."; exit 2 ;;
  esac
fi

if ! command -v jq >/dev/null 2>&1; then
  echo "jq is optional but recommended for the complete dataset-integrity test."
  read -r -p "Install jq? [y/N] " answer
  case "$answer" in y|Y|yes|YES) install_apt_packages jq ;; esac
fi

vulkan=OFF
read -r -p "Build with optional Vulkan GPU acceleration? Requires Vulkan driver/development files and glslc. [y/N] " answer
case "$answer" in
  y|Y|yes|YES)
    if ! pkg-config --exists vulkan 2>/dev/null || ! command -v glslc >/dev/null 2>&1; then
      echo "Vulkan development files or glslc are missing."
      read -r -p "Install libvulkan-dev, mesa-vulkan-drivers and glslc? [y/N] " install_answer
      case "$install_answer" in
        y|Y|yes|YES) install_apt_packages libvulkan-dev mesa-vulkan-drivers glslc ;;
        *) echo "Vulkan build cancelled; continuing with CPU-only build." ;;
      esac
    fi
    if pkg-config --exists vulkan 2>/dev/null && command -v glslc >/dev/null 2>&1; then
      vulkan=ON
    else
      echo "Vulkan prerequisites are still unavailable; selecting CPU-only build."
    fi
    ;;
esac

cmake -S "$ROOT" -B "$ROOT/build" -DCMAKE_BUILD_TYPE=Release \
  -DNATIVEAI_USE_OPENMP=ON -DNATIVEAI_ENABLE_VULKAN="$vulkan"
cmake --build "$ROOT/build" --parallel 2
ctest --test-dir "$ROOT/build" --output-on-failure
