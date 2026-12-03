# Native alignment helper

CUTTO Local Transcript ships the existing WhisperX native postprocessor at commit
`f90ca29488d52c9d73306410f7f1645f1e16e748`. Its acoustic inference is disabled.
The Python package supplies FP32 ONNX emissions through `clean_segment`,
`align_emission_post` and `align_assemble`. No alignment algorithm is rewritten.

The package contains CPython 3.13 binaries for macOS ARM64
(minimum macOS 13) and Windows x64. The wheel carries both binaries as data.
The loader selects the binary for the running platform and verifies its SHA-256
before loading it. The model bundle contains data files.

## Rebuild

Run commands from the repository root. Use an isolated CPython 3.13 environment
with CMake 3.31.6 and pybind11 2.13.6. These are build tools, not application
runtime dependencies. Use a fresh build directory for every target/ABI.

Download the three dependency archives from the exact URLs in
`src/cutto_local_transcript/data/native_alignment/manifest.json`, naming them
`nlohmann_json.tar.gz`, `SQLiteCpp.tar.gz` and `utf8proc.tar.gz`. The build helper
checks SHA256 before extraction and uses the bundled, unmodified source subset.
No network access is required during configuration or compilation.

```sh
python tools/rebuild_native_alignment.py \
  --archives /absolute/path/to/archives \
  --build-directory /absolute/path/to/fresh-build \
  --output-directory /absolute/path/to/rebuilt-binaries \
  --cmake /absolute/path/to/cmake \
  --pybind11-directory /absolute/path/to/pybind11/share/cmake/pybind11 \
  --target darwin-arm64 \
  --cmake-argument=-DCMAKE_OSX_DEPLOYMENT_TARGET=13.0
```

The Windows binary was cross-compiled on macOS with the previously validated
Zig 0.15.2 (Clang 20.1.2) toolchain, target `x86_64-windows-gnu`, using the
CPython 3.13.16 x64 `include/` and `libs/python313.lib` from a Windows
installation. Extract the SDK using platform-native directory separators.
Set `ZIG_GLOBAL_CACHE_DIR` to an owned writable directory. Run the same command
with `--target win32-amd64` in place of the macOS target and deployment flag.
Pass each additional CMake option using `--cmake-argument=<option>`.

```text
-DCMAKE_TOOLCHAIN_FILE=/absolute/path/to/windows-zig-toolchain.cmake
-DPYBIND11_FINDPYTHON=OFF
-DPYBIND11_PYTHONLIBS_OVERWRITE=OFF
-DPYBIND11_PYTHON_VERSION=3.13
-DPYTHON_EXECUTABLE=/absolute/path/to/host/python3.13
-DPYTHON_INCLUDE_DIR=/absolute/path/to/windows-python/include
-DPYTHON_INCLUDE_DIRS=/absolute/path/to/windows-python/include
-DPYTHON_LIBRARY=/absolute/path/to/windows-python/libs/python313.lib
-DPYTHON_MODULE_EXTENSION=.pyd
-DCMAKE_CXX_FLAGS_RELEASE=-O3 -DNDEBUG
-DCMAKE_C_FLAGS_RELEASE=-O3 -DNDEBUG
```

The toolchain sets `CMAKE_SYSTEM_NAME=Windows`,
`CMAKE_SYSTEM_PROCESSOR=AMD64`, `CMAKE_C_COMPILER=zig;cc;-target;x86_64-windows-gnu`,
`CMAKE_CXX_COMPILER=zig;c++;-target;x86_64-windows-gnu`, and
`CMAKE_TRY_COMPILE_TARGET_TYPE=STATIC_LIBRARY`. Set `CMAKE_AR` and
`CMAKE_RANLIB` to small executable wrappers invoking `zig ar "$@"` and
`zig ranlib "$@"`. Keep the Zig executable path absolute. Native Windows
builds with a compiler supporting the upstream CMake project may use the
ordinary native-Python configuration, but were not the retained build path.

After rebuilding, inspect the architecture/import table, run actual CPython
3.13 import and same-emissions EN/RU parity on the target host, and update the
binary hash/provenance in the manifest. The retained 2026-11-06 postprocessing checks matched the prior CPython 3.11
baseline on both platforms for all 366 English and 328 Russian words. Run
`cutto-transcribe doctor` on each target after installing the rebuilt wheel.

## Redistribution

`src/cutto_local_transcript/data/native_alignment/notices/` retains the upstream BSD-2-Clause
notice and notices for pybind11, nlohmann JSON, SQLiteCpp, SQLite, utf8proc and
Unicode. The Moses abbreviation data is identified by upstream as LGPL-2.1. The full license and unmodified corresponding data are included. The compact
`source.tar.gz` includes the exact native source, adapter, CMake files and
embedded Moses data, enabling inspection and rebuilding without private media.
The manifest pins the dependency source archive URLs and hashes.
