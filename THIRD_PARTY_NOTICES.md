# HCU source and dependency notices

This supplement identifies the sources used by the HCU build. See the
“FlashAttention” section of [ThirdPartyNotices.txt](ThirdPartyNotices.txt)
for the upstream license.

## ONNX Runtime sources

The upstream base is [microsoft/onnxruntime at v1.22.2](https://github.com/microsoft/onnxruntime/tree/5630b081cd25e4eccc7516a652ff956e51676794)
(`5630b081cd25e4eccc7516a652ff956e51676794`, [MIT](LICENSE)).

* `hcu/Linux/Release/hip_generated/onnxruntime/` contains a snapshot of HIP sources
  generated from `onnxruntime/core/providers/cuda/` and
  `onnxruntime/contrib_ops/cuda/`. The rules in `cmake/onnxruntime_rocm_hipify.cmake`
  use `tools/ci_build/amd_hipify.py` and `tools/ci_build/hipify-perl` to translate
  the CUDA paths and code to ROCm. Source notices are retained in the outputs.
  Make changes to the inputs or conversion rules and regenerate in the build tree.
  Refresh the snapshot from the HCU build tree's `hip_generated/onnxruntime/`
  directory before packaging so that the installer uses the same HIP sources.
* `onnxruntime/core/providers/rocm/rocm_fwd.h` corresponds to the HIP translation
  of `onnxruntime/core/providers/cuda/cuda_fwd.h`.
* `onnxruntime/core/providers/rocm/rocm_nhwc_kernels.{cc,h}` adapt the upstream
  `cuda/cuda_nhwc_kernels.{cc,h}` files for ROCm GridSample registration,
  including FP16. The Microsoft and NVIDIA notices apply.

## Offline build archives

`cmake/onnxruntimefiles_v1_22_2.tar.gz` bundles 14 unmodified dependency
archives. Their SHA-1 checksums match the upstream
[dependency manifest](https://github.com/microsoft/onnxruntime/blob/5630b081cd25e4eccc7516a652ff956e51676794/cmake/deps.txt),
which lists the source URLs and revisions. The local manifest uses file URLs
for these archives.

`cmake/external/onnxruntimefile.tar.gz` contains the following snapshots under
`onnxruntimefile/`. The revisions come from the [ONNX Runtime v1.22.2 external
tree](https://github.com/microsoft/onnxruntime/tree/5630b081cd25e4eccc7516a652ff956e51676794/cmake/external)
and ONNX's nested pybind11 submodule. Tracked files and executable bits match
those revisions. Each checkout also contains a Git submodule pointer (`.git`).
The original license files are included in the respective directories.
This Linux build archive omits the upstream Windows patch utilities.

| Archive directory | Source and revision | License |
| --- | --- | --- |
| `onnx/` | [ONNX 1.17.0](https://github.com/onnx/onnx/tree/b8baa8446686496da4cc8fda09f2b6fe65c2a02c) · `b8baa8446686496da4cc8fda09f2b6fe65c2a02c` | Apache-2.0; see also `onnx/LICENSES/` for individual files |
| `onnx/third_party/pybind11/` | [pybind11 2.12.0](https://github.com/pybind/pybind11/tree/3e9dfa2866941655c56877882565e7577de6fc7b) · `3e9dfa2866941655c56877882565e7577de6fc7b` | BSD-3-Clause |
| `emsdk/` | [Emscripten SDK 4.0.4](https://github.com/emscripten-core/emsdk/tree/074211759c17c646164d3271ca1d155cc174f78e) · `074211759c17c646164d3271ca1d155cc174f78e` | MIT |
| `libprotobuf-mutator/` | [libprotobuf-mutator](https://github.com/google/libprotobuf-mutator/tree/7a2ed51a6b682a83e345ff49fc4cfd7ca47550db) · `7a2ed51a6b682a83e345ff49fc4cfd7ca47550db` | Apache-2.0 |

## ROCm FlashAttention dependencies

The ROCm build fetches the following repository from `cmake/deps.txt` without submodules.

| Dependency and repository | Pinned commit | License | Build source directory |
| --- | --- | --- | --- |
| `flash_attention_hipc`, [HYGON-AI/flash-attention-das](https://github.com/HYGON-AI/flash-attention-das/tree/ab3976747404444a6facb2b74c354a9ffbe04475) | `ab3976747404444a6facb2b74c354a9ffbe04475` | BSD-3-Clause | `_deps/flash_attention_hipc-src/` |

The HIPC sources in `csrc/flash_attn_hipc/` derive from FlashAttention by Tri Dao
and contributors. Copyright (c) 2024-2026 Hygon Information Technology Co., Ltd.
applies to Hygon's contributions; see the [upstream notice](https://github.com/HYGON-AI/flash-attention-das/blob/ab3976747404444a6facb2b74c354a9ffbe04475/NOTICE).
`cmake/external/build_fa_hipc.py` builds the forward kernels with a linker version script.

## Upstream image and test assets

The following notices apply to the indicated assets separately from the
ONNX Runtime source license.

| Upstream notice | Scope and terms stated in the notice |
| --- | --- |
| `dockerfiles/LICENSE-IMAGE.txt` | The covered image is restricted to Microsoft Azure Services and subject to the referenced Azure agreement. |
| `winml/test/collateral/images/LICENSE.md` | Fish images adapted from [Tinca tinca.jpeg](https://commons.wikimedia.org/wiki/File:Tinca_tinca.jpeg) by Dezidor, [CC BY 3.0 Unported](https://creativecommons.org/licenses/by/3.0/). |

The WinML quantization scenarios use synthetic convolution weights generated
by `winml/test/scenario/models/generate_dequantize.py` under the repository's
MIT license. No pretrained weights are used in these two fixtures.
