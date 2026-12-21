#!/usr/bin/env python3
# Copyright (c) Microsoft Corporation. All rights reserved.
# Copyright (c) 2026 Hygon Information Technology Co., Ltd.
# SPDX-License-Identifier: MIT
"""
Scheme-B hipc FA builder for ORT (no import of FA setup.py / torch).

- Parses _HG_EXPLICIT_SOURCES_BY_MODE from FA setup.py via ast (mode=1 fwd).
- Compiles with DTK dcc/hipcc, links libonnxruntime-multi-head-attention-hipc.so
  with -Bsymbolic, --no-undefined, -soname, and version-script (flash_hg_* only).
"""

from __future__ import annotations

import argparse
import ast
import os
import shutil
import subprocess
import sys
from pathlib import Path


def _parse_mode1_sources(setup_py: Path) -> list[str]:
    tree = ast.parse(setup_py.read_text(encoding="utf-8", errors="ignore"))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "_HG_EXPLICIT_SOURCES_BY_MODE":
                data = ast.literal_eval(node.value)
                return list(data["1"])
    raise RuntimeError(f"_HG_EXPLICIT_SOURCES_BY_MODE not found in {setup_py}")


def _collect_sources(hipc_src: Path, setup_py: Path) -> dict[str, Path]:
    if not hipc_src.is_dir():
        raise SystemExit(f"missing hipc tree: {hipc_src}")
    if not setup_py.is_file():
        raise SystemExit(f"missing setup.py: {setup_py}")

    # Preserve the forward source order and relative names, skipping duplicates.
    # Do not glob the tree: the adapter bridge would duplicate run_mha_* symbols.
    sources = {rel: hipc_src / rel for rel in _parse_mode1_sources(setup_py)}
    for source in sources.values():
        if not source.is_file():
            raise SystemExit(f"missing source {source}")
    return sources


def _resolve_compiler() -> str:
    for cand in (
        os.environ.get("FLASH_ATTN_HG_COMPILER"),
        "/opt/dtk/bin/aicc",
        "aicc",
        "/opt/dtk/bin/hipcc",
        "hipcc",
        "/opt/dtk/llvm/bin/dcc",
        "dcc",
    ):
        if not cand:
            continue
        if os.path.isabs(cand) and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No HG compiler (aicc/hipcc/dcc) found; set FLASH_ATTN_HG_COMPILER")


def _normalize_archs(gfx: str) -> list[str]:
    out = []
    for raw in gfx.replace(",", ";").split(";"):
        item = raw.strip()
        if not item:
            continue
        out.append(item if item.startswith("gfx") else f"gfx{item}")
    if not out:
        raise RuntimeError("empty GFX_VERSION")
    return out


def _arch_device_flags(archs: list[str]) -> list[str]:
    flags: list[str] = []
    for arch in archs:
        if arch in ("gfx936", "gfx938"):
            flags.extend([f"-Xarch_{arch}", "-mllvm=-support-768-vgprs=true"])
        elif arch in ("gfx928", "gfx92a", "gfx946"):
            flags.extend(
                [
                    f"-Xarch_{arch}",
                    "-mllvm=-support-512-vgprs=true",
                    f"-Xarch_{arch}",
                    "-mllvm=-co-issue-vgpr-size=256",
                ]
            )
    return flags


def _ninja_escape(path: str) -> str:
    return path.replace(" ", "$ ").replace(":", "$:")


def _parse_args() -> argparse.Namespace:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fa-src", required=True, help="FA repo root (contains setup.py)")
    ap.add_argument("--build-dir", required=True)
    ap.add_argument("--out-so", required=True, help="Final installed .so path")
    ap.add_argument(
        "--gfx",
        default=os.environ.get("ORT_FA_HIPC_GFX", "936,938"),
        help="GPU archs, e.g. 936,938 or gfx936;gfx938 (comma preferred; ';' also ok)",
    )
    ap.add_argument(
        "--version-script",
        default=str(Path(__file__).with_name("fa_hipc_exports.map")),
    )
    return ap.parse_args()


def _report_archs(archs: list[str]) -> None:
    # Scheme B sets VGPR flags per-arch (-Xarch_*), so multi-arch is OK.
    # Default/prod: gfx936+gfx938 (both 768 VGPR). Mixing 512-VGPR (928/92a/946)
    # with 768 is allowed but verify kernels if you override ORT_FA_HIPC_GFX.
    vgpr768 = {a for a in archs if a in ("gfx936", "gfx938")}
    vgpr512 = {a for a in archs if a in ("gfx928", "gfx92a", "gfx946")}
    if vgpr768 and vgpr512:
        print(
            f"WARNING: mixed VGPR families in one so: {sorted(vgpr768)} (768) + "
            f"{sorted(vgpr512)} (512); prefer ORT_FA_HIPC_GFX=936,938",
            file=sys.stderr,
        )
    print(f"hipc FA arches: {', '.join(archs)}", flush=True)


def _rocm_path() -> Path:
    return Path(os.environ.get("ROCM_PATH") or os.environ.get("ROCM_HOME") or "/opt/dtk")


def _build_flags(
    compiler: str, archs: list[str], hipc_src: Path, out_name: str, version_script: Path
) -> tuple[list[str], list[str]]:
    target_csv = ",".join(arch[3:] for arch in archs)  # _normalize_archs supplies the gfx prefix.
    defines = [
        f"-DTARGET={target_csv}",
        "-D__HIP_PLATFORM_AMD__=1",
        "-DUSE_ROCM=1",
        "-DCUDA_HAS_FP16=1",
        "-DNDEBUGING",
        "-DBUILD_C_INTERFACE",
        "-DBUILD_FA_FWD",
        "-DFP8_NO_SCALES",
    ]
    includes = [
        f"-I{_rocm_path()}/include",
        f"-I{hipc_src}/include",
        f"-I{hipc_src}/src",
        f"-I{hipc_src}",
    ]
    common = [
        "-fPIC",
        "-O3",
        "-std=c++20",
        "-ffast-math",
        "-fno-finite-math-only",
        "-fno-gpu-rdc",
    ]
    offload = [f"--offload-arch={a}" for a in archs]
    device = _arch_device_flags(archs)
    # aicc / DTK device flags (from FA setup.py compute_hg_build_descriptor).
    if "aicc" in compiler:
        device = [
            "-mcode-object-version=5",
            "-mllvm=-disable-machine-sink",
            "-mllvm=-disable-code-sink",
            "-mllvm=-amdgpu-enable-rewrite-partial-reg-uses=false",
            "-mllvm=-allow-gvn-convergent-call=true",
            "-mllvm=-disallow-uniform-vmed3-combine=true",
            "-mllvm=-hcu-pre-emit-load-store-opt=false",
            "-mllvm=-amdgpu-early-inline-all=true",
            "-mllvm=-amdgpu-function-calls=false",
            "-mllvm=-amdgpu-enable-inlineasm-sched-barrier=false",
            "--gpu-max-threads-per-block=256",
            "-mllvm=-unroll-threshold=10000",
            *device,
        ]

    compile_flags = common + device + offload + includes + defines
    # Basename drives both staged path and ELF SONAME (ORT-prefixed to avoid
    # colliding with MIGraphX libmulti-head-attention.so under /opt/dtk/lib).
    link_flags = (
        common
        + offload
        + [
            "-Wl,-Bsymbolic",
            "-Wl,--no-undefined",
            f"-Wl,-soname,{out_name}",
            f"-Wl,--version-script,{version_script}",
        ]
    )

    return compile_flags, link_flags


def _write_ninja(
    staged: Path, sources: dict[str, Path], compiler: str, compile_flags: list[str], link_flags: list[str]
) -> Path:
    obj_dir = staged.parent / "objs"
    obj_dir.mkdir(parents=True, exist_ok=True)
    objects = []
    ninja_lines = [
        "ninja_required_version = 1.3",
        "",
        "rule hg_compile",
        f"  command = {compiler} -c $in -o $out $FLAGS",
        "  description = HG compile $in",
        "",
        "rule hg_link",
        f"  command = {compiler} -shared -o $out @$out.rsp $LINK_FLAGS",
        "  rspfile = $out.rsp",
        "  rspfile_content = $in",
        "  description = HG link $out",
        "",
        f"FLAGS = {' '.join(compile_flags)}",
        f"LINK_FLAGS = {' '.join(link_flags)}",
        "",
    ]
    for rel, src in sources.items():
        # Unique object path from relative source (stems alone collide across dirs).
        obj = obj_dir / (rel.replace("/", "_") + ".o")
        obj.parent.mkdir(parents=True, exist_ok=True)
        objects.append(obj)
        ninja_lines.append(f"build {_ninja_escape(str(obj))}: hg_compile {_ninja_escape(str(src))}")
    ninja_lines.append(
        f"build {_ninja_escape(str(staged))}: hg_link " + " ".join(_ninja_escape(str(o)) for o in objects)
    )
    ninja_lines.append("")

    ninja_path = staged.parent / "build_ort_hipc.ninja"
    ninja_path.write_text("\n".join(ninja_lines), encoding="utf-8")
    return ninja_path


def main() -> int:
    args = _parse_args()
    fa_src = Path(args.fa_src).resolve()
    hipc_src = fa_src / "csrc" / "flash_attn_hipc"
    sources = _collect_sources(hipc_src, fa_src / "setup.py")
    compiler = _resolve_compiler()
    archs = _normalize_archs(args.gfx)
    _report_archs(archs)

    build_dir = Path(args.build_dir).resolve()
    out_name = Path(args.out_so).name or "libonnxruntime-multi-head-attention-hipc.so"
    staged = build_dir / out_name
    compile_flags, link_flags = _build_flags(compiler, archs, hipc_src, out_name, Path(args.version_script).resolve())
    ninja_path = _write_ninja(staged, sources, compiler, compile_flags, link_flags)

    ninja = shutil.which("ninja")
    if not ninja:
        raise SystemExit("ninja not found in PATH")
    jobs = os.environ.get("MAX_JOBS") or str(max(1, (os.cpu_count() or 2) // 2))
    print(
        f"FlashAttention hipc: compiler={compiler} gfx={archs} sources={len(sources)} out={staged}",
        flush=True,
    )
    command = [ninja, "-f", str(ninja_path), "-C", str(build_dir), "-j", jobs]
    # A standalone DTK build has no outer CMake launcher to handle failed recipes.
    hcu = os.environ.get("ORT_HCU_BUILD")
    if hcu == "1" or (hcu is None and (_rocm_path() / ".dtk_version").is_file()):
        log_wrapper = Path(__file__).resolve().parents[2] / "tools" / "ci_build" / "hcu_build.sh"
        result = subprocess.run(["bash", str(log_wrapper), *command], check=False)
        if result.returncode:
            return result.returncode
    else:
        subprocess.check_call(command)

    out_so = Path(args.out_so).resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)
    if out_so != staged.resolve():
        shutil.copy2(staged, out_so)
    print(f"FlashAttention hipc: installed {out_so}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
