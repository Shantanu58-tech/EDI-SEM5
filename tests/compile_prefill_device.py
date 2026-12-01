"""Compile the strict CUDA device code offline with NVIDIA NVRTC 13.5."""

import argparse
import ctypes as c
import os
from pathlib import Path
from tempfile import TemporaryDirectory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("nvrtc_library", type=Path, help="path to the NVRTC DLL or shared library")
    parser.add_argument("--include", type=Path, action="append", default=[],
                        help="CUDA runtime, CRT, or CCCL include directory")
    args = parser.parse_args()
    library = args.nvrtc_library.resolve()
    if os.name == "nt":
        dll_directory = os.add_dll_directory(str(library.parent))
    else:
        dll_directory = None
    try:
        compile_device(library, args.include)
    finally:
        if dll_directory is not None:
            dll_directory.close()


def compile_device(library, includes):
    nvrtc = c.CDLL(str(library))
    version = (c.c_int(), c.c_int())
    assert nvrtc.nvrtcVersion(*(c.byref(part) for part in version)) == 0
    print(f"NVRTC {version[0].value}.{version[1].value}")
    path = Path(__file__).resolve().parents[1] / "cuda_ext/prefill_kernel.cu"
    source = path.read_text(encoding="utf-8")
    begin = source.index("namespace {")
    launch = source.index("\nvoid launch", begin)
    end = source.rindex("\ntemplate <", begin, launch)
    device = "#include <cuda_fp16.h>\n#include <math_constants.h>\n#include <mma.h>\n"
    device += source[begin:end] + "}\n"

    program = c.c_void_p()
    status = nvrtc.nvrtcCreateProgram(c.byref(program), device.encode(), b"prefill_device.cu",
                                      0, None, None)
    if status:
        raise RuntimeError(f"nvrtcCreateProgram failed ({status})")
    try:
        for e, query_tiles in ((32, 1), (64, 1), (128, 1), (128, 2)):
            for causal in ("false", "true"):
                name = f"strict_prefill_kernel<{e}, {causal}, {query_tiles}>".encode()
                if nvrtc.nvrtcAddNameExpression(program, name):
                    raise RuntimeError(f"Could not register {name!r}")
        with TemporaryDirectory() as headers:
            flags = [b"--std=c++17", b"--gpu-architecture=sm_75", b"--ptxas-options=-v"]
            if includes:
                flags.extend(f"--include-path={path.resolve()}".encode() for path in includes)
            else:
                flags.append(f"--use-bundled-headers={headers}".encode())
            status = nvrtc.nvrtcCompileProgram(program, len(flags), (c.c_char_p * len(flags))(*flags))
            size = c.c_size_t()
            nvrtc.nvrtcGetProgramLogSize(program, c.byref(size))
            log = c.create_string_buffer(size.value)
            nvrtc.nvrtcGetProgramLog(program, log)
            print(log.value.decode(errors="replace"))
            if status:
                raise RuntimeError(f"nvrtcCompileProgram failed ({status})")
            if nvrtc.nvrtcGetCUBINSize(program, c.byref(size)) or not size.value:
                raise RuntimeError("NVRTC emitted no CUDA binary")
            print(f"PASS: eight strict prefill specializations compiled to sm_75 ({size.value} bytes).")
    finally:
        nvrtc.nvrtcDestroyProgram(c.byref(program))


if __name__ == "__main__":
    main()
