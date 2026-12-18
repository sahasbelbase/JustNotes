"""Load llama.cpp's CPU code before the first model, for builds that keep it in separate per-CPU libraries.

A llama-cpp-python built with GGML_BACKEND_DL + GGML_CPU_ALL_VARIANTS (the Windows build that runs on any x86 CPU:
the ready-made Windows wheel assumes AVX-512 and crashes with "illegal instruction" on most laptops, such as an
Intel Core 7 150U) ships ggml-cpu-<cpu>.dll files and loads none of them by itself: every model then fails with
"no backends are loaded". This asks llama.cpp to load the best one for this CPU. Builds with the CPU code built in
(the macOS wheels) have no such files, and nothing is done.
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path

_lock = threading.Lock()
_done = False


def _ggml_name() -> str:
    if os.name == "nt":
        return "ggml.dll"
    return "libggml.dylib" if sys.platform == "darwin" else "libggml.so"


def variant_dirs(lib: Path) -> list:
    """Folders holding per-CPU libraries: next to llama.cpp's own, or site-packages/bin where pip puts them, or
    next to the packaged app."""
    dirs = [lib, lib.parent.parent / "bin"]
    if getattr(sys, "frozen", False):
        dirs.append(Path(sys.executable).parent)
    return [d for d in dirs if d.is_dir() and any(d.glob("*ggml-cpu*"))]


def load_cpu_backends() -> None:
    global _done
    with _lock:
        if _done:
            return
        _done = True
        try:
            import llama_cpp

            lib = Path(llama_cpp.__file__).parent / "lib"
            dirs = variant_dirs(lib)
            if not dirs or not (lib / _ggml_name()).exists():
                return
            ggml = ctypes.CDLL(str(lib / _ggml_name()))
            load = getattr(ggml, "ggml_backend_load_all_from_path", None)
            if load is None:
                return
            load.argtypes = [ctypes.c_char_p]
            load.restype = None
            load(str(dirs[0]).encode())
        except Exception as e:  # never stop the app over this: the model load reports its own error
            print(f"[llama] CPU backends: {e}", file=sys.stderr)
