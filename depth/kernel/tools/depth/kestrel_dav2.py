"""Native Kestrel DA V2 binding. Input is normalized float32 HWC with RGB order."""

import ctypes as C
from pathlib import Path

import numpy as np


class Dav2:
    def __init__(self, library, model):
        self.obj = None
        lib = self.lib = C.CDLL(str(Path(library).resolve()))
        ptr = C.c_void_p
        lib.st_dav2_load.argtypes = [C.c_char_p]
        lib.st_dav2_load.restype = ptr
        lib.st_dav2_size.argtypes = [ptr, C.POINTER(C.c_int), C.POINTER(C.c_int)]
        lib.st_dav2_stats.argtypes = [ptr, C.POINTER(C.c_double), C.c_size_t]
        lib.st_dav2_forward.argtypes = [ptr, ptr, C.c_size_t, ptr, C.c_size_t]
        lib.st_dav2_free.argtypes = [ptr]
        lib.st_dav2_free.restype = None
        self.obj = lib.st_dav2_load(bytes(Path(model)))
        w, h = C.c_int(), C.c_int()
        if not self.obj or lib.st_dav2_size(self.obj, C.byref(w), C.byref(h)):
            raise ValueError("invalid Kestrel DA V2 VQF")
        self.width, self.height = w.value, h.value
        self.out = np.empty((self.height, self.width), np.float32)

    def forward(self, x):
        if (
            not self.obj
            or x.shape != (self.height, self.width, 3)
            or x.dtype != np.float32
            or not x.flags.c_contiguous
        ):
            raise ValueError(
                "requires a live model and contiguous normalized HWC RGB float32 input"
            )
        if self.lib.st_dav2_forward(
            self.obj, x.ctypes.data, x.size, self.out.ctypes.data, self.out.size
        ):
            raise RuntimeError("DA V2 native execution failed")
        return self.out

    def stats(self):
        v = (C.c_double * 7)()
        if self.lib.st_dav2_stats(self.obj, v, len(v)):
            raise ValueError("invalid model")
        return dict(
            zip(
                (
                    "q8",
                    "ime",
                    "fp32",
                    "encoder_ms",
                    "attention_ms",
                    "head_ms",
                    "attention_ime",
                ),
                v,
            )
        )

    def verify_threads(self, count):
        actual = (
            self.lib.omp_get_max_threads()
            if hasattr(self.lib, "omp_get_max_threads")
            else 1
        )
        if actual != count:
            raise RuntimeError(f"OpenMP requested {count}, got {actual}")

    def counts(self):
        s = self.stats()
        return {k: int(s[k]) for k in ("q8", "ime", "fp32", "attention_ime")}

    def close(self):
        if self.obj:
            self.lib.st_dav2_free(self.obj)
            self.obj = None

    def __del__(self):
        self.close()
