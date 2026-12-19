"""ctypes binding to the native Kestrel v4 depth API. No ORT dependency."""

import ctypes as C
from pathlib import Path

import numpy as np


class KestrelDepth:
    def __init__(self, library, model):
        self.model = None
        lib = self.lib = C.CDLL(str(Path(library).resolve()))
        P = C.c_void_p
        IntPtr = C.POINTER(C.c_int)
        lib.st_depth_load.argtypes = [C.c_char_p]
        lib.st_depth_load.restype = P
        lib.st_yolo_free.argtypes = [P]
        lib.st_yolo_free.restype = None
        lib.st_yolo_input_size.argtypes = [P, IntPtr, IntPtr]
        lib.st_depth_forward.argtypes = [P, P, C.c_size_t, P, C.c_size_t]
        lib.st_depth_counts.argtypes = [P, IntPtr, IntPtr, IntPtr]
        self.model = lib.st_depth_load(bytes(Path(model)))
        if not self.model:
            raise ValueError(f"invalid MiDaS VQF: {model}")
        w, h = C.c_int(), C.c_int()
        lib.st_yolo_input_size(self.model, C.byref(w), C.byref(h))
        self.width, self.height = w.value, h.value
        self.output = np.empty((self.height, self.width), np.float32)

    def forward(self, rgb):
        """Returns a persistent HxW buffer valid until the next forward."""
        if (
            not self.model
            or rgb.shape != (1, 3, self.height, self.width)
            or rgb.dtype != np.float32
            or not rgb.flags.c_contiguous
        ):
            raise ValueError("expected contiguous RGB NCHW float32 and a live model")
        y = self.output
        if self.lib.st_depth_forward(
            self.model, rgb.ctypes.data, rgb.size, y.ctypes.data, y.size
        ):
            raise RuntimeError("Kestrel depth failed")
        return y

    def verify_threads(self, count):
        # The Mac reference build has no OpenMP, so only one thread is valid.
        actual = (
            self.lib.omp_get_max_threads()
            if hasattr(self.lib, "omp_get_max_threads")
            else 1
        )
        if actual != count:
            raise RuntimeError(f"OpenMP requested {count}, native limit is {actual}")

    def counts(self):
        fp, q, ime = C.c_int(), C.c_int(), C.c_int()
        if self.lib.st_depth_counts(self.model, C.byref(fp), C.byref(q), C.byref(ime)):
            raise RuntimeError("unable to read backend counters")
        return {"fp32": fp.value, "q8": q.value, "ime": ime.value}

    def close(self):
        if self.model:
            self.lib.st_yolo_free(self.model)
            self.model = None

    def __del__(self):
        self.close()
