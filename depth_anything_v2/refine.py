import ctypes as ct
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import torch as t


@lru_cache(maxsize=1)
def fastkernel():
    major, minor = t.cuda.get_device_capability()
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp) / "step.so"
        subprocess.run(
            [
                "nvcc",
                "-O3",
                f"-arch=sm_{major}{minor}",
                "-std=c++17",
                "--shared",
                "-Xcompiler=-fPIC",
                str(Path(__file__).with_name("step.cu")),
                "-o",
                str(lib),
            ],
            check=True,
        )
        fn = ct.CDLL(str(lib)).run
        fn.restype = None
        fn.argtypes = [ct.c_int, ct.c_int] + [ct.c_void_p] * 6 + [ct.c_int, ct.c_void_p]
        return fn
