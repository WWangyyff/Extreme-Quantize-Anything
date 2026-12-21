#!/usr/bin/env bash
# Some CUDA PyTorch wheels load libtorch_cuda_linalg.so by name.
set -euo pipefail
PY=${PYTHON:-python}
LIB=$("$PY" -c 'from pathlib import Path; import torch; print(Path(torch.__file__).parent / "lib")')
export LD_LIBRARY_PATH="$LIB${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-6}
exec "$PY" -m g1quant quantize "$@"
