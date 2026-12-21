#!/bin/sh
set -eu
cd "$(dirname "$0")"
# No -mcpu=native, SME, Apple frameworks, BLAS or GPU.
"${CXX:-c++}" -O3 -std=c++17 -march=armv8.2-a+dotprod -fPIC -shared -ffp-contract=fast -fno-math-errno actor.cpp -o libactor.so
