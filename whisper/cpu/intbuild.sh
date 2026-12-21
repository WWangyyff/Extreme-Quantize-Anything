#!/bin/sh
set -eu
cd "$(dirname "$0")"
clang++ -O3 -ffast-math -mcpu=native -std=c++17 -fblocks -dynamiclib integer.cpp -framework Accelerate -o integer.dylib
