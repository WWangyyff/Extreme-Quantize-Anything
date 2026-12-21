#!/bin/sh
set -eu
cd "$(dirname "$0")"
sh build.sh
clang++ -O3 -ffast-math -mcpu=native -std=c++17 -fblocks -dynamiclib native.cpp -framework Accelerate -o native.dylib
