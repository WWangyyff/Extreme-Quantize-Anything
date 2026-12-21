#!/bin/sh
set -eu
cd "$(dirname "$0")"
sh build2.sh
clang++ -O3 -ffast-math -mcpu=native -std=c++17 -fblocks -dynamiclib sme.cpp -framework Accelerate -o sme.dylib
