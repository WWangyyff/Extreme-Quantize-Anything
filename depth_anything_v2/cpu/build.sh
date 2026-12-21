#!/bin/sh
set -eu
cd "$(dirname "$0")"
case "$(uname -sm)" in
  "Darwin arm64") ;;
  *) echo "Native kernels target Apple M5. Use portable.py sdpa on other CPUs." >&2; exit 1 ;;
esac
# Replace atomically so a running worker can finish with its loaded library.
out="depth.$$.dylib"
trap 'if test -e "$out"; then unlink "$out"; fi' EXIT
clang++ -O3 -ffast-math -mcpu=native -std=c++17 -fblocks -dynamiclib depth.cpp -o "$out"
mv "$out" depth.dylib
