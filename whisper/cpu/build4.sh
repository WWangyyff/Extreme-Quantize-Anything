#!/bin/sh
set -eu
cd "$(dirname "$0")"
sh build3.sh
sh intbuild.sh
