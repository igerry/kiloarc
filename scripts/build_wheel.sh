#!/bin/sh
# Build the B70 kernel library and a wheel that contains it, in dist/.
# Needs the oneAPI compiler (. /opt/intel/oneapi/setvars.sh) and Python with the build package.
# Usage: scripts/build_wheel.sh [PYTHON]
set -eu
root=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
python=${1:-python3}
cd "$root"
make kiloarc-b70
newest=$(objdump -T build/b70/libkiloarc.so | grep -oE 'GLIBC_[0-9]+\.[0-9]+' | sort -V | tail -1)
if [ "$(printf '%s\nGLIBC_2.32\n' "$newest" | sort -V | tail -1)" != GLIBC_2.32 ]; then
    echo "libkiloarc.so needs $newest; update PLATFORM in setup.py" >&2
    exit 1
fi
rm -rf build/lib build/bdist.* kiloarc.egg-info
"$python" -m build --wheel --outdir dist .
ls -l dist/kiloarc-*.whl
