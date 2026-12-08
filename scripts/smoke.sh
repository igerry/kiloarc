#!/bin/sh
# Check a build against the reference output of the same weights and report decode speed.
# Usage: scripts/smoke.sh WEIGHTS [KERNEL_LIBRARY]
# WEIGHTS is a local directory or a Hugging Face name; the references are in tests/smoke-speed.json.
set -eu
root=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
[ $# -ge 1 ] || { echo "usage: scripts/smoke.sh WEIGHTS [KERNEL_LIBRARY]" >&2; exit 2; }
python=${KILOARC_PYTHON:-}
if [ -z "$python" ]; then
    python=python3
    [ -x "$root/.venv/bin/python" ] && python="$root/.venv/bin/python"
fi
exec "$python" -c 'import sys; sys.path.insert(0, sys.argv[1]); import cli; cli.check(sys.argv[2:])' \
    "$root/python" "$@"
