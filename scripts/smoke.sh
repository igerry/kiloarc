#!/bin/sh
# Check a build against the reference output and report decode speed.
# Usage: scripts/smoke.sh CHECKPOINT [KERNEL_LIBRARY]
set -eu
root=$(CDPATH= cd -P "$(dirname "$0")/.." && pwd)
checkpoint=${1:?usage: scripts/smoke.sh CHECKPOINT [KERNEL_LIBRARY]}
library=${2:-$root/build/b70/libkiloarc.so}
out=$(mktemp)
trap 'rm -f "$out"' EXIT
"$root/kiloarc" "$checkpoint" "$library" --preset speed \
    --prompt-ids 9707 11 1879 30 --tokens 65 --repetitions 3 > "$out"
python3 - "$root/tests/smoke-speed.json" "$out" <<'PY'
import json, sys
expected = json.load(open(sys.argv[1]))
record = json.loads(open(sys.argv[2]).read().strip().splitlines()[-1])
ids = record["ids"]
if ids != expected["ids"]:
    first = next(i for i, (a, b) in enumerate(zip(ids, expected["ids"])) if a != b)
    sys.exit(f"FAIL: output differs from the reference at token {first}")
print(f"PASS: 65 tokens match the reference; decode {record['decode_tokens_s']:.1f} tok/s, "
      f"4-token prefill {record['prefill_s']*1000:.1f} ms (median of the later runs)")
PY
