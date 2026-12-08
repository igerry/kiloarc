"""Commands of the installed package.

kiloarc        the engine (same options as ./kiloarc in a source tree)
kiloarc-check  run the fixed 65-token request and compare it with the reference
               output of the same weights (scripts/smoke.sh in a source tree)
"""
import contextlib
import hashlib
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_WEIGHTS = "Qwen/Qwen4-35B-A3B-FP8"


def _engine():
    # The engine modules import each other by their own names.
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import qwen4_w4_decode
    return qwen4_w4_decode


def main():
    # As in a source tree, the engine's return value is not an exit status.
    _engine().main()


def _references():
    # Installed: beside this module. Source tree: tests/smoke-speed.json.
    for path in (HERE / "smoke-speed.json", HERE.parent / "tests" / "smoke-speed.json"):
        if path.is_file():
            return json.loads(path.read_text())
    raise SystemExit("smoke-speed.json not found")


def _local(checkpoint):
    """The directory of a checkpoint given as a path or a (downloaded) Hugging Face name."""
    path = Path(checkpoint)
    if path.exists():
        return path
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(checkpoint, local_files_only=True))


def check(argv=None):
    args = sys.argv[1:] if argv is None else argv
    if not 1 <= len(args) <= 2 or any(a.startswith("-") for a in args):
        sys.exit("usage: kiloarc-check WEIGHTS [KERNEL_LIBRARY]\n"
                 f"WEIGHTS is a local directory or a Hugging Face name, for example {DEFAULT_WEIGHTS}.")
    reference = _references()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        _engine().main([*args, "--prompt-ids", *map(str, reference["prompt_ids"]),
                        "--tokens", str(reference["tokens"]), "--repetitions", "3"])
    record = json.loads(out.getvalue().strip().splitlines()[-1])
    speed = (f"decode {record['decode_tokens_s']:.1f} token/s, 4-token prefill "
             f"{record['prefill_s'] * 1000:.1f} ms (median of the later runs)")
    index = _local(args[0]) / "model.safetensors.index.json"
    digest = hashlib.sha256(index.read_bytes()).hexdigest() if index.is_file() else None
    known = next((r for r in reference["references"] if r["index_sha256"] == digest), None)
    if known is None:
        print(f"NOTE: no reference output for these weights, so the output was not checked; {speed}")
        return
    ids, expected = record["ids"], known["ids"]
    if ids != expected:
        first = next((i for i, (a, b) in enumerate(zip(ids, expected)) if a != b), min(len(ids), len(expected)))
        sys.exit(f"FAIL: output differs from the {known['weights']} reference at token {first}")
    print(f"PASS: {len(ids)} tokens match the reference; {speed}")
