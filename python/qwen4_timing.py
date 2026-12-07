"""Report complete request samples and their observed timing ranges."""
import json
from pathlib import Path
from statistics import median


def pp512_prompts(length=512):
    if length not in (64, 128, 256, 512, 1024):
        raise ValueError("unsupported prefill scan length")
    root = Path(__file__).resolve().parents[1]
    path = next((p for p in (root / "tests/fixtures/qwen4-quality-ids.json",
                             root / "internal/tests/fixtures/qwen4-quality-ids.json") if p.is_file()),
                root / "tests/fixtures/qwen4-quality-ids.json")
    if not path.is_file():
        raise SystemExit("--pp512 and --prefill-length need a token fixture that is not distributed; "
                         "pass --prompt-ids or --text instead")
    sequences = {s["name"]: s["ids"] for s in json.loads(path.read_text())["sequences"]}
    def prefix(names, extra):
        ids = []
        for name, n in zip(names, (160, 160, 192)):
            ids.extend(sequences[name][:n])
        if len(ids) != 512:
            raise ValueError("pp512 requires 512 unpadded fixture IDs")
        if length > 512:
            for name, offset in zip(names, (160, 160, 192)):
                ids.extend(sequences[name][offset:])
            for name in extra:
                ids.extend(sequences[name])
        if len(ids) < length:
            raise ValueError("insufficient fixture IDs")
        return ids[:length]
    return (prefix(("zh-archive", "en-survey", "code-python"), ("zh-stream", "en-sound")),
            prefix(("zh-kitchen", "en-water", "code-c"), ("code-cpp",)))


def summarize(samples):
    result = {}
    for key in samples[0]:
        values = [sample[key] for sample in samples]
        result[key] = dict(min=min(values), median=median(values), max=max(values))
        result[key]["first"] = values[0]
        if len(values) > 1:
            rest = values[1:]
            result[key]["subsequent"] = dict(min=min(rest), median=median(rest), max=max(rest))
    return result


def compare_ranges(current, previous):
    # Only infer a throughput ordering when measured ranges are disjoint.
    if current["min"] > previous["max"]:
        return "faster"
    if current["max"] < previous["min"]:
        return "slower"
    return "no_difference"


def compare_steady(current_requests, previous_requests, key):
    """Compare warmed repetitions. Old summaries can lack subsequent ranges."""
    if min(len(current_requests), len(previous_requests)) < 5:
        return "unavailable"
    current = [r[key] for r in current_requests[1:]]
    previous = [r[key] for r in previous_requests[1:]]
    return compare_ranges(dict(min=min(current), max=max(current)),
                          dict(min=min(previous), max=max(previous)))
