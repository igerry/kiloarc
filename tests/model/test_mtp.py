"""--mtp changes speed, never the output: greedy IDs with and without it are the same."""
import json
import subprocess

import pytest

from conftest import engine_command, library_path

PROMPTS = [
    "The lighthouse keeper had kept a log for thirty years. On the last page he wrote",
    "def merge_sorted(left, right):\n    \"\"\"Merge two sorted lists into one sorted list.\"\"\"\n",
    "黄河发源于青海省巴颜喀拉山脉，流经九个省区，最后注入渤海。它的中游",
]


def generate(weights, prompt, *extra):
    result = subprocess.run(engine_command(weights, library_path(), "--text", prompt, "--tokens", 96,
                                           "--ignore-eos", "--json", *extra),
                            capture_output=True, text=True, timeout=1800)
    assert result.returncode == 0, result.stderr[-2000:]
    return json.loads(result.stdout.strip().splitlines()[-1])


@pytest.fixture(scope="module")
def plain(weights):
    return {prompt: generate(weights, prompt) for prompt in PROMPTS}


@pytest.mark.parametrize("drafts", ["1", "2", "3"])
@pytest.mark.parametrize("prompt", PROMPTS, ids=["prose", "code", "chinese"])
def test_mtp_keeps_greedy_output(weights, plain, prompt, drafts):
    fast = generate(weights, prompt, "--mtp", drafts)
    assert fast["mtp_verified"] > 0, "the request did not use MTP"
    assert fast["ids"] == plain[prompt]["ids"]
