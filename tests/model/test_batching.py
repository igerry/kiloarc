"""Batching never changes results: greedy and fixed-seed sampled requests give the same text
alone and when they arrive together."""
import json
from concurrent.futures import ThreadPoolExecutor
from urllib.request import Request, urlopen

import pytest

TOPICS = ["a lighthouse keeper", "a clockmaker", "a mountain village", "a river barge"]
# Four different prompt lengths below 64 tokens, for the batched prefill.
DETAILS = ["", " Set it on a cold northern coast in 1900, with a storm at night and a ship in danger offshore.",
           " Set it in winter.",
           " Include the town, the harbour, the weather in every season, and a mystery solved at the end."]


def ask(url, i, sampled, mixed):
    body = {"model": "Qwen4-35B-A3B", "max_tokens": 96, "messages": [
        {"role": "user", "content": f"Write a long, detailed story about {TOPICS[i]}.{DETAILS[i] if mixed else ''}"}]}
    if sampled:
        body["seed"] = 100 + i       # the other sampling settings come from the weights' defaults
    else:
        body["temperature"] = 0
    request = Request(url + "/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(request, timeout=600) as response:
        reply = json.loads(response.read())
    info = reply["kiloarc"][0] if isinstance(reply["kiloarc"], list) else reply["kiloarc"]
    return reply["choices"][0]["message"]["content"], info["batched_steps"]


CASES = {
    "4 sampled": [True] * 4,
    "2 greedy + 2 sampled": [False, True, False, True],
    "4 greedy": [False] * 4,
    "2 sampled": [True] * 2,
    "3 greedy": [False] * 3,
    "1 greedy + 2 sampled": [False, True, True],
    "4 greedy, mixed lengths": [False] * 4,
    "2 greedy + 2 sampled, mixed lengths": [False, True, False, True],
}


@pytest.mark.parametrize("case", list(CASES))
def test_batched_output_equals_output_alone(server, case):
    modes, mixed = CASES[case], "mixed" in case
    alone = [ask(server.url, i, sampled, mixed) for i, sampled in enumerate(modes)]
    with ThreadPoolExecutor(len(modes)) as pool:
        together = list(pool.map(lambda args: ask(server.url, *args, mixed), enumerate(modes)))
    assert all(steps > 0 for _, steps in together), "the requests did not share decode steps"
    for i, ((a, _), (b, _)) in enumerate(zip(alone, together)):
        assert a == b, f"request {i} changed when batched"
