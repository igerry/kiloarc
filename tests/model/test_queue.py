"""More concurrent requests than --max-num-seqs (default 4): every one completes; none is refused."""
from concurrent.futures import ThreadPoolExecutor

import pytest

openai = pytest.importorskip("openai")


def test_requests_beyond_the_limit_wait_in_a_queue(server):
    client = openai.OpenAI(base_url=server.url, api_key="none", max_retries=0, timeout=900)

    def ask(i):
        reply = client.chat.completions.create(
            model="Qwen4-35B-A3B", max_tokens=96, temperature=0,
            messages=[{"role": "user", "content": f"Count from {i} to {i + 30}, separated by spaces."}])
        return reply.choices[0].finish_reason, reply.usage.completion_tokens

    with ThreadPoolExecutor(12) as pool:
        results = list(pool.map(ask, range(12)))
    assert all(tokens > 0 and finish in ("stop", "length") for finish, tokens in results)
