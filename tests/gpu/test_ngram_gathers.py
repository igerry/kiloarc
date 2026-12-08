"""The C gathers of n-gram rows against the PyTorch reader, bit for bit, for every table format.

qwen4_ple_rows (parallel prompt rows), qwen4_stage_rows (staged decode rows) and
qwen4_stage_one (single-token hash). These run on the host: the library is needed, the GPU is not.
"""
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest
import torch

from fakes import NGRAM, ngram_tables, same_bits

PARTS, HEIGHT, WIDTH, VOCAB = 4, 1000, 128, 500


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8", "bf16"])
def test_gathers_equal_the_reader(library, fmt):
    from qwen4_dense_w8 import per_request_dispatch
    from qwen4_prompt_ple import PromptRows
    from qwen4_slice import Rows
    from qwen4_static import HostDecodeInput, HostPLE, MappedInputRows
    stage_rows = library.qwen4_stage_rows
    stage_rows.argtypes = [c.c_void_p] * 6 + [c.c_size_t] * 4 + [c.c_void_p, c.c_int]
    stage_rows.restype = None
    gen = torch.Generator().manual_seed(3)
    src = ngram_tables(fmt, gen, PARTS, HEIGHT, WIDTH, VOCAB)
    table = Rows(src, NGRAM, PARTS, torch.bfloat16)
    embedding = Rows(src, "embed", 1, torch.bfloat16)
    ids = torch.randint(0, HEIGHT * PARTS - 37, (3, 300), generator=gen)
    expected = table(ids)

    with ThreadPoolExecutor(4) as pool, per_request_dispatch(1000):
        assert same_bits(PromptRows(table, library, pool)(ids), expected), "qwen4_ple_rows"

    mapped = MappedInputRows(embedding, table, SimpleNamespace(stage_rows=stage_rows))
    tokens = torch.randint(0, VOCAB, (3,), generator=gen).tolist()
    flat = ids.flatten().tolist()
    out = torch.empty(3 * 2048 + len(flat) * WIDTH, dtype=torch.bfloat16)
    mapped.fill(tokens, flat, out)
    assert same_bits(out[:3 * 2048].view(3, 2048), src.tensor("embed.weight")[tokens]), "qwen4_stage_rows tokens"
    assert same_bits(out[3 * 2048:].view(*ids.shape, WIDTH), expected), "qwen4_stage_rows n-grams"

    heads = 4
    ple = SimpleNamespace(table=table, mult=[3, 7919, 104729], sizes=[200, 211, 223, 227] * 2,
                          offsets=[0, 250, 500, 750, 1500, 1750, 2000, 2250], heads=heads, eos=1, indices=None)
    ple.indices = lambda history, ple=ple: HostPLE.indices(ple, history)
    staging = HostDecodeInput(mapped, ple, library)
    history = [5, 9, 42]
    staging.stage(history)
    want = table(torch.tensor(ple.indices(history))).view(-1)
    assert same_bits(staging.buffer[2048:2048 + 2 * heads * WIDTH], want), "qwen4_stage_one n-grams"
    assert same_bits(staging.buffer[:2048], src.tensor("embed.weight")[42]), "qwen4_stage_one token"
