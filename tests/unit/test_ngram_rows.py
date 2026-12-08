"""N-gram table rows read from each stored format, against the stored values."""
import pytest
import torch

from fakes import NGRAM, ngram_tables, same_bits
from qwen4_slice import Rows

PARTS, HEIGHT, WIDTH = 4, 1000, 128


@pytest.mark.parametrize("fmt", ["fp8", "mxfp8", "bf16"])
def test_rows_match_the_stored_values(fmt):
    gen = torch.Generator().manual_seed(3)
    src = ngram_tables(fmt, gen, PARTS, HEIGHT, WIDTH)
    table = Rows(src, NGRAM, PARTS, torch.bfloat16)
    ids = torch.randint(0, HEIGHT * PARTS - 37, (3, 300), generator=gen)
    expected = []
    for row in ids.flatten().tolist():
        stored = src.tensor(f"{NGRAM}.shard_{row // HEIGHT}.weight")[row % HEIGHT].float()
        if fmt == "fp8":
            stored = stored * src.tensor(f"{NGRAM}.weight_scale").float()
        elif fmt == "mxfp8":
            exponents = src.tensor(f"{NGRAM}.shard_{row // HEIGHT}.weight_scale")[row % HEIGHT].int() - 127
            stored = stored * torch.pow(2.0, exponents.float()).repeat_interleave(32)
        expected.append(stored.bfloat16())
    assert same_bits(table(ids), torch.stack(expected).view(*ids.shape, WIDTH))


def test_rows_outside_the_table_are_rejected():
    table = Rows(ngram_tables("bf16", torch.Generator().manual_seed(4)), NGRAM, PARTS, torch.bfloat16)
    with pytest.raises(ValueError, match="outside"):
        table(torch.tensor([PARTS * HEIGHT]))
