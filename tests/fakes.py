"""Small stand-ins shared by the tests: an in-memory checkpoint, a character tokenizer, and
helpers for the 4-bit packet formats."""
import torch

DTYPES = {torch.int32: "I32", torch.uint8: "U8", torch.bfloat16: "BF16", torch.float16: "F16",
          torch.float8_e4m3fn: "F8_E4M3", torch.float32: "F32", torch.int64: "I64"}
E2M1 = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], dtype=torch.float64)


class FakeCheckpoint:
    """Dict-backed stand-in for qwen4_slice.Checkpoint."""
    def __init__(self, tensors, config=None):
        self.index = {name: "x" for name in tensors}
        self.tensors, self.config = tensors, config or {}

    def tensor(self, name):
        return self.tensors[name]

    def rows(self, name, start, end):
        return self.tensors[name][start:end]

    def quantization_config(self):
        return self.config

    def handle(self, name):
        tensor = self.tensors[name]

        class Slice:
            def get_dtype(self):
                return DTYPES[tensor.dtype]

            def get_shape(self):
                return list(tensor.shape)

            def __getitem__(self, index):
                return tensor[index]

        class Handle:
            def get_slice(self, _):
                return Slice()

            def get_tensor(self, _):
                return tensor

        return Handle()


def pack_nibbles(codes):
    """(..., cols) codes 0..15 -> (..., cols/8) int32 words, first input in the low nibble."""
    shifts = torch.arange(0, 32, 4, dtype=torch.int64)
    words = (codes.to(torch.int64).reshape(*codes.shape[:-1], -1, 8) << shifts).sum(-1)
    return torch.where(words >= 2**31, words - 2**32, words).to(torch.int32)


def unpack_nibbles(words):
    """Inverse of pack_nibbles: (..., cols/8) int32 -> (..., cols) codes 0..15."""
    codes = (words.unsqueeze(-1) >> torch.arange(0, 32, 4, dtype=torch.int32)) & 15
    return codes.reshape(*words.shape[:-1], -1)


def e2m1_codes(gen, shape, limit=7):
    """Random E2M1 codes: magnitude index 0..limit, sign in bit 3."""
    magnitude = torch.randint(0, limit + 1, shape, generator=gen)
    return magnitude + torch.randint(0, 2, shape, generator=gen) * 8


def e2m1_value(codes):
    return E2M1[codes & 7] * torch.where(codes >= 8, -1.0, 1.0).double()


class CharTokenizer:
    """One token per character, plus the special tags of the Qwen4 chat format."""
    SPECIAL = ["<think>", "</think>", "<tool_call>", "</tool_call>", "<|im_end|>"]
    BASE = 1000

    def __init__(self):
        self.special = {tag: i for i, tag in enumerate(self.SPECIAL)}
        self.all_special_ids = list(self.special.values())

    def convert_tokens_to_ids(self, tag):
        return self.special[tag]

    def encode(self, text):
        ids, i = [], 0
        while i < len(text):
            tag = next((t for t in self.SPECIAL if text.startswith(t, i)), None)
            if tag:
                ids.append(self.special[tag])
                i += len(tag)
            else:
                ids.append(self.BASE + ord(text[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        names = {i: t for t, i in self.special.items()}
        return "".join("" if i in names and skip_special_tokens else names[i] if i in names
                       else chr(i - self.BASE) for i in ids)


NGRAM = "layer.ple.ngram_embedding"


def ngram_tables(fmt, gen, parts=4, height=1000, width=128, vocab=500):
    """A sharded n-gram table in one stored format (fp8, mxfp8 or bf16), with a token embedding.
    The last shard is 37 rows short, as real tables are not a multiple of the shard height."""
    tensors = {"embed.weight": torch.randn(vocab, 2048, generator=gen).bfloat16()}
    for i in range(parts):
        rows = height if i < parts - 1 else height - 37
        name = f"{NGRAM}.shard_{i}.weight"
        if fmt == "bf16":
            tensors[name] = (torch.randn(rows, width, generator=gen) * 4).bfloat16()
        else:
            # All 256 codes appear, including NaN codes, to cover the whole lookup table.
            codes = torch.randint(0, 256, (rows, width), generator=gen, dtype=torch.int32).to(torch.uint8)
            tensors[name] = codes.view(torch.float8_e4m3fn)
            if fmt == "mxfp8":
                tensors[f"{NGRAM}.shard_{i}.weight_scale"] = torch.randint(
                    100, 140, (rows, width // 32), generator=gen, dtype=torch.int32).to(torch.uint8)
    if fmt == "fp8":
        tensors[f"{NGRAM}.weight_scale"] = torch.tensor([0.0123], dtype=torch.bfloat16)
    return FakeCheckpoint(tensors)


def same_bits(a, b):
    """Bit-identical BF16, except that any two NaNs count as equal."""
    nan = torch.isnan(a.float()) & torch.isnan(b.float())
    return torch.equal(torch.where(nan, 0, a.view(torch.int16)), torch.where(nan, 0, b.view(torch.int16)))
