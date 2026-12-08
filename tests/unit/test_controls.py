"""Logit bias, penalties and grammar masks on the CPU."""
import torch

from qwen4_controls import ControlBuffers, Features, LogitControls

VOCAB = 70


def buffers():
    # ControlBuffers pins a host buffer, which needs an accelerator; build the device part only.
    b = ControlBuffers.__new__(ControlBuffers)
    b.vocab = VOCAB
    b.bias = torch.zeros(VOCAB)
    b.words = torch.full(((VOCAB + 31) // 32,), -1, dtype=torch.int32)
    b.shifts = torch.arange(32, dtype=torch.int32)
    b.chosen, b.top_values, b.top_indices = torch.zeros(()), torch.zeros(20), torch.zeros(20, dtype=torch.int64)
    return b


def test_requests_without_controls_keep_the_fast_path():
    assert not LogitControls().features.active
    assert LogitControls(presence_penalty=0.5).features == Features(bias=True)
    assert LogitControls(logprobs=True).features == Features(logprobs=True)


def test_logit_bias_and_penalties():
    b = buffers()
    controls = LogitControls(logit_bias={3: 2.0, 5: -100.0}, presence_penalty=0.5, frequency_penalty=0.25)
    controls.start(b)
    assert b.bias[3] == 2.0 and b.bias[5] == -100.0 and b.bias[4] == 0
    controls.advance(3, b)
    assert b.bias[3] == 2.0 - 0.25 - 0.5
    controls.advance(3, b)
    assert b.bias[3] == 2.0 - 0.5 - 0.5
    controls.advance(9, b)
    assert b.bias[9] == -0.75
    scores = b.adjust(torch.zeros(1, VOCAB), controls.features)
    assert torch.equal(scores, b.bias)


def test_grammar_mask_blocks_disallowed_tokens():
    b = buffers()
    b.words[:] = 0
    b.words[1] = 1 << 2           # only token 34 allowed
    scores = b.adjust(torch.arange(VOCAB, dtype=torch.float32), Features(grammar=True))
    assert scores[34] == 34 and torch.isinf(scores).sum() == VOCAB - 1


def test_log_probabilities_describe_the_unadjusted_distribution():
    b = buffers()
    logits = torch.randn(VOCAB, generator=torch.Generator().manual_seed(0))
    b.record(logits, torch.tensor(7))
    chosen, values, indices = b.read()
    reference = logits.log_softmax(0)
    assert abs(chosen - float(reference[7])) < 1e-5
    assert indices == reference.topk(20).indices.tolist()
    assert max(abs(a - float(r)) for a, r in zip(values, reference.topk(20).values)) < 1e-5
