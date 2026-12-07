"""Per-request logit controls: bias, repetition penalties, grammars and log-probabilities.

Requests without controls keep the fast decode path. With controls, each step
projects the full vocabulary, adjusts it, selects a token and optionally
reports log-probabilities. Every device-side operation reads persistent
buffers, so the step can be captured once and replayed.
"""
from dataclasses import dataclass, field

import torch

TOP_LOGPROBS = 20


@dataclass(frozen=True)
class Features:
    bias: bool = False
    grammar: bool = False
    logprobs: bool = False

    @property
    def active(self):
        return self.bias or self.grammar or self.logprobs


class ControlBuffers:
    """Device buffers owned by one session and reused by each controlled request."""
    def __init__(self, device, vocab):
        self.vocab = vocab
        words = (vocab + 31) // 32
        self.bias = torch.zeros(vocab, dtype=torch.float32, device=device)
        self.words = torch.full((words,), -1, dtype=torch.int32, device=device)
        self.host_words = torch.full((1, words), -1, dtype=torch.int32).pin_memory()
        self.shifts = torch.arange(32, dtype=torch.int32, device=device)
        self.chosen = torch.zeros((), dtype=torch.float32, device=device)
        self.top_values = torch.zeros(TOP_LOGPROBS, dtype=torch.float32, device=device)
        self.top_indices = torch.zeros(TOP_LOGPROBS, dtype=torch.int64, device=device)

    def adjust(self, logits, features):
        scores = logits.reshape(-1).float()
        if features.bias:
            scores = scores + self.bias
        if features.grammar:
            allowed = ((self.words.unsqueeze(1) >> self.shifts) & 1).reshape(-1)[:self.vocab].bool()
            scores = scores.masked_fill(~allowed, float("-inf"))
        return scores

    def record(self, logits, token):
        # Log-probabilities describe the model's distribution before any
        # request-side bias, penalty or grammar.
        raw = logits.reshape(-1).float()
        total = raw.logsumexp(0)
        self.chosen.copy_(raw.gather(0, token.reshape(1).long()).reshape(()) - total)
        values, indices = raw.topk(TOP_LOGPROBS)
        self.top_values.copy_(values - total)
        self.top_indices.copy_(indices)

    def read(self):
        return (float(self.chosen), self.top_values.tolist(), self.top_indices.tolist())


@dataclass
class LogitControls:
    logit_bias: dict = field(default_factory=dict)
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    matcher: object = None          # xgrammar.GrammarMatcher
    wait_token: int | None = None   # the grammar applies after this token (end of reasoning)
    logprobs: bool = False

    @property
    def features(self):
        return Features(bias=bool(self.logit_bias) or bool(self.presence_penalty) or bool(self.frequency_penalty),
                        grammar=self.matcher is not None, logprobs=self.logprobs)

    def start(self, buffers):
        buffers.bias.zero_()
        if self.logit_bias:
            ids = torch.tensor(list(self.logit_bias), dtype=torch.long, device=buffers.bias.device)
            values = torch.tensor(list(self.logit_bias.values()), dtype=torch.float32, device=buffers.bias.device)
            buffers.bias.index_copy_(0, ids, values)
        self.counts = {}
        self.armed = self.matcher is not None and self.wait_token is None
        self.terminated = False
        self.upload_mask(buffers)

    def upload_mask(self, buffers):
        if self.matcher is None:
            return
        if self.armed and not self.terminated:
            self.matcher.fill_next_token_bitmask(buffers.host_words)
        else:
            buffers.host_words.fill_(-1)
        buffers.words.copy_(buffers.host_words[0], non_blocking=True)

    def accept(self, token):
        """Advance the grammar on the host; True once the grammar is complete."""
        if self.matcher is None:
            return False
        if not self.armed:
            self.armed = token == self.wait_token
            return False
        if not self.matcher.accept_token(token):
            raise RuntimeError("the output grammar rejected a selected token")
        self.terminated = self.matcher.is_terminated()
        return self.terminated

    def advance(self, token, buffers):
        """Prepare the device buffers for the step that follows ``token``."""
        if self.presence_penalty or self.frequency_penalty:
            count = self.counts.get(token, 0) + 1
            self.counts[token] = count
            value = self.logit_bias.get(token, 0.0) - self.frequency_penalty*count - self.presence_penalty
            buffers.bias[token:token+1].fill_(value)
        self.upload_mask(buffers)
