"""MTP after concurrency: the draft state a request keeps while it decodes with others, the memory a resume
reserves without waiting, and what happens to a held draft graph."""
from collections import OrderedDict
from contextlib import nullcontext
from threading import Condition, Event, Lock, Thread, current_thread
from types import SimpleNamespace
import time
import weakref

import pytest
import torch

import qwen4_runtime as runtime
from qwen4_runtime import MemoryModel, MemoryNeed, TextEngine, TextSession
from qwen4_speculative import MTP_RESUME_SLACK_BYTES, MtpResume, SpeculativeDecoder

GiB = 2**30


# Draft state: folding rows into a draft session, in the pieces a draft prefill uses.

class Layer:
    def __init__(self):
        self.is_initialized = False
        self.compressed_states, self.compression_tails = {}, {}

    def lazy_initialization(self, keys, values):
        self.is_initialized = True


class Session:
    """A draft session that writes position p's key as p + 1 into its storage, as the draft K/V kernel writes the
    storage; ``in_cache`` appends to the cache's own tensors instead (a session without that kernel)."""
    in_cache = False

    def __init__(self, storage):
        self.storage, self.length = storage, 0
        self.cache = SimpleNamespace(layers=[Layer()])
        self.pieces = []

    def append(self, hidden, following, *, sparse, cache_only, seed_index):
        assert cache_only and seed_index == sparse and hidden.size(1) == len(following)
        assert self.length + len(following) <= self.storage[0].size(2)
        self.pieces.append((self.length, len(following), list(following)))
        end = self.length + len(following)
        layer = self.cache.layers[0]
        keys, values = self.storage
        written = torch.arange(self.length + 1, end + 1, dtype=torch.float32).to(keys.dtype).view(1, 1, -1, 1)
        if self.in_cache:
            layer.keys = torch.cat([layer.keys, written.expand(*keys.shape[:2], -1, keys.size(-1))], dim=2)
            layer.values = torch.cat([layer.values, written.expand(*keys.shape[:2], -1, keys.size(-1))], dim=2)
        else:
            keys[:, :, self.length:end] = written
            values[:, :, self.length:end] = written
            layer.keys, layer.values = keys[:, :, :end], values[:, :, :end]
        self.length = end


class Predictor:
    device = "cpu"
    # The MTP layer's attention layout: two key-value heads of width 256 in BF16 (2 KiB of K/V per position).
    config = SimpleNamespace(num_key_value_heads=2, head_dim=256, num_attention_heads=16, hidden_size=2048,
                             dtype="bfloat16")
    layer = SimpleNamespace(self_attn=SimpleNamespace(indexer=SimpleNamespace(token_budget=2048, compress_ratio=4)))

    def session(self, *, storage):
        return Session(storage)


def rows(n, start=0):
    return torch.arange(start, start + n, dtype=torch.float32).view(1, n, 1).expand(1, n, 4).contiguous()


def test_fold_keeps_the_last_row_and_grows_the_storage():
    state = MtpResume(Predictor(), 1500, first=2048, chunk=8192)
    assert not state.sparse and state.length == 0
    state.add(rows(40), list(range(1, 41)))
    for i in range(40, 300):
        state.record(rows(1, i), i + 1)
    assert state.length == 300 and state.due()
    state.fold()
    seed = state.seed
    # A new seed holds at least 1,024 positions; everything but the last row is folded.
    assert seed.length == 299 and seed.storage[0].size(2) == 1024 and seed.pieces == [(0, 299, list(range(1, 300)))]
    assert state.ids == [300] and torch.equal(state.rows[0], rows(1, 299)) and state.length == 300
    for i in range(300, 1300):
        state.record(rows(1, i), i + 1)
    assert state.growth_bytes() == 2048 * 1500
    state.fold()
    # Grown to twice the size, at most the request's capacity; the folded positions stay in place.
    assert seed.length == 1299 and seed.storage[0].size(2) == 1500
    assert state.length == 1300 and state.ids == [1300]


def test_draft_storage_follows_the_mtp_layer_layout():
    predictor = Predictor()
    state = MtpResume(predictor, 1500, first=2048, chunk=8192)
    state.add(rows(10), list(range(1, 11)))
    assert state.growth_bytes() == 2048 * 1024
    state.fold()
    keys, values = state.seed.storage
    assert keys.shape == (1, 2, 1024, 256) and keys.dtype == torch.bfloat16 and values.shape == keys.shape
    # Another checkpoint's layout: four heads of width 128 in FP32.
    other = Predictor()
    other.config = SimpleNamespace(num_key_value_heads=4, head_dim=128, num_attention_heads=8, hidden_size=1024,
                                   dtype=torch.float32)
    state = MtpResume(other, 1500, first=2048, chunk=8192)
    state.add(rows(10), list(range(1, 11)))
    assert state.growth_bytes() == 2 * 4 * 128 * 4 * 1024
    state.fold()
    assert state.seed.storage[0].shape == (1, 4, 1024, 128) and state.seed.storage[0].dtype == torch.float32


@pytest.mark.parametrize("in_cache", [False, True])
def test_growing_the_storage_keeps_the_folded_positions(monkeypatch, in_cache):
    monkeypatch.setattr(Session, "in_cache", in_cache)
    state = MtpResume(Predictor(), 3000, first=4096, chunk=8192)
    state.add(rows(1000), list(range(1, 1001)))
    state.fold()
    assert state.seed.storage[0].size(2) == 1024 and state.seed.length == 999
    state.add(rows(500, 1000), list(range(1001, 1501)))
    state.fold()
    seed = state.seed
    assert seed.storage[0].size(2) == 2048 and seed.length == 1499
    # Every folded position keeps its key, whether the session wrote the storage or its cache.
    expected = torch.arange(1, 1500, dtype=torch.float32).to(torch.bfloat16)
    layer = seed.cache.layers[0]
    assert torch.equal(layer.keys[0, 0, :, 0], expected) and torch.equal(layer.values[0, 1, :, 3], expected)


def test_fold_of_a_long_request_cuts_at_the_draft_prefill_boundaries():
    state = MtpResume(Predictor(), 20000, first=2048, chunk=8192)
    assert state.sparse
    keys = torch.zeros((1, 2, 20000, 1))
    seed = Session((keys, torch.zeros_like(keys)))
    seed.length = 1900
    state.seed = seed
    state.add(rows(9000, 1900), list(range(1901, 10901)))
    state.fold()
    assert [(start, count) for start, count, _ in seed.pieces] == [(1900, 148), (2048, 8192), (10240, 659)]
    assert seed.length == 10899 and state.ids == [10900]


def test_a_mismatched_row_count_is_refused():
    state = MtpResume(Predictor(), 100, first=2048, chunk=8192)
    with pytest.raises(ValueError):
        state.add(rows(3), [1, 2])


# Suspending a long request keeps its draft graph out of the shared cache; the end of the request returns it.

class Graph:
    def __init__(self, capacity, length, sparse):
        self.capacity, self.length, self.sparse = capacity, length, sparse
        self.keys = torch.zeros((1, 2, capacity, 1))
        self.values = torch.zeros_like(self.keys)
        self.pools, self.tail = torch.zeros((1, capacity // 4, 1)), torch.zeros((1, 4, 1))


def graph(capacity, length=10, sparse=True):
    return Graph(capacity, length, sparse)


def decoder():
    d = SpeculativeDecoder.__new__(SpeculativeDecoder)
    d.engine = SimpleNamespace(dense_budget=2048, sparse_chunk=8192, gpu_turn=nullcontext)
    d.predictor = Predictor()
    d.drafts = OrderedDict()
    return d


def test_suspend_holds_a_long_draft_graph_and_give_back_returns_it():
    d = decoder()
    held = graph(4096)
    d.drafts[4096] = held
    request = SimpleNamespace(draft=held, hidden=rows(2), following=[7, 8])
    state = d.suspend(request)
    assert 4096 not in d.drafts and state.graph is held
    # The graph's own storage holds the draft state; the last step's rows follow it.
    assert state.seed.storage[0] is held.keys and state.seed.length == 10 and state.length == 12
    assert state.growth_bytes() == 0
    d.give_back(state)
    assert d.drafts[4096] is held and state.graph is None


def test_suspend_copies_a_shared_dense_draft():
    d = decoder()
    shared = graph(2048, sparse=False)
    state = d.suspend(SimpleNamespace(draft=shared, hidden=rows(1), following=[5]))
    assert state.graph is None and state.seed.storage[0] is not shared.keys and state.length == 11


def suspending_session(seed, residual, ids, slots=1024):
    session = TextSession.__new__(TextSession)
    d = decoder()
    session.engine = SimpleNamespace(speculative_decoder=lambda: d)
    session.speculation = None
    session.mtp_seed = object(), residual, seed
    session.cached = list(ids)
    session.run = SimpleNamespace(positions=torch.arange(slots))
    return session


def test_a_seed_not_used_yet_waits_with_the_draft_prefill():
    """Concurrency begins before the first speculative step: the draft prefill covers the prompt but its last
    position, whose row follows with the first generated token."""
    keys = torch.zeros((1, 2, 40, 1))
    seed = Session((keys, torch.zeros_like(keys)))
    seed.length = 39
    session = suspending_session(seed, rows(1, 39), range(100, 140))
    state = session._suspend_speculation(7)
    assert state.seed is seed and state.ids == [7] and state.length == 40 and state.capacity == 1024


def test_a_seed_without_draft_prefill_waits_with_every_prompt_row():
    """Without the draft K/V kernel MTP's seed is the rows of the whole prompt (no draft prefill): the request keeps
    them, each with the token after its position, and folds them like decoded rows."""
    ids = list(range(100, 140))
    session = suspending_session(None, rows(40), ids)
    state = session._suspend_speculation(7)
    assert state.seed is None and state.ids == ids[1:] + [7] and state.length == 40
    state.fold()
    assert state.seed.length == 39 and state.seed.pieces == [(0, 39, ids[1:])] and state.ids == [7]
    assert torch.equal(state.rows[0], rows(1, 39))


def test_a_held_graph_is_returned_when_the_request_ends_or_fails():
    d = decoder()
    held = graph(4096)
    session = TextSession.__new__(TextSession)
    session.engine = SimpleNamespace(mtp_decoder=d, gpu_turn=nullcontext)
    session.mtp_resume = d.suspend(SimpleNamespace(draft=held, hidden=rows(1), following=[1]))
    session.pending_residual = None
    session._drop_waiting()
    assert d.drafts[4096] is held and session.mtp_resume is None
    # invalidate() only drops the reference: nothing else keeps the graph alive.
    ref = weakref.ref(held)
    session.mtp_resume = d.suspend(SimpleNamespace(draft=held, hidden=rows(1), following=[1]))
    del held
    d.drafts.clear()
    session.cached, session.checkpoints = [], None
    session.invalidate()
    assert ref() is None


# Reserving memory for a resume: never waits, never runs past the budget, does not take the gate's lock.

class Engine(TextEngine):
    def __init__(self, reserved):
        self.memory_changed, self.decoder_gate = Condition(), Lock()
        self.entered_requests = self.decoder_queue = self.pending_bytes = 0
        self.device_overhead = 0
        self.reserved, self.idle = reserved, GiB
        self.releasers = []
        self.mtp_decoder = None
        self.shared, self.mtp_kernel = object(), None
        self.batch_worker = None
        self.dense_budget = 2048
        self.stream = SimpleNamespace(synchronize=lambda: None)
        self.device = None

    def gpu_turn(self):
        return nullcontext()

    def memory_budget(self):
        return 30 * GiB

    def device_used(self):
        return self.reserved

    def release_idle(self, *, keep_bound=False):
        # Idle buffers are there to release once.
        self.releasers.append(current_thread().name)
        self.reserved -= self.idle
        self.idle = 0

    def release_bound_kv(self):
        return False


@pytest.fixture
def device(monkeypatch):
    engines = []
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda device=None: engines[-1].reserved)
    return engines


def test_optional_reservation_fits_after_one_release_or_is_refused(device, capsys):
    engine = Engine(26 * GiB)
    device.append(engine)
    with engine.try_reserve_memory(MemoryNeed(3 * GiB)) as granted:
        assert granted and engine.pending_bytes == 3 * GiB and not engine.releasers
    assert engine.pending_bytes == 0
    engine.reserved = 28 * GiB
    with engine.try_reserve_memory(MemoryNeed(3 * GiB)) as granted:
        assert granted and len(engine.releasers) == 1
    engine.reserved, engine.idle = 29 * GiB, GiB // 2
    with engine.try_reserve_memory(MemoryNeed(3 * GiB)) as granted:
        assert not granted and engine.pending_bytes == 0 and len(engine.releasers) == 2
    with engine.try_reserve_memory(MemoryNeed()) as granted:
        assert granted
    assert "warning" not in capsys.readouterr().err


def test_a_resume_beside_a_request_waiting_for_memory(device):
    """Long A decodes alone (short B has ended); long C waits at the gate for memory. A's resume neither waits for
    the gate's lock nor releases idle buffers itself (C has); C is admitted only once it fits."""
    engine = Engine(27 * GiB)
    device.append(engine)
    engine.entered_requests = 2  # A, and C (which waits, so it does not count as active)
    admitted = Event()

    def request_c():
        with engine.reserve_memory(MemoryNeed(5 * GiB, claim=True)):
            admitted.set()

    c = Thread(target=request_c, name="C")
    c.start()
    deadline = time.time() + 5
    while not engine.releasers and time.time() < deadline:
        time.sleep(0.01)
    # C released the idle buffers (27 -> 26 GiB) and does not fit beside A: it waits, holding the gate's lock.
    assert engine.decoder_queue == 1 and engine.active_requests == 1 and engine.decoder_gate.locked()
    assert not admitted.is_set()
    started = time.time()
    with engine.try_reserve_memory(MemoryNeed(5 * GiB)) as granted:
        # 26 + 5 GiB exceeds the budget, and A releases nothing while C holds the lock: refused at once.
        assert not granted
    with engine.try_reserve_memory(MemoryNeed(4 * GiB)) as granted:
        assert granted and engine.pending_bytes == 4 * GiB
        # C counts what A reserved.
        assert not admitted.wait(1.5)
    assert time.time() - started < 3 and "MainThread" not in engine.releasers
    assert not admitted.is_set()
    # A ends: its memory goes, C fits and is admitted.
    engine.reserved -= 2 * GiB
    with engine.memory_changed:
        engine.memory_changed.notify_all()
    assert admitted.wait(5)
    c.join(5)
    assert engine.pending_bytes == 0


# The resume's memory need and the room for draft rows.

def session_for_resume(*, decoder_slots, target_slots, request_end, drafts=3, held=None, bound=None):
    session = TextSession.__new__(TextSession)
    speculative = SimpleNamespace(warm_targets={}, graphs={}, _bound=lambda run, slots, count: bound)
    engine = SimpleNamespace(dense_budget=2048, capacity=262144, mtp_drafts=drafts,
                             memory_model=MemoryModel(kv_bytes_per_slot=10880, packed_bytes_per_token=10880,
                                                      dense_budget=2048, sparse_chunk=8192),
                             speculative_decoder=lambda: speculative)
    session.engine = engine
    slot_positions = torch.arange(decoder_slots)
    session.run = SimpleNamespace(slot_positions=slot_positions, positions=slot_positions[:min(target_slots,
                                                                                               decoder_slots)])
    session.target_slots, session.request_end = target_slots, request_end
    session.mtp_room = target_slots - request_end
    session.rope_delta = 0
    session.graph, session.decode_revision = object(), 0
    state = MtpResume(Predictor(), target_slots, first=2048, chunk=8192)
    state.graph = held
    keys = torch.zeros((1, 2, target_slots, 1))
    state.seed = Session((keys, keys))
    session.mtp_resume = state
    return session


def test_speculate_need_counts_what_the_request_lacks():
    greedy = runtime.Sampling()
    # Long request on its own decoder, nothing held or bound: draft graph and verification graph.
    s = session_for_resume(decoder_slots=262144, target_slots=104064, request_end=104040)
    need = s._speculate_need(greedy)
    assert need.bytes == (runtime.MTP_DRAFT_BYTES_PER_SLOT * 104064 + MemoryModel.rows_graph(262144)
                          + MTP_RESUME_SLACK_BYTES) and not need.new_decoder
    # Suspended while speculating: it holds its draft graph and the verification graph is bound to its K/V.
    s = session_for_resume(decoder_slots=262144, target_slots=104064, request_end=104040,
                           held=SimpleNamespace(capacity=104064), bound=object())
    assert s._speculate_need(greedy).bytes == 0
    # A dense request needs nothing beyond the warmed graphs.
    s = session_for_resume(decoder_slots=2048, target_slots=1024, request_end=1000)
    assert s._speculate_need(greedy).bytes == 0
    # A short prompt with a long limit on the dense decoder: the decoder for the whole --context comes first,
    # unless the caller (the ordinary promotion) has reserved it.
    s = session_for_resume(decoder_slots=2048, target_slots=4224, request_end=4200)
    need = s._speculate_need(greedy)
    assert need.new_decoder and need.bytes >= s.engine.memory_model.decoder(262144)
    assert not s._speculate_need(greedy, promoting=True).new_decoder


def test_room_for_draft_rows_is_added_only_within_the_decoder():
    # Long decoder: more slots of it.
    s = session_for_resume(decoder_slots=262144, target_slots=5760, request_end=5760)
    s._reslot()
    assert s.target_slots == 5824 and s.mtp_room == 64 and s.run.positions.numel() == 5824 and s.graph is None
    assert s.mtp_resume.capacity == 5824
    # A short request on the dense decoder is not pushed past the dense budget for it.
    s = session_for_resume(decoder_slots=2048, target_slots=2048, request_end=2046)
    s._reslot()
    assert s.target_slots == 2048 and s.mtp_room == 2
    # Within the dense decoder it is.
    s = session_for_resume(decoder_slots=2048, target_slots=1024, request_end=1023)
    s._reslot()
    assert s.target_slots == 1088 and s.run.positions.numel() == 1088
