"""GPU memory bookkeeping of the server: the request estimate, the memory gate and what an ended request frees."""
from contextlib import nullcontext
from threading import Condition, Lock
from types import SimpleNamespace
import weakref

import pytest
import torch

import qwen4_runtime as runtime
from qwen4_runtime import MemoryModel, MemoryNeed, TextEngine, TextSession
from qwen4_speculative import SpeculativeDecoder

GiB = 2**30
FP8 = MemoryModel(kv_bytes_per_slot=10880, packed_bytes_per_token=10880, dense_budget=2048, sparse_chunk=8192)


def test_model_of_follows_the_cache_format():
    model = SimpleNamespace(config=SimpleNamespace(num_key_value_heads=2))
    bf16 = MemoryModel.of(model, attention_layers=10, dense_budget=2048, sparse_chunk=8192, packed=True)
    # Ten attention layers, keys and values, two heads of 256 BF16 values.
    assert bf16.kv_bytes_per_slot == 10 * 2 * 2 * 256 * 2
    assert bf16.packed_bytes_per_token == bf16.kv_bytes_per_slot
    assert MemoryModel.of(model, attention_layers=10, dense_budget=2048, sparse_chunk=8192,
                          packed=False).packed_bytes_per_token == 0


def test_chunk_temporaries_follow_rows_and_position():
    dense = runtime.PREFILL_DENSE_BYTES_PER_ROW
    sparse = lambda rows, end: (runtime.PREFILL_CHUNK_BYTES + runtime.PREFILL_BYTES_PER_ROW * rows  # noqa: E731
                                + runtime.PREFILL_BYTES_PER_POSITION * max(0, end - runtime.LONG_PREFILL_POSITION))
    assert FP8.chunk_bytes(16) == 16 * dense
    assert FP8.chunk_bytes(2048) == 2048 * dense
    # A sparse chunk of any size costs more than the dense first chunk.
    assert FP8.chunk_bytes(3000) == sparse(952, 3000) > 2048 * dense
    assert FP8.chunk_bytes(100000) == sparse(8192, 100000)
    assert FP8.chunk_bytes(250000) == sparse(8192, 250000) > FP8.chunk_bytes(130000)
    # Resuming from a checkpoint prefills sparse chunks only; nothing to prefill costs nothing.
    assert FP8.chunk_bytes(80000, start=75776) == sparse(4224, 80000)
    assert FP8.chunk_bytes(5000, start=5000) == 0


def test_claimed_decoder_counts_only_what_is_not_kv():
    slots = 262144
    claimed = FP8.need(decoder_slots=slots, claim=True, prompt=160000, packed_slots=160000, seed_tokens=160000,
                       mtp_slots=160064)
    new = FP8.need(decoder_slots=slots, prompt=160000, packed_slots=160000, seed_tokens=160000, mtp_slots=160064,
                   rows_slots=slots)
    assert new - claimed == slots * FP8.kv_bytes_per_slot
    # Measured on the B70 at MTP prompts that claimed the bound K/V, from the memory the gate counted to the peak
    # (first request of a fresh server, fp8, --context 262144): 3.34 GiB at 128K, 4.26 GiB at 192K and 5.55 GiB at
    # 250K tokens. The estimate may not be lower, nor much higher (its allocator slack covers the larger free-block
    # counts measured with nvfp4 K/V).
    for prompt, measured in ((128014, 3.34), (192015, 4.26), (250014, 5.55)):
        need = FP8.need(decoder_slots=slots, claim=True, prompt=prompt, packed_slots=prompt, seed_tokens=prompt,
                        mtp_slots=prompt + 64)
        assert measured * GiB < need < (measured + 0.65) * GiB


def test_the_larger_phase_counts():
    # A short prompt with a long generation limit: the decoder and MTP graphs exceed the prefill temporaries.
    need = FP8.need(decoder_slots=262144, prompt=30, seed_tokens=30, mtp_slots=3072, rows_slots=262144)
    state = runtime.DECODER_FIXED_BYTES + runtime.INDEX_BYTES_PER_TOKEN * 30 + runtime.DRAFT_SEED_BYTES_PER_TOKEN * 30
    setup = (runtime.DECODER_BYTES_PER_SLOT * 262144 + runtime.MTP_DRAFT_BYTES_PER_SLOT * 3072
             + MemoryModel.rows_graph(262144))
    assert setup > FP8.chunk_bytes(30)
    assert need == 262144 * FP8.kv_bytes_per_slot + state + setup + runtime.ALLOCATOR_SLACK_BYTES
    # A long prompt: the prefill phase.
    need = FP8.need(decoder_slots=262144, claim=True, prompt=200000, packed_slots=200000, seed_tokens=200000,
                    mtp_slots=200064)
    prefill = 200000 * FP8.packed_bytes_per_token + FP8.chunk_bytes(200000)
    assert prefill > runtime.DECODER_BYTES_PER_SLOT * 262144 + runtime.MTP_DRAFT_BYTES_PER_SLOT * 200064
    assert need == (runtime.DECODER_FIXED_BYTES + (runtime.INDEX_BYTES_PER_TOKEN + runtime.DRAFT_SEED_BYTES_PER_TOKEN)
                    * 200000 + prefill + runtime.ALLOCATOR_SLACK_BYTES)


def test_a_resumed_prefill_counts_the_rest_of_the_prompt_and_the_whole_draft_state():
    # From a checkpoint at 67,584 to a prompt of 75,752 with MTP: the decoder exists, the verification graph is not
    # bound to it, the draft state covers the whole prompt.
    need = FP8.need(prompt=75752, start=67584, packed_slots=75752, seed_tokens=75752, mtp_slots=75840,
                    rows_slots=262144)
    assert need == (runtime.INDEX_BYTES_PER_TOKEN * 8168 + runtime.DRAFT_SEED_BYTES_PER_TOKEN * 75752
                    + 75752 * FP8.packed_bytes_per_token + FP8.chunk_bytes(75752, start=67584)
                    + runtime.ALLOCATOR_SLACK_BYTES)


def test_a_first_request_without_warm_up_counts_its_setup():
    assert MemoryModel.first_request(fresh=False, mtp_layer=False) == 0
    assert (MemoryModel.first_request(fresh=True, mtp_layer=True)
            == runtime.FIRST_REQUEST_BYTES + runtime.MTP_LAYER_BYTES)


def test_fresh_request_is_the_need_of_a_prompt_that_fills_the_context():
    tokens = 200704
    assert FP8.fresh_request(tokens, mtp=True, claim=True) == FP8.need(
        decoder_slots=tokens, claim=True, prompt=tokens, packed_slots=tokens, seed_tokens=tokens, mtp_slots=tokens)
    assert FP8.fresh_request(tokens, mtp=True) == FP8.need(
        decoder_slots=tokens, prompt=tokens, packed_slots=tokens, seed_tokens=tokens, mtp_slots=tokens,
        rows_slots=tokens)
    # Without MTP the request allocates the engine's prompt workspace for the whole --context, unless it exists.
    assert FP8.fresh_request(tokens, mtp=False) == FP8.need(decoder_slots=tokens, prompt=tokens, packed_slots=tokens)
    assert FP8.fresh_request(tokens, mtp=False, shared_packed=True) == FP8.need(decoder_slots=tokens, prompt=tokens)


# The bound K/V of an ended long MTP request.

class Session:
    def __init__(self, run):
        self.run = run


class Run:
    pass


def decoder_with_bound(*owners):
    decoder = SpeculativeDecoder.__new__(SpeculativeDecoder)
    decoder.engine = SimpleNamespace(gpu_turn=nullcontext, dense_budget=2048)
    decoder.share_decoder_kv = True
    keys, values = {3: torch.zeros(4, dtype=torch.uint8)}, {3: torch.zeros(4, dtype=torch.uint8)}
    decoder.bound_rows = SimpleNamespace(capacity=262144, cache=SimpleNamespace(keys=keys, values=values))
    decoder.kv_owners = ()
    decoder.hold_decoder_kv(*owners)
    decoder.graphs, decoder.drafts, decoder.rows_graphs = {}, {}, {}
    return decoder


def test_an_invalidated_session_no_longer_holds_the_bound_kv():
    run = Run()
    session = Session(run)
    decoder = decoder_with_bound(run, session)
    assert decoder.bound_in_use() and not decoder.claimable(262144)
    assert not decoder.release_bound()
    session.run = None
    del run
    assert not decoder.bound_in_use() and decoder.claimable(262144)
    assert decoder.bound_kv_bytes() == 8
    assert decoder.release_bound() and decoder.bound_rows is None


def test_release_idle_keeps_bound_kv_for_a_claim_and_small_graphs():
    decoder = decoder_with_bound()
    decoder.graphs.update({1024: 1, 4096: 2})
    decoder.drafts.update({2048: 3, 160064: 4})
    decoder.rows_graphs.update({(576, 4): 5, (8192, 4): 6})
    decoder.release_idle(keep_bound=True)
    assert decoder.bound_rows is not None
    assert list(decoder.graphs) == [1024] and list(decoder.drafts) == [2048] and list(decoder.rows_graphs) == [(576, 4)]
    decoder.release_idle()
    assert decoder.bound_rows is None
    decoder.drop_graphs()
    assert not decoder.graphs and not decoder.drafts and not decoder.rows_graphs


# The memory gate and the end of a request, with the device memory numbers replaced.

class Engine(TextEngine):
    def __init__(self, reserved, *, bound=None):
        self.memory_changed, self.decoder_gate = Condition(), Lock()
        self.entered_requests = self.decoder_queue = self.pending_bytes = 0
        self.device_overhead = 0
        self.reserved, self.allocated = reserved, reserved
        self.released, self.bound_released, self.emptied = [], 0, 0
        self.mtp_decoder = bound
        # Warmed up: the first request sets nothing up.
        self.shared, self.mtp_kernel = object(), None
        self.batch_worker = None
        self.long_decoders = weakref.WeakSet()
        self.packed_prompt_owner, self.packed_prompt = None, {}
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
        self.released.append(keep_bound)
        self.reserved -= GiB

    def release_bound_kv(self):
        self.bound_released += 1
        return False


@pytest.fixture
def device(monkeypatch):
    engines = []
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda device=None: engines[-1].reserved)
    monkeypatch.setattr(torch.xpu, "memory_allocated", lambda device=None: engines[-1].allocated)
    monkeypatch.setattr(torch.xpu, "empty_cache", lambda: setattr(engines[-1], "emptied", engines[-1].emptied+1))
    return engines


def test_a_request_that_fits_passes_without_releasing(device, capsys):
    engine = Engine(20 * GiB)
    device.append(engine)
    with engine.reserve_memory(MemoryNeed(5 * GiB, new_decoder=True)):
        assert engine.pending_bytes == 5 * GiB
    assert engine.pending_bytes == 0 and not engine.released and engine.bound_released == 1
    assert "warning" not in capsys.readouterr().err


def test_release_first_then_proceed_alone_with_a_warning(device, capsys):
    engine = Engine(28 * GiB)
    device.append(engine)
    with engine.reserve_memory(MemoryNeed(5 * GiB, claim=True)):
        pass
    # One release that keeps the bound K/V the request claims; alone, it then runs.
    assert engine.released == [True] and engine.bound_released == 0
    assert "KiloArc warning" in capsys.readouterr().err


def test_the_gate_of_an_engine_without_warm_up_counts_the_first_request(device):
    engine = Engine(20 * GiB)
    engine.shared = None
    device.append(engine)
    with engine.reserve_memory(MemoryNeed(5 * GiB, new_decoder=True)):
        assert engine.pending_bytes == 5 * GiB + runtime.FIRST_REQUEST_BYTES
    assert engine.pending_bytes == 0


def test_no_gate_for_requests_without_a_long_decoder_or_prefill(device):
    engine = Engine(29 * GiB)
    device.append(engine)
    with engine.reserve_memory(MemoryNeed()):
        pass
    assert not engine.released


class WorkspaceEngine(Engine):
    """Releasing idle buffers also drops the shared prompt workspace."""
    def __init__(self, reserved, freed):
        super().__init__(reserved)
        self.packed_prompt, self.freed = {0: "workspace"}, freed

    def release_idle(self, *, keep_bound=False):
        self.released.append(keep_bound)
        self.packed_prompt = {}
        self.reserved -= self.freed


@pytest.mark.parametrize("freed, warned", [(3 * GiB, False), (GiB, True)])
def test_a_released_shared_workspace_is_counted_again(device, capsys, freed, warned):
    # The request would reuse the engine's prompt workspace (2 GiB); the release drops it, so it allocates it anew.
    engine = WorkspaceEngine(26 * GiB, freed)
    device.append(engine)
    with engine.reserve_memory(MemoryNeed(5 * GiB, new_decoder=True, packed_bytes=2 * GiB)):
        assert engine.released == [False] and engine.pending_bytes == 7 * GiB
    assert ("KiloArc warning" in capsys.readouterr().err) == warned


def test_a_kept_shared_workspace_is_not_counted(device):
    engine = WorkspaceEngine(20 * GiB, GiB)
    device.append(engine)
    with engine.reserve_memory(MemoryNeed(5 * GiB, new_decoder=True, packed_bytes=2 * GiB)):
        assert not engine.released and engine.pending_bytes == 5 * GiB


def test_ended_request_frees_its_workspace_and_redundant_bound_kv(device):
    bound = decoder_with_bound()
    engine = Engine(26 * GiB, bound=bound)
    engine.release_bound_kv = lambda: TextEngine.release_bound_kv(engine)
    device.append(engine)
    session = TextSession(engine)
    owner = engine.packed_prompt_owner = session.packed_owner
    engine.packed_prompt = {0: "workspace"}
    bound.drafts.update({2048: 1, 160064: 2})
    other = SimpleNamespace(attention={0: SimpleNamespace(keys=torch.zeros(2))})
    engine.long_decoders.add(Run())  # collected at once: not alive
    engine.finish_request(session)
    assert engine.packed_prompt == {} and engine.packed_prompt_owner is None and owner is not session.packed_owner
    assert list(bound.drafts) == [2048] and bound.bound_rows is not None
    # Another decoder for the whole --context is alive: the unused bound K/V go.
    keep = Run()
    keep.attention = other.attention
    engine.long_decoders.add(keep)
    engine.allocated = engine.reserved - 2 * GiB
    engine.finish_request(TextSession(engine))
    assert bound.bound_rows is None and engine.emptied == 1


# The startup estimate: the largest --context whose single request the gate admits, the same from any start.

class Graph:
    def __init__(self, allocated, reserved):
        self.bytes, self.reserved_bytes = allocated, reserved


class Warmed(Engine):
    """A warmed server at --context ``capacity``: allocations that do not depend on it, with MTP the bound K/V and
    verification graph of the whole --context, 16 short-prompt graphs with free blocks in their pools, the driver's
    memory beyond the allocator and the free blocks the allocator keeps after emptying its cache (``slack``, which
    varies with --context in practice)."""
    def __init__(self, capacity, *, mtp=True, slack=int(0.45 * GiB), base=20 * GiB, overhead=int(1.4 * GiB)):
        super().__init__(0)
        self.capacity, self.memory_model, self.sparse = capacity, FP8, capacity > FP8.dense_budget
        self.model = SimpleNamespace(config=SimpleNamespace(max_position_embeddings=1 << 20))
        self.short_graphs = {n: Graph(60 * 2**20, 85 * 2**20) for n in range(1, 17)}
        # A --context within the dense budget binds nothing.
        bound = FP8.kv_bytes_per_slot * capacity + FP8.rows_graph(capacity) if mtp and self.sparse else 0
        self.allocated = base + bound + 16 * 60 * 2**20
        self.reserved = self.allocated + slack + 16 * 25 * 2**20
        # Measured at warm-up, as the gate finds it.
        self.overhead = self.device_overhead = overhead
        self.slack = slack
        self.mtp_kernel = object() if mtp else None
        self.mtp_decoder = SimpleNamespace(claimable=lambda slots: self.sparse and slots == capacity,
                                           share_decoder_kv=True) if mtp else None

    def memory_budget(self):
        return 31 * GiB

    def device_used(self):
        self.device_overhead = self.overhead
        return self.reserved + self.overhead

    def release_idle(self, *, keep_bound=False):
        # The gate drops the short-prompt graphs (and their pools) and empties the allocator's cache.
        self.released.append(keep_bound)
        if self.short_graphs:
            self.allocated -= sum(graph.bytes for graph in self.short_graphs.values())
            self.short_graphs = {}
        self.reserved = self.allocated + self.slack


@pytest.mark.parametrize("mtp", [True, False])
def test_the_estimate_is_the_same_from_any_start(device, mtp):
    printed = set()
    for capacity, slack in ((262144, 0.40), (65536, 0.53), (131072, 0.37), (200704, 0.50)):
        engine = Warmed(capacity, mtp=mtp, slack=int(slack * GiB))
        device.append(engine)
        printed.add(engine.context_limit())
    assert len(printed) == 1
    limit = printed.pop()
    assert limit % 1024 == 0 and limit > 65536
    engine = Warmed(limit, mtp=mtp, slack=int(0.45 * GiB))
    device.append(engine)
    assert engine.context_limit() == limit


@pytest.mark.parametrize("mtp", [True, False])
def test_the_estimate_at_a_dense_context_is_that_of_a_long_one(device, mtp):
    engine = Warmed(262144, mtp=mtp)
    device.append(engine)
    limit = engine.context_limit()
    for capacity in (2048, 1024):
        engine = Warmed(capacity, mtp=mtp)
        device.append(engine)
        assert not engine.sparse and engine.context_limit() == limit


def test_more_slack_than_counted_lowers_the_estimate(device):
    engine = Warmed(262144)
    device.append(engine)
    limit = engine.context_limit()
    engine = Warmed(262144, slack=runtime.RESIDUAL_SLACK_BYTES + GiB)
    device.append(engine)
    assert engine.context_limit() < limit


@pytest.mark.parametrize("mtp", [True, False])
def test_the_gate_admits_a_request_that_fills_the_estimate(device, capsys, mtp):
    engine = Warmed(262144, mtp=mtp)
    device.append(engine)
    limit = engine.context_limit()
    capsys.readouterr()
    for capacity, warned in ((limit, False), (limit + 8192, True)):
        engine = Warmed(capacity, mtp=mtp)
        device.append(engine)
        need = FP8.fresh_request(capacity, mtp=mtp, claim=mtp)
        with engine.reserve_memory(MemoryNeed(need, new_decoder=not mtp, claim=mtp)):
            pass
        # Memory is short at the estimate already: the gate releases the short-prompt graphs first.
        assert engine.released and ("KiloArc warning" in capsys.readouterr().err) == warned


def gate_session(tokens, *, mtp, packed_prompt=None):
    """A new session on an engine at --context ``tokens`` whose MTP verification graph holds K/V to take over."""
    engine = SimpleNamespace(
        dense_budget=2048, capacity=tokens, defer_index=True, sparse=True, memory_model=FP8, mtp_drafts=3,
        ops=SimpleNamespace(sparse_prompt_strided=object(), sparse_prompt_packed=object()),
        short_graph=lambda length, visual: False, claim_hooks=[], packed_prompt=packed_prompt or {},
        mtp_decoder=SimpleNamespace(claimable=lambda slots: slots == tokens, share_decoder_kv=True,
                                    bound_rows=SimpleNamespace(capacity=tokens)) if mtp else None)
    session = TextSession.__new__(TextSession)
    session.engine, session.run, session.cached, session.visual_id, session.restore_to = engine, None, [], None, 0
    return session


@pytest.mark.parametrize("mtp", [True, False])
def test_the_gate_counts_a_full_prompt_as_the_estimate_does(mtp):
    tokens = 200704
    need = gate_session(tokens, mtp=mtp)._memory_need(list(range(tokens)), tokens, None, mtp)
    assert need.bytes == FP8.fresh_request(tokens, mtp=mtp, claim=mtp) and need.claim == mtp
    if not mtp:
        # With the engine's prompt workspace in place, the gate counts it apart (it may release it).
        need = gate_session(tokens, mtp=False, packed_prompt={0: "workspace"})._memory_need(
            list(range(tokens)), tokens, None, False)
        assert need.bytes == FP8.fresh_request(tokens, mtp=False, shared_packed=True)
        assert need.packed_bytes == tokens * FP8.packed_bytes_per_token


@pytest.mark.parametrize("workspace", [False, True])
def test_a_resumed_prompt_without_mtp_counts_the_shared_workspace_apart(workspace):
    # From a checkpoint at 67,584 to a prompt of 75,752 without MTP: the engine's prompt workspace covers the whole
    # --context; when it exists the gate counts it only if it releases it first.
    session = gate_session(262144, mtp=False, packed_prompt={0: "workspace"} if workspace else None)
    session.restore_to, session.restore_draft = 67584, False
    need = session._resume_need(list(range(75752)), 75752 + 32, False)
    packed = 262144 * FP8.packed_bytes_per_token
    assert need.bytes == FP8.need(prompt=75752, start=67584, packed_slots=0 if workspace else 262144)
    assert need.packed_bytes == (packed if workspace else 0) and not need.new_decoder


def test_a_continuation_into_a_new_decoder_counts_the_gathered_kv():
    # A conversation of 128,681 cached tokens (decoded with MTP) continues without MTP: its decoder has the other
    # attention mode, so the cached K/V and the 31 new rows are gathered into one copy before a new decoder for the
    # whole --context takes them in (measured on the B70: 4.26 GiB allocated at the peak, fp8, 262144).
    tokens = 262144
    session = gate_session(tokens, mtp=False)
    session.cached = list(range(128681))
    session.run = SimpleNamespace(slot_positions=torch.arange(tokens))
    session.rope_delta, session.defer_index, session.use_dense_av = 0, False, False
    need = session._memory_need(list(range(128712)), 128712 + 32, None, False)
    assert need.new_decoder and need.bytes == FP8.need(decoder_slots=tokens, prompt=128712, start=128681,
                                                       copy_slots=128712)
    assert need.bytes - runtime.ALLOCATOR_SLACK_BYTES > 4.26 * GiB
