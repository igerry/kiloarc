"""Prefix reuse bookkeeping: chunk boundaries, the checkpoint a prompt resumes from, the saved state, and the
anonymous conversations the server keeps."""
from types import SimpleNamespace

import pytest
import torch

import qwen4_prefix as prefix
from qwen4_prefix import Checkpoints, boundaries, choose_boundary, common_prefix, on_grid, thinning_choice
from qwen4_runtime import MemoryNeed, TextEngine

FIRST, CHUNK = 2048, 8192


def test_boundaries_follow_the_fresh_prefill_grid():
    assert boundaries(2047, FIRST, CHUNK) == []
    assert boundaries(2048, FIRST, CHUNK) == [2048]
    assert boundaries(30000, FIRST, CHUNK) == [2048, 10240, 18432, 26624]
    assert on_grid(26624, FIRST, CHUNK) and on_grid(2048, FIRST, CHUNK)
    assert not on_grid(0, FIRST, CHUNK) and not on_grid(4096, FIRST, CHUNK) and not on_grid(31500, FIRST, CHUNK)


@pytest.mark.parametrize("a,b,expected", [
    ([], [1], 0), ([1, 2, 3], [1, 2, 3], 3), ([1, 2, 3], [1, 2, 3, 4], 3), ([1, 2, 3], [1, 9, 3], 1),
    ([5], [6], 0)])
def test_common_prefix(a, b, expected):
    assert common_prefix(a, b) == expected


def test_common_prefix_across_blocks():
    a = list(range(20000))
    for fork in (0, 4095, 4096, 4097, 12288, 19999):
        b = a[:fork] + [-1] + a[fork+1:]
        assert common_prefix(a, b, block=4096) == fork
    assert common_prefix(a, a + [1], block=4096) == 20000


def test_choose_boundary():
    grid = boundaries(30000, FIRST, CHUNK)
    # An agent's next prompt extends the previous one: the last boundary below the old prompt's end.
    assert choose_boundary(grid, common=30000, prompt=31500, prefilled=30000) == 26624
    # A fork in the middle.
    assert choose_boundary(grid, common=13000, prompt=22000, prefilled=30000) == 10240
    # The shared prefix ends exactly on a boundary: usable without MTP, the one before with MTP (the draft row
    # of the boundary's last position reads the next token).
    assert choose_boundary(grid, common=18432, prompt=22432, prefilled=30000) == 18432
    assert choose_boundary(grid, common=18432, prompt=22432, prefilled=30000, mtp=True) == 10240
    # At least one token is left to prefill.
    assert choose_boundary(grid, common=18432, prompt=18432, prefilled=30000) == 10240
    # Not past the retained prompt (its later positions were decoded, not prefilled).
    assert choose_boundary([2048, 10240], common=12000, prompt=13000, prefilled=10240) == 10240
    assert choose_boundary(grid, common=2048, prompt=5000, prefilled=30000, mtp=True) == 0
    assert choose_boundary([], common=30000, prompt=31500, prefilled=30000) == 0
    assert choose_boundary(grid, common=1500, prompt=21500, prefilled=30000) == 0


def test_thinning_keeps_the_newest_and_spreads_the_rest():
    grid = boundaries(150000, FIRST, CHUNK)
    assert thinning_choice(grid[-4:]) is None
    assert thinning_choice([2048], keep=1) is None
    order = []
    positions = list(grid)
    while (drop := thinning_choice(positions)) is not None:
        order.append(drop)
        positions.remove(drop)
    assert positions == grid[-4:]
    # The first ones dropped leave gaps of two chunks, not a hole at the bottom.
    first = sorted(order[:len(grid)//2 - 2])
    assert all(b - a >= 2 * CHUNK for a, b in zip(first, first[1:]))


class Layer(SimpleNamespace):
    pass


def make_cache(fill=0.0):
    """Two DeltaNet layers and an attention layer carrying the PLE histories (layer 2 is attention)."""
    linear = lambda: Layer(conv_states={0: torch.full((2, 3), fill)}, recurrent_states={0: torch.full((4,), fill)},
                           cumulative_length_linear=torch.tensor([int(fill)]), is_initialized=True)
    attention = Layer(keys=torch.zeros(1, 2, 8, 4), values=torch.zeros(1, 2, 8, 4),
                      compressed_states={"indexer": torch.zeros(1, 2, 4)}, compression_tails={"indexer": torch.zeros(1, 4, 4)},
                      conv_states={1: torch.full((1, 5), fill), 2: torch.full((1, 3), fill)})
    return SimpleNamespace(layers=[linear(), linear(), attention])


def checkpoints():
    return Checkpoints({2}, first=FIRST, chunk=CHUNK)


def test_pieces_split_large_copies_and_cover_every_element():
    source = torch.arange(2 * 3 * 50 * 4, dtype=torch.float32).view(2, 3, 50, 4)[:, :, 5:45]
    target = torch.zeros(2, 3, 40, 4)
    limit = 400  # bytes: one row of 3 x 40 x 4 floats is 1,920 bytes, so rows split further
    pieces = list(prefix._pieces(source, target, limit))
    assert len(pieces) > 1
    for piece, part in pieces:
        assert piece.shape == part.shape and piece.numel() * piece.element_size() <= limit
        part.copy_(piece)
    assert torch.equal(target, source)
    whole = list(prefix._pieces(source, target, 10**9))
    assert len(whole) == 1 and whole[0][0] is source


def test_checkpoint_saves_and_restores_state_but_not_kv():
    saved = checkpoints()
    saved.begin([1] * 12000, None, 0, 0)
    saved.take(2048, make_cache(1.0))
    saved.take(4000, make_cache(9.0))  # off the grid: ignored
    saved.take(10240, make_cache(2.0))
    assert sorted(saved.states) == [2048, 10240]
    keys = {key for key, _ in prefix.state_fields(make_cache(), {2})}
    assert (2, "keys", None) not in keys and (2, "compressed_states", "indexer") not in keys
    assert (2, "conv_states", 1) in keys and (0, "recurrent_states", 0) in keys
    target = make_cache(7.0)
    assert saved.matches(2048, target)
    saved.restore(2048, target)
    assert torch.equal(target.layers[0].recurrent_states[0], torch.ones(4))
    assert torch.equal(target.layers[2].conv_states[1], torch.ones(1, 5))
    assert torch.equal(target.layers[2].keys, torch.zeros(1, 2, 8, 4))
    other = make_cache()
    other.layers[1].recurrent_states[0] = torch.zeros(5)
    assert not saved.matches(2048, other) and not saved.matches(18432, target)
    with pytest.raises(RuntimeError):
        saved.restore(2048, other)


def test_resuming_keeps_earlier_checkpoints_and_reuses_later_buffers():
    saved = checkpoints()
    ids = list(range(30000))
    saved.begin(ids, None, 0, 0)
    for position in boundaries(30000, FIRST, CHUNK):
        saved.take(position, make_cache(float(position)))
    buffer = saved.states[26624][(0, "recurrent_states", 0)]
    new = ids[:13000] + [-1] * 9000
    assert saved.boundary_for(new, None, 0, mtp=False) == 10240
    saved.begin(new, None, 0, 10240)
    assert sorted(saved.states) == [2048, 10240] and saved.ids == new
    saved.take(18432, make_cache(5.0))
    # The buffers of a dropped checkpoint hold the next one.
    assert any(state[(0, "recurrent_states", 0)] is buffer for state in saved.states.values())
    saved.release_spare()
    assert saved.spare == []
    # Images must match: a different set, or none, never resumes.
    assert saved.boundary_for(new + [1], (b"image",), 0, mtp=False) == 0


def fake_seed(length, capacity=16, ratio=4):
    keys = torch.arange(capacity, dtype=torch.float32).view(1, 1, capacity, 1).expand(1, 2, capacity, 3).clone()
    layer = Layer(keys=keys[:, :, :length], values=-keys[:, :, :length], is_initialized=True,
                  compressed_states={"indexer": torch.arange(length // ratio, dtype=torch.float32).view(1, -1, 1)},
                  compression_tails={"indexer": torch.full((1, ratio, 1), float(length))})
    return SimpleNamespace(storage=(keys, -keys), length=length, cache=SimpleNamespace(layers=[layer]))


def test_draft_state_is_kept_once_and_cut_back_on_reuse():
    saved = Checkpoints({2}, first=4, chunk=4)
    saved.begin(list(range(13)), None, 0, 0)
    for position in (4, 8, 12):
        seed = fake_seed(position)
        saved.take(position, make_cache(), SimpleNamespace(seed=seed))
    seed = fake_seed(12)
    saved.keep_draft(seed, 0)
    assert saved.draft_length == 12 and sorted(saved.draft_tails) == [4, 8, 12]
    # With MTP a boundary needs the draft state; without, any checkpoint serves.
    assert sorted(saved.usable(True)) == [4, 8, 12]
    empty = (torch.zeros(1, 2, 16, 3), torch.zeros(1, 2, 16, 3))
    draft = SimpleNamespace(seed=SimpleNamespace(storage=empty, length=0, cache=SimpleNamespace(
        layers=[Layer(is_initialized=True, keys=None, values=None, compressed_states={}, compression_tails={})])),
        offset=0)
    saved.restore_draft(8, draft, "cpu")
    layer = draft.seed.cache.layers[0]
    assert draft.seed.length == draft.offset == 8
    assert torch.equal(layer.keys, seed.storage[0][:, :, :8]) and torch.equal(layer.values, seed.storage[1][:, :, :8])
    assert torch.equal(empty[0][:, :, 8:], torch.zeros(1, 2, 8, 3))
    assert layer.compressed_states["indexer"].size(1) == 2
    assert torch.equal(layer.compression_tails["indexer"], torch.full((1, 4, 1), 8.0))
    # Resuming at 8 without MTP leaves the draft state valid only up to 8.
    saved.begin(list(range(20)), None, 0, 8)
    assert saved.draft_length == 8 and sorted(saved.usable(True)) == [4, 8]
    before = saved.host_bytes()
    saved.drop(4)
    assert sorted(saved.usable(True)) == [8] and saved.host_bytes() < before


# ---------------------------------------------------------------- anonymous conversations of the server

class FakeCheckpoints:
    def __init__(self, positions=(), size=1):
        self.states = {p: None for p in positions}
        self.size = size

    def host_bytes(self):
        return self.size * len(self.states)

    def drop(self, position):
        self.states.pop(position)

    def release_spare(self):
        pass


class FakeSession:
    def __init__(self, engine):
        self.engine, self.managed, self.run, self.checkpoints = engine, False, None, None
        self.ids = []

    def enable_prefix_reuse(self):
        self.checkpoints = FakeCheckpoints()

    def reuse_length(self, ids, visual=None):
        if self.run is None:
            return 0
        return max((b for b in self.checkpoints.states if b <= min(common_prefix(self.ids, ids), len(ids) - 1)),
                   default=0)

    def serve(self, ids, positions):
        """What a request leaves behind: its prompt and checkpoints."""
        self.ids, self.run = ids, object()
        self.checkpoints.states = {p: None for p in positions}

    def invalidate(self):
        self.run = None
        if self.checkpoints is not None:
            self.checkpoints.states = {}


class FakeEngine:
    prefix_reuse = True
    batch_worker = None
    dense_budget = 2048

    mtp_decoder = None

    def __init__(self):
        self.release_hooks, self.claim_hooks, self.finished = [], [], []

    def session(self):
        return FakeSession(self)

    def finish_request(self, session, keep=False):
        self.finished.append(keep)
        if not keep:
            session.invalidate()

    def memory_released(self):
        pass


@pytest.fixture
def sessions():
    from qwen4_http import Sessions
    return Sessions(FakeEngine(), anonymous=2, host_bytes=100)


def request(sessions, ids, positions=None):
    with sessions.open(None, SimpleNamespace(ids=ids, visual=None)) as session:
        if positions is not None:
            session.serve(ids, positions)
    return session


def test_a_conversation_is_resumed_by_its_next_request(sessions):
    first = request(sessions, list(range(30000)), [2048, 10240, 18432, 26624])
    second = request(sessions, list(range(31500)), [2048, 10240, 18432, 26624])
    assert second is first and sessions.conversations[0].session is first
    # A prompt without a long prefix starts its own conversation.
    other = request(sessions, [7] * 9000, [2048])
    assert other is not first and len(sessions.conversations) == 2


def test_short_or_failed_requests_are_not_kept(sessions):
    request(sessions, [1] * 100)
    assert sessions.conversations == [] and sessions.engine.finished == [False]
    # Choices after the first and requests without a prompt are one-off sessions.
    with sessions.open(None) as session:
        assert session.checkpoints is None


def test_least_recently_used_conversation_goes(sessions):
    a = request(sessions, [1] * 12000, [2048, 10240])
    b = request(sessions, [2] * 12000, [2048, 10240])
    c = request(sessions, [3] * 12000, [2048, 10240])
    assert [e.session for e in sessions.conversations] == [b, c]
    assert a.run is None
    # The best match wins, not the most recent.
    again = request(sessions, [2] * 12000 + [5], [2048, 10240])
    assert again is b and [e.session for e in sessions.conversations] == [c, b]


def test_a_conversation_in_use_is_not_shared(sessions):
    ids = [1] * 12000
    first = request(sessions, ids, [2048, 10240])
    with sessions.open(None, SimpleNamespace(ids=ids + [2], visual=None)) as busy:
        assert busy is first
        other = request(sessions, ids + [3], [2048, 10240])
        assert other is not first
    assert {e.session for e in sessions.conversations} == {first, other}


def test_host_budget_thins_then_drops(sessions):
    grid = boundaries(80000, FIRST, CHUNK)
    old = request(sessions, [1] * 80000, grid)
    new = request(sessions, [2] * 80000, grid)
    # 2 x 10 checkpoints of one byte against a budget of 100: nothing to do yet.
    assert len(old.checkpoints.states) == len(grid)
    sessions.host_bytes = 12
    request(sessions, [2] * 80001, grid)
    # The older conversation was thinned to its newest checkpoints first, then dropped.
    assert old.run is None and len(sessions.conversations) == 1
    assert sorted(new.checkpoints.states)[-4:] == grid[-4:] and new.checkpoints.host_bytes() <= 12


def test_memory_pressure_drops_idle_conversations(sessions):
    kept = request(sessions, [1] * 12000, [2048, 10240])
    for hook in sessions.engine.release_hooks:
        hook()
    assert sessions.conversations == [] and kept.run is None


def test_a_new_long_mtp_request_takes_the_bound_kv_from_an_idle_conversation(sessions):
    bound, other = torch.zeros(4), torch.zeros(4)
    sessions.engine.mtp_decoder = SimpleNamespace(bound_rows=SimpleNamespace(cache=SimpleNamespace(keys={3: bound})))
    holder = request(sessions, [1] * 12000, [2048, 10240])
    holder.run = SimpleNamespace(attention={3: SimpleNamespace(keys=bound)})
    keeper = request(sessions, [2] * 12000, [2048, 10240])
    keeper.run = SimpleNamespace(attention={3: SimpleNamespace(keys=other)})
    for hook in sessions.engine.claim_hooks:
        hook()
    # Only the conversation whose decoder uses the bound K/V gives way.
    assert holder.run is None and [item.session for item in sessions.conversations] == [keeper]
    sessions.engine.mtp_decoder = None
    for hook in sessions.engine.claim_hooks:
        hook()
    assert [item.session for item in sessions.conversations] == [keeper]


# The memory gate when a retained conversation holds the bound K/V a new long MTP request could take over.

GiB = 2**30


class GateEngine(TextEngine):
    def __init__(self, reserved):
        from contextlib import nullcontext
        from threading import Condition, Lock
        self.memory_changed, self.decoder_gate = Condition(), Lock()
        self.entered_requests = self.decoder_queue = self.pending_bytes = 0
        self.device_overhead, self.device, self.capacity = 0, None, 262144
        self.reserved = reserved
        self.shared, self.mtp_kernel = object(), None
        self.held = True  # a retained idle conversation holds the bound K/V
        self.mtp_decoder = SimpleNamespace(claimable=lambda slots: not self.held)
        self.released, self.bound_released = [], 0
        self._turn = nullcontext

    def gpu_turn(self):
        return self._turn()

    def memory_budget(self):
        return 30 * GiB

    def device_used(self):
        return self.reserved

    def release_idle(self, *, keep_bound=False):
        # The release hooks drop the retained conversation (and its decoder); the bound K/V stay if kept.
        self.released.append(keep_bound)
        self.held = False
        self.reserved -= GiB

    def release_bound_kv(self):
        if not self.held:
            self.bound_released += 1


@pytest.fixture
def gate(monkeypatch):
    engines = []
    monkeypatch.setattr(torch.xpu, "memory_reserved", lambda device=None: engines[-1].reserved)
    return engines


def test_the_gate_takes_over_bound_kv_that_a_released_conversation_held(gate):
    engine = GateEngine(26 * GiB)
    gate.append(engine)
    need = MemoryNeed(6 * GiB, new_decoder=True, claim_bytes=2 * GiB)
    with engine.reserve_memory(need):
        # Released once, keeping the bound K/V; the request now counts only what it allocates besides them.
        assert engine.released == [True] and engine.bound_released == 0
        assert engine.pending_bytes == 2 * GiB


def test_without_a_possible_claim_the_gate_still_frees_bound_kv(gate):
    engine = GateEngine(26 * GiB)
    gate.append(engine)
    with engine.reserve_memory(MemoryNeed(6 * GiB, new_decoder=True)):
        assert engine.released == [False] and engine.bound_released == 1
        assert engine.pending_bytes == 6 * GiB
