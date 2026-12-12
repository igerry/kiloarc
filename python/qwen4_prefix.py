"""Reuse of an earlier prompt's prefix through exact checkpoints at prompt-chunk boundaries.

A long prompt is prefilled in fixed chunks: the dense budget first, then sparse chunks, so chunk boundaries fall
at ``dense_budget + sparse_chunk * k``. At every boundary the state that one chunk hands to the next and that
attention does not keep by position (DeltaNet recurrent and convolution states, the PLE convolution history) is
copied to host memory. A later prompt that shares a prefix with the retained one restores the state at the
largest boundary inside the shared prefix, cuts the K/V and the compressed index back to that boundary and
prefills the rest in exactly the chunks a fresh prefill of the whole prompt would use from there. Each chunk then
computes what it computes in a fresh prefill, so the result is bit-identical to prefilling the whole prompt; only
the time to the first token changes.

With MTP the draft model's state at the boundary is needed too. Its K/V below a boundary depend only on the
prompt up to one token past it, so they are kept once per conversation (in host memory, cut back on reuse); only
the draft index tail is kept per boundary, and the draft index pools are a prefix of the final ones.
"""
import threading

import torch

# Host memory for the checkpoints of all retained conversations. One checkpoint is about 62 MiB (30
# DeltaNet layers of FP32 state and the convolution histories), the draft K/V 2 KiB per prompt token: a
# 256K-token conversation needs about 2.4 GiB. Past the budget, checkpoints of the least recently used
# conversation are thinned (see ``thinning_choice``) and finally dropped.
HOST_BYTES = 4 * 2**30
# Thinning keeps the newest checkpoints of a conversation: the next request of an agent usually extends the
# previous prompt and resumes at one of them.
KEEP_NEWEST = 4


def boundaries(length, first, chunk):
    """Chunk boundaries of a fresh prefill that lie at or below ``length``."""
    out, position = [], first
    while position <= length:
        out.append(position)
        position += chunk
    return out


def on_grid(position, first, chunk):
    """Whether a fresh prefill has a chunk boundary at ``position``."""
    return position >= first and (position - first) % chunk == 0


def common_prefix(a, b, *, block=4096):
    """Length of the longest common prefix of two ID lists (block-wise list comparisons, which run in C)."""
    n = min(len(a), len(b))
    start = 0
    while start < n:
        stop = min(n, start + block)
        if a[start:stop] != b[start:stop]:
            return next(i for i in range(start, stop) if a[i] != b[i])
        start = stop
    return n


def choose_boundary(positions, *, common, prompt, prefilled, mtp=False):
    """The checkpoint to resume a new prompt from, or 0 when none can be used.

    ``positions``: boundaries with a checkpoint (with MTP, those that also have the draft state);
    ``common``: length of the prefix the new prompt shares with the retained one; ``prompt``: length of the
    new prompt; ``prefilled``: length of the retained prompt. At least one token must be left to prefill. With
    MTP the draft row of position p reads token p+1, so that token must be shared as well."""
    limit = min(common, prompt - 1, prefilled)
    if mtp:
        limit = min(limit, common - 1)
    return max((b for b in positions if b <= limit), default=0)


def thinning_choice(positions, keep=KEEP_NEWEST):
    """The checkpoint to drop when host memory is short, or None when only the newest ``keep`` remain.

    Among the older ones, drop the one whose removal leaves the smallest gap between its neighbours, so the
    remaining checkpoints stay evenly spread (a prompt pruned in its middle resumes from an older one)."""
    ordered = sorted(positions)
    older = ordered[:-keep] if keep else ordered
    if not older:
        return None
    best, gap = None, None
    for i, position in enumerate(older):
        below = ordered[i-1] if i else 0
        above = ordered[i+1]
        if gap is None or above - below < gap:
            best, gap = position, above - below
    return best


def state_fields(cache, attention_ids):
    """(key, tensor) of the cache state a chunk hands to the next one: every tensor of the DeltaNet layers and
    whatever attention layers carry besides their K/V and compressed index (the PLE histories)."""
    skip = {"keys", "values", "compressed_states", "compression_tails"}
    for i, layer in enumerate(cache.layers):
        for name, value in vars(layer).items():
            if i in attention_ids and name in skip:
                continue
            if torch.is_tensor(value):
                yield (i, name, None), value
            elif isinstance(value, dict):
                for key, item in value.items():
                    if torch.is_tensor(item):
                        yield (i, name, key), item


def cache_field(cache, key):
    i, name, item = key
    value = getattr(cache.layers[i], name)
    return value if item is None else value[item]


# Copies between the GPU and the checkpoints go through two pinned buffers of this size, allocated once.
STAGING_BYTES = 64 * 2**20
ALIGN = 256


def _pieces(source, target, limit):
    """Split a (source, target) pair of equal shape into pieces of at most ``limit`` bytes."""
    size = source.numel() * source.element_size()
    if size <= limit:
        yield source, target
        return
    dim = next(d for d in range(source.dim()) if source.size(d) > 1)
    length = source.size(dim)
    step = max(1, length * limit // size)
    for start in range(0, length, step):
        count = min(step, length - start)
        yield from _pieces(source.narrow(dim, start, count), target.narrow(dim, start, count), limit)


class Staging:
    """Moves checkpoints between the GPU and ordinary host memory through two pinned buffers.

    The checkpoints themselves live in ordinary (pageable) memory: pinned memory is mapped into the GPU's address
    space, shows as GTT like memory the driver spills, and the caching host allocator keeps it after it is freed.
    Copies to or from pageable memory are slow and synchronous, so they go through the pinned buffers: a copy to
    the host is queued on the current stream and reaches its host tensor when its buffer is needed again or on
    ``settle``; a copy to the GPU is written into a buffer and queued from there. Each buffer is reused only after
    the copies queued through it have finished. (Queuing the copies to the host on a stream of their own, from
    device copies of the sources, was measured no faster.)"""

    def __init__(self, size=STAGING_BYTES, count=2):
        self.size, self.count = size, count
        self.buffers, self.events = [None] * count, [None] * count
        self.pending = [[] for _ in range(count)]
        self.turn, self.used = 0, 0
        self.lock = threading.RLock()

    def _settle(self, k):
        if self.events[k] is not None:
            self.events[k].synchronize()
            self.events[k] = None
        for staged, host in self.pending[k]:
            host.copy_(staged)
        self.pending[k] = []

    def settle(self):
        """Finish every queued copy to the host (the host tensors were made in inference mode: so is the copy)."""
        with self.lock, torch.inference_mode():
            for k in range(self.count):
                self._settle(k)

    def _region(self, tensor, device):
        """A pinned region for ``tensor``'s shape and dtype, in the current buffer or the next one."""
        size = tensor.numel() * tensor.element_size()
        if self.buffers[self.turn] is None or self.used + size > self.size:
            self._record(device)
            self.turn = (self.turn + 1) % self.count
            self._settle(self.turn)
            if self.buffers[self.turn] is None:
                self.buffers[self.turn] = torch.empty(self.size, dtype=torch.uint8, pin_memory=True)
            self.used = 0
        region = self.buffers[self.turn][self.used:self.used + size].view(tensor.dtype).view(tensor.shape)
        self.used += -(-size // ALIGN) * ALIGN
        return region

    def _record(self, device):
        if self.buffers[self.turn] is not None and self.used:
            event = getattr(torch, device.type).Event()
            event.record()
            self.events[self.turn] = event

    def to_host(self, pairs):
        """Queue copies of device tensors into host tensors: ``pairs`` of (device source, host target)."""
        with self.lock, torch.inference_mode():
            device = None
            for source, target in pairs:
                device = source.device
                for piece, host in _pieces(source, target, self.size):
                    staged = self._region(piece, device)
                    staged.copy_(piece, non_blocking=True)
                    self.pending[self.turn].append((staged, host))
            if device is not None:
                self._record(device)

    def to_device(self, pairs):
        """Queue copies of host tensors into device tensors: ``pairs`` of (host source, device target)."""
        with self.lock, torch.inference_mode():
            self.settle()
            device = None
            for source, target in pairs:
                device = target.device
                for host, piece in _pieces(source, target, self.size):
                    staged = self._region(host, device)
                    staged.copy_(host)
                    piece.copy_(staged, non_blocking=True)
            if device is not None:
                self._record(device)


STAGING = Staging()


def host_copies(tensors, into=None):
    """Host copies of tensors (queued through ``STAGING`` for device tensors; done on return for host ones).
    ``into``: host tensors of an earlier checkpoint to write into, by position, where shape and dtype agree."""
    out, queued = [], []
    for k, tensor in enumerate(tensors):
        target = None if into is None else into[k]
        if target is None or target.shape != tensor.shape or target.dtype != tensor.dtype:
            target = torch.empty(tensor.shape, dtype=tensor.dtype)
        if tensor.device.type == "cpu":
            target.copy_(tensor)
        else:
            queued.append((tensor, target))
        out.append(target)
    if queued:
        STAGING.to_host(queued)
    return out


def device_copies(pairs):
    """Copy host tensors into device (or host) tensors: ``pairs`` of (host source, target)."""
    queued = []
    for source, target in pairs:
        if target.device.type == "cpu":
            target.copy_(source)
        else:
            queued.append((source, target))
    if queued:
        STAGING.to_device(queued)


def nbytes(tensors):
    return sum(t.numel() * t.element_size() for t in tensors)


class Checkpoints:
    """The checkpoints of one session's prompt, in host memory.

    ``ids`` is the prompt they belong to; ``states`` maps a boundary to its saved cache state. With MTP:
    ``draft_tails`` maps a boundary to the draft index tail there, ``draft_rows`` holds the draft K/V of the
    prompt as (start, keys, values) pieces, ``draft_pools`` the draft index pools at the end of the prompt."""

    def __init__(self, attention_ids, *, first, chunk):
        self.attention_ids = frozenset(attention_ids)
        self.first, self.chunk = first, chunk
        self.clear()

    def clear(self):
        self.ids, self.visual_id, self.rope_delta = [], None, 0
        self.states, self.draft_tails = {}, {}
        self.draft_rows, self.draft_pools = [], None
        self.spare = []

    @property
    def draft_length(self):
        return self.draft_rows[-1][0] + self.draft_rows[-1][1].size(2) if self.draft_rows else 0

    def usable(self, mtp):
        """Boundaries a request can resume from (with MTP: those with the draft state as well)."""
        if not mtp:
            return self.states.keys()
        return [b for b in self.states if b in self.draft_tails and b <= self.draft_length]

    def boundary_for(self, ids, visual_id, rope_delta, *, mtp):
        """The boundary a new prompt can resume from, 0 if none. Images must be the same and in the same order
        (positions, rotary offsets and the vision embeddings of the prefix then match a fresh prefill)."""
        if not self.states or visual_id != self.visual_id or rope_delta != self.rope_delta:
            return 0
        common = common_prefix(self.ids, ids)
        return choose_boundary(self.usable(mtp), common=common, prompt=len(ids), prefilled=len(self.ids),
                               mtp=mtp)

    def begin(self, ids, visual_id, rope_delta, start):
        """A prefill of ``ids`` resumes at ``start`` (0: a fresh prefill). Checkpoints past ``start`` belong to
        the old prompt only; their buffers are kept for the new ones."""
        # A spare buffer may only be written again once the copy queued into it has arrived.
        STAGING.settle()
        if not start:
            self.spare.extend(self.states.values())
            self.states, self.draft_tails = {}, {}
            self.draft_rows, self.draft_pools = [], None
        else:
            for position in [p for p in self.states if p > start]:
                self.spare.append(self.states.pop(position))
            self.draft_tails = {p: t for p, t in self.draft_tails.items() if p <= start}
            rows = []
            for begin, keys, values in self.draft_rows:
                if begin < start:
                    end = min(start, begin + keys.size(2))
                    rows.append((begin, keys[:, :, :end-begin], values[:, :, :end-begin]))
            self.draft_rows = rows
        self.ids, self.visual_id, self.rope_delta = list(ids), visual_id, rope_delta

    def take(self, position, cache, draft=None):
        """Save the state after the prefill chunk that ends at ``position`` (called on the model stream)."""
        if not on_grid(position, self.first, self.chunk):
            return
        spare = self.spare.pop() if self.spare else {}
        fields = list(state_fields(cache, self.attention_ids))
        copies = host_copies([tensor for _, tensor in fields], [spare.get(key) for key, _ in fields])
        self.states[position] = {key: copy for (key, _), copy in zip(fields, copies)}
        seed = None if draft is None else draft.seed
        if seed is not None and seed.length == position:
            tails = seed.cache.layers[0].compression_tails
            if "indexer" in tails:
                self.draft_tails[position], = host_copies([tails["indexer"]])

    def keep_draft(self, seed, start):
        """Save the draft K/V of a finished draft prefill from ``start`` on, and its index pools."""
        if seed is None or seed.storage is None or seed.length <= start:
            return
        keys, values = seed.storage
        keys, values = host_copies([keys[:, :, start:seed.length], values[:, :, start:seed.length]])
        self.draft_rows.append((start, keys, values))
        pools = seed.cache.layers[0].compressed_states.get("indexer")
        self.draft_pools = None if pools is None else host_copies([pools])[0]

    def matches(self, position, cache):
        """Whether the saved state at ``position`` has the layout of the cache's state."""
        saved = self.states.get(position)
        if saved is None:
            return False
        fields = dict(state_fields(cache, self.attention_ids))
        return fields.keys() == saved.keys() and all(
            fields[k].shape == t.shape and fields[k].dtype == t.dtype for k, t in saved.items())

    def restore(self, position, cache):
        """Write the checkpoint at ``position`` into the cache's own tensors."""
        saved = self.states[position]
        fields = dict(state_fields(cache, self.attention_ids))
        if fields.keys() != saved.keys() or any(fields[k].shape != t.shape or fields[k].dtype != t.dtype
                                                for k, t in saved.items()):
            raise RuntimeError("the decoder cache does not match the saved prefix state")
        device_copies([(host, fields[key]) for key, host in saved.items()])

    def restore_draft(self, position, draft, device):
        """Seed a new draft prefill with the draft state at ``position``, as if it had prefilled up to there."""
        seed = draft.seed
        keys, values = seed.storage
        copies = []
        for begin, saved_keys, saved_values in self.draft_rows:
            end = min(position, begin + saved_keys.size(2))
            if begin < end:
                copies += [(saved_keys[:, :, :end-begin], keys[:, :, begin:end]),
                           (saved_values[:, :, :end-begin], values[:, :, begin:end])]
        device_copies(copies)
        copies = []
        layer = seed.cache.layers[0]
        if not layer.is_initialized:
            layer.lazy_initialization(keys, values)
        layer.keys, layer.values = keys[:, :, :position], values[:, :, :position]
        if position in self.draft_tails:
            ratio = self.draft_tails[position].size(1)
            pools, tail = self.draft_pools[:, :position//ratio], self.draft_tails[position]
            layer.compressed_states["indexer"] = torch.empty(pools.shape, dtype=pools.dtype, device=device)
            layer.compression_tails["indexer"] = torch.empty(tail.shape, dtype=tail.dtype, device=device)
            copies += [(pools, layer.compressed_states["indexer"]), (tail, layer.compression_tails["indexer"])]
        device_copies(copies)
        seed.length = position
        draft.offset = position

    def drop(self, position):
        self.states.pop(position, None)
        self.draft_tails.pop(position, None)

    def host_bytes(self):
        total = sum(nbytes(state.values()) for state in self.states.values())
        total += nbytes(self.draft_tails.values())
        # A piece cut back on reuse still holds its whole buffer.
        total += sum(keys.untyped_storage().nbytes() + values.untyped_storage().nbytes()
                     for _, keys, values in self.draft_rows)
        if self.draft_pools is not None:
            total += nbytes((self.draft_pools,))
        return total

    def release_spare(self):
        self.spare = []
