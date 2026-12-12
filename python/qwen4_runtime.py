"""Stateful text generation over the native Linux Qwen4 decoder."""
from collections import deque
from contextlib import ExitStack, contextmanager, nullcontext
from copy import deepcopy
from functools import partial
from dataclasses import dataclass
import gc
import json
import math
import os
import random
from threading import Condition, Lock
import sys
from time import perf_counter
from unittest.mock import patch
import weakref

# As in qwen4_w4_decode, for programs that start here.
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")

import torch
from transformers import AutoTokenizer

from qwen4_chunk_prefill import ChunkPrefill
from qwen4_controls import ControlBuffers, Features
import qwen4_kv
from qwen4_long_prompt import LongPrompt
from qwen4_prefix import Checkpoints
from qwen4_screen_head import ScreenedW8Head
from qwen4_static import ShortDecode, StagedInputs, deterministic_prefill_mode, project_head
from qwen4_slice import PROMPT


# The MTP warm-up prompt needs this much context; requests use MTP at any length.
MTP_MIN_TOKENS = 64
MTP_LONG_RESERVED_BYTES = 24 * 2**30
CONTEXT_MARGIN_BYTES = 2**30
# Reserved memory above (VRAM - margin - this) makes long prefill return the allocator's free blocks after each chunk.
TRIM_HEADROOM_BYTES = 4 * 2**30
# Free allocator blocks above this are returned to the driver when a request ends.
IDLE_CACHE_BYTES = 2**30

# GPU memory of one request beyond its K/V and prompt workspace, whose sizes follow from the cache format
# (allocations measured on the B70 with BF16, fp8 and nvfp4 K/V, prompts of 75K to 250K tokens):
# a long prompt prefilled into a new or claimed decoder keeps its fixed state and, per prompt position, its
# compressed index (0.13 GiB + 641 bytes measured);
DECODER_FIXED_BYTES = 136 * 2**20
INDEX_BYTES_PER_TOKEN = 648
# once a decoder for the whole --context decodes, per slot its index pools, rotary table and positions;
DECODER_BYTES_PER_SLOT = 1536
# with MTP, the verification graph bound to the decoder's K/V: per slot its index pools (640 bytes), rotary table
# (256) and positions (8), and a fixed part (73 MiB measured);
MTP_ROWS_FIXED_BYTES = 80 * 2**20
MTP_ROWS_BYTES_PER_SLOT = 904
# and per slot of the request's draft graph (its K/V are 2 KiB of that);
MTP_DRAFT_BYTES_PER_SLOT = 2368
# per prompt token with MTP (or to speculate later), the draft K/V and index filled during prefill;
DRAFT_SEED_BYTES_PER_TOKEN = 2112
# the temporaries of the largest prompt chunk: per row of the first (dense) chunk, 0.31-0.35 GiB for 2,048 rows;
PREFILL_DENSE_BYTES_PER_ROW = 184 * 1024
# a sparse chunk's fixed part and per row (1.19 GiB for 8,192 rows),
PREFILL_CHUNK_BYTES = 660 * 2**20
PREFILL_BYTES_PER_ROW = 72 * 1024
# and per position of the chunk's end past 128K (0.55 GiB more at 248K);
LONG_PREFILL_POSITION = 131072
PREFILL_BYTES_PER_POSITION = 5136
# The allocator's free blocks at a request's peak beyond those it keeps after emptying its cache, and the
# driver's growth during the request (at most 0.66 GiB measured, with nvfp4 K/V and MTP; 0.03-0.56 GiB otherwise;
# prompts of 75K to 510K tokens in all three cache formats).
ALLOCATOR_SLACK_BYTES = 800 * 2**20
# Free blocks the allocator keeps after emptying its cache (partly used pages, graph pools): 0.37-0.53 GiB
# measured where the memory gate measures; the startup estimate counts this much at least.
RESIDUAL_SLACK_BYTES = 600 * 2**20
# What the first request of an engine without warm-up (the command line) adds once: the driver's memory for the
# compiled kernels and the shared short decoder (0.63 GiB measured), and with MTP the MTP layer's weights (0.58 GiB).
FIRST_REQUEST_BYTES = 650 * 2**20
MTP_LAYER_BYTES = 600 * 2**20


@dataclass(frozen=True)
class MemoryNeed:
    """What a request is about to allocate: ``bytes`` in all, whether that includes a new decoder for the whole
    --context, and whether the request takes over the K/V an ended long MTP request left bound. ``claim_bytes``:
    what it needs instead if it may take over bound K/V that a retained idle session still holds, once the memory
    gate has released that session (0: it may not). ``packed_bytes``: the engine's shared prompt workspace, which
    the request reuses and ``bytes`` leaves out; counted if the gate releases the workspace first."""
    bytes: int = 0
    new_decoder: bool = False
    claim: bool = False
    claim_bytes: int = 0
    packed_bytes: int = 0


@dataclass(frozen=True)
class MemoryModel:
    """GPU memory a request needs while it prefills and starts decoding, for the memory gate and the startup
    estimate. The K/V and the packed prompt workspace are exact for the cache format; the rest was measured."""
    kv_bytes_per_slot: int
    packed_bytes_per_token: int
    dense_budget: int
    sparse_chunk: int

    @classmethod
    def of(cls, model, *, attention_layers, dense_budget, sparse_chunk, packed):
        heads = model.config.num_key_value_heads
        kv = attention_layers * 2 * heads * qwen4_kv.bytes_per_position()
        # Packed four-position groups of BF16, per head, for keys and values.
        workspace = attention_layers * 2 * heads * qwen4_kv.packed_width() * 2 // 4 if packed else 0
        return cls(kv, workspace, dense_budget, sparse_chunk)

    def decoder(self, slots, *, claim=False):
        """A decoder of ``slots`` positions as it decodes; with ``claim`` its K/V already exist."""
        return slots * (DECODER_BYTES_PER_SLOT + (0 if claim else self.kv_bytes_per_slot))

    @staticmethod
    def rows_graph(slots):
        """The verification graph of a decoder of ``slots`` positions, bound to its K/V (0: none)."""
        return MTP_ROWS_FIXED_BYTES + MTP_ROWS_BYTES_PER_SLOT * slots if slots else 0

    def chunk_bytes(self, end, start=0):
        """Temporaries of the largest chunk when prompt positions [start, end) are prefilled: up to the dense
        budget in one dense chunk, then sparse chunks, whose temporaries also grow with the position."""
        largest = 0
        dense_end = min(end, self.dense_budget)
        if start < dense_end:
            largest = PREFILL_DENSE_BYTES_PER_ROW * (dense_end - start)
        sparse_start = max(start, self.dense_budget)
        if end > sparse_start:
            rows = min(end - sparse_start, self.sparse_chunk)
            largest = max(largest, PREFILL_CHUNK_BYTES + PREFILL_BYTES_PER_ROW * rows
                          + PREFILL_BYTES_PER_POSITION * max(0, end - LONG_PREFILL_POSITION))
        return largest

    def need(self, *, decoder_slots=0, claim=False, prompt=0, start=0, packed_slots=0, seed_tokens=0, mtp_slots=0,
             rows_slots=0, copy_slots=0):
        """Bytes a request allocates from its prefill to its first verification step.

        ``decoder_slots``: a new decoder of that many positions (0: the request keeps its decoder; ``claim``: the
        new decoder takes over K/V that exist); ``prompt``: the prompt's length, of which positions from ``start``
        are prefilled; ``packed_slots``: positions of a new packed prompt workspace; ``seed_tokens``: positions of
        draft state built during the prefill; ``mtp_slots`` and ``rows_slots``: a new draft graph and a new
        verification graph of that many positions; ``copy_slots``: positions of K/V a continuation gathers from
        its old decoder before they move into the new one. The prefill's temporaries (workspace, chunk) are freed
        before the decoder's graphs are built, so the larger of the two phases counts, plus the allocator's slack at
        the peak."""
        kv = (0 if claim else self.kv_bytes_per_slot * decoder_slots) + self.kv_bytes_per_slot * copy_slots
        state = (DECODER_FIXED_BYTES if decoder_slots else 0) + INDEX_BYTES_PER_TOKEN * (prompt - start)
        seed = DRAFT_SEED_BYTES_PER_TOKEN * seed_tokens
        prefill = 0
        if prompt > start:
            prefill = self.packed_bytes_per_token * packed_slots + self.chunk_bytes(prompt, start)
        setup = (DECODER_BYTES_PER_SLOT * decoder_slots + MTP_DRAFT_BYTES_PER_SLOT * mtp_slots
                 + self.rows_graph(rows_slots))
        return kv + state + seed + max(prefill, setup) + ALLOCATOR_SLACK_BYTES

    @staticmethod
    def first_request(*, fresh, mtp_layer):
        """What a first request adds once on an engine that did not warm up (``fresh``: nothing decoded yet;
        ``mtp_layer``: the MTP layer is not loaded yet)."""
        return (FIRST_REQUEST_BYTES if fresh else 0) + (MTP_LAYER_BYTES if mtp_layer else 0)

    def fresh_request(self, tokens, *, mtp, claim=False, shared_packed=False):
        """The need of a new request whose prompt fills a --context of ``tokens``: its decoder (with ``claim`` it
        takes over the bound K/V and their verification graph), its prompt workspace (``shared_packed``: without
        MTP the engine's workspace for the whole --context exists already) and with MTP its draft state and graphs."""
        dense = tokens <= self.dense_budget
        packed = 0 if dense or tokens < 8192 else (tokens if mtp else (0 if shared_packed else tokens))
        long_mtp = mtp and not dense
        return self.need(decoder_slots=0 if dense else tokens, claim=claim, prompt=tokens, packed_slots=packed,
                         seed_tokens=tokens if mtp else 0, mtp_slots=tokens if long_mtp else 0,
                         rows_slots=tokens if long_mtp and not claim else 0)


def topk_candidates(scores, k, *, ordered):
    width = 128
    if ordered and scores.device.type=="xpu" and scores.numel()>=k*width and not scores.numel()%width and k<=32:
        # The selected blocks supply k distinct maxima. A block with a
        # smaller maximum cannot contribute to the global top k.
        blocks = scores.reshape(-1,width)
        chosen = blocks.amax(dim=1).topk(k,sorted=False).indices
        candidates = blocks.index_select(0,chosen).flatten()
        values,offsets = candidates.topk(k,sorted=True)
        indices = chosen.gather(0,offsets//width)*width+offsets.remainder(width)
        return values,indices
    return scores.topk(k,sorted=ordered)


@dataclass(frozen=True)
class Sampling:
    temperature: float = 0.0
    top_k: int = 0
    top_p: float = 1.0
    seed: int | None = None

    def __post_init__(self):
        if not math.isfinite(self.temperature) or self.temperature < 0:
            raise ValueError("temperature must be finite and nonnegative")
        if self.top_k < 0 or not 0 < self.top_p <= 1:
            raise ValueError("top-k must be nonnegative and top-p must be in (0, 1]")

    @property
    def greedy(self):
        return self.temperature == 0

    def select(self, logits, uniform=None, *, small_sampler=None):
        scores = logits.reshape(-1).float()
        if self.greedy:
            return scores.argmax()
        indices = None
        if 0 < self.top_k < scores.numel():
            scores,indices = topk_candidates(scores,self.top_k,ordered=self.top_p<1)
            if small_sampler is not None and self.top_k<=32 and 1e-7<=self.top_p<1 and self.temperature>=1e-7:
                return small_sampler(scores,indices,uniform,self.temperature,self.top_p)
        elif self.top_p < 1:
            scores, indices = scores.sort(descending=True, stable=True)
        scores = (scores - scores.max()) / self.temperature
        cumulative = scores.softmax(dim=0).cumsum(dim=0)
        if self.top_p < 1:
            # Include the candidate that crosses top-p, including when it is the first.
            end = (cumulative < self.top_p).sum().reshape(1).clamp_max(scores.numel()-1)
            uniform = uniform * cumulative.gather(0, end)
        selected = (cumulative <= uniform).sum().reshape(1).clamp_max(scores.numel()-1)
        return selected if indices is None else indices.gather(0, selected)


class TextOutput:
    """Hold incomplete UTF-8 and any suffix that could be a stop string."""
    def __init__(self, tokenizer, stops):
        self.tokenizer, self.stops = tokenizer, tuple(stops)
        self.emitted = ""
        self.stopped = False

    def push(self, tokens, *, final=False):
        text = self.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        cut = min((pos for stop in self.stops if (pos := text.find(stop)) >= 0), default=len(text))
        self.stopped = cut < len(text)
        text = text[:cut]
        if not (final or self.stopped):
            text = text.rstrip("\ufffd")
            keep = max((n for stop in self.stops for n in range(1, min(len(stop), len(text)+1))
                        if text.endswith(stop[:n])), default=0)
            if keep:
                text = text[:-keep]
        if not text.startswith(self.emitted):
            raise RuntimeError("the tokenizer revised text that had already been streamed")
        part = text[len(self.emitted):]
        self.emitted = text
        return part


class ShortTextGraph:
    """Replays the regular short prefill, with session-owned snapshots of its state."""

    def __init__(self, engine, ids, *, keep_mixer_input=False):
        self.engine = engine
        length = len(ids)
        run = engine.shared
        self.inputs = StagedInputs(run.model, run.host_ple, length, run.head, run.mapped)
        self.positions = torch.arange(length, device=engine.device).view(1, -1)
        self.ids = torch.empty_like(self.positions)
        self.host_ids = torch.empty((1, length), dtype=torch.long, pin_memory=True)
        self.selection = engine.short_indices(length)
        self.stage(ids)
        # MTP drafts start from the input of the final mixer; the graph keeps a copy.
        self.mixer_input = None
        handle = (engine.model.hyper_connection_mixer.register_forward_pre_hook(self._keep)
                  if keep_mixer_input else None)
        try:
            self.forward()
            self.graph = torch.xpu.XPUGraph()
            with torch.xpu.graph(self.graph):
                self.result = self.forward()
        finally:
            if handle is not None:
                handle.remove()
        self.cache_tensors = {}
        for layer in self.result.cache.layers:
            for value in vars(layer).values():
                fields = value.values() if isinstance(value, dict) else (value,)
                for tensor in fields:
                    if torch.is_tensor(tensor):
                        self.cache_tensors[id(tensor)] = tensor

    def _keep(self, _module, inputs):
        self.mixer_input = inputs[0].clone()

    def stage(self, ids):
        self.inputs.stage(ids)
        self.host_ids.copy_(torch.tensor([ids]))
        self.ids.copy_(self.host_ids, non_blocking=True)

    def index(self, indexer, hidden_states, position_embeddings, cache, **kwargs):
        if self.engine.defer_index:
            cache.layers[indexer.layer_idx].kiloarc_index_rows = hidden_states
        elif self.engine.sparse:
            from qwen4_sparse import prefill_index
            prefill_index(indexer, hidden_states, position_embeddings, None, cache, choose=False, prefix=0)
        return self.selection

    def forward(self):
        from transformers.cache_utils import DynamicCache

        run = self.engine.shared
        cache = DynamicCache(config=run.model.config)
        for layer in cache.layers:
            if hasattr(layer, "cumulative_length_linear"):
                layer.cumulative_length_linear = torch.zeros_like(layer.cumulative_length_linear,
                                                                   device=run.head.device)
        embedding = run.model.layers[1].ple.ple_embedding

        def staged_ple(input_ids, cache, **kwargs):
            # Continuation needs the actual previous token IDs for its PLE hashes.
            width = embedding.context_len
            tail = input_ids[:, -width:]
            if tail.size(1) < width:
                tail = torch.nn.functional.pad(tail, (width-tail.size(1), 0), value=embedding.eos_token_id)
            cache.update_conv_state(tail, embedding.layer_idx, state_idx=2, conv_kernel_size=width)
            return self.inputs.ple_value

        with ExitStack() as stack:
            for attention in run.attention.values():
                indexer = attention.block.indexer
                stack.enter_context(patch.object(indexer, "forward", partial(self.index, indexer)))
            stack.enter_context(patch.object(embedding, "forward", staged_ple))
            stack.enter_context(qwen4_kv.quantizing_cache(cache))
            return run.model(inputs_embeds=self.inputs.embedding, ple_input_ids=self.ids,
                             position_ids=self.positions, cache=cache, use_cache=True)

    def prefill(self, ids):
        self.stage(ids)
        self.graph.replay()
        # The tensors are owned by the graph. Clone each once and let
        # deepcopy copy the cache metadata without walking their storage.
        tensors = {identity: tensor.clone() for identity, tensor in self.cache_tensors.items()}
        return deepcopy(self.result.cache, tensors), self.result.last_hidden_state[:, -1].clone()


class TextEngine:
    """Read-only model resources shared by independently owned request caches."""
    def __init__(self, checkpoint, model, head, ops, screen_head, *, deterministic=True, context=2048,
                 sparse_chunk=8192, mtp_kernel=None, mtp_drafts=3, short_graphs=False):
        self.source, self.model, self.head, self.ops = checkpoint, model, head, ops
        self.screen_head = screen_head
        self.device = model.rotary_emb.inv_freq.device
        self.deterministic = deterministic
        self.ready = Condition()
        self.turns = deque()
        self.stream = torch.xpu.current_stream(self.device)
        compatible = checkpoint.root / "tokenizer-compat"
        tokenizer_path = compatible if (compatible / "tokenizer.json").is_file() else checkpoint.root
        self.tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
        settings = checkpoint.root / "generation_config.json"
        config = json.loads(settings.read_text()) if settings.is_file() else {}
        eos = config.get("eos_token_id", model.config.eos_token_id)
        self.eos = frozenset(eos if isinstance(eos, list) else [] if eos is None else [eos])
        budgets = [layer.self_attn.indexer.token_budget for layer in model.layers if hasattr(layer,"self_attn")]
        self.dense_budget = min(budgets)
        if not 1 <= context <= model.config.max_position_embeddings:
            raise ValueError(f"context must be between 1 and {model.config.max_position_embeddings:,} tokens")
        self.capacity = context
        self.sparse = context > self.dense_budget
        self.defer_index = self.sparse and getattr(ops, "prepare_remember", None) is not None
        # Prompt chunks past the dense budget. The native sparse prompt kernels take at most 1,024 rows;
        # ChunkPrefill runs them in pieces of that size. 8,192-row chunks dequantize the W8 weights a quarter as often
        # as 2,048-row ones (5% faster at 22K tokens on the B70, 4% at 128K, same peak memory).
        self.sparse_chunk = sparse_chunk
        self.shared = None
        self.short_prompt_keys = None
        self.short_graphs = {} if (short_graphs and ops is not None
                                  and model.config._attn_implementation == "eager") else None
        self.packed_prompt_owner = None
        self.packed_prompt = {}
        self._vision = None
        self.batch_worker = None
        self.small_sampler = ops.sample_topk if getattr(ops,"sample_small",None) is not None else None
        self.entered_requests = 0
        # Requests about to allocate a decoder for the whole --context wait in reserve_decoder until it fits
        # in GPU memory beside the running ones; they do not count as active meanwhile.
        self.memory_changed = Condition()
        self.decoder_gate = Lock()
        self.decoder_queue = 0
        self.pending_bytes = 0
        # Called with no argument to drop buffers kept only for a later request (retained HTTP sessions).
        self.release_hooks = []
        # Called with no argument before a new long MTP request checks whether it can take over the bound K/V:
        # conversations kept only for prefix reuse give them up (as the previous request's decoder would).
        self.claim_hooks = []
        self.mtp_kernel, self.mtp_decoder = mtp_kernel,None
        # Draft tokens proposed per verification step (--mtp N).
        self.mtp_drafts = mtp_drafts
        self.memory_ceiling = None
        self.memory_model = MemoryModel.of(model, attention_layers=len(budgets), dense_budget=self.dense_budget,
                                           sparse_chunk=sparse_chunk,
                                           packed=getattr(ops, "sparse_prompt_packed", None) is not None)
        # Device memory in use that the allocator does not count (captured graphs, driver), as last measured.
        self.device_overhead = 0
        # Decoders for the whole --context that are alive (a request's or a retained session's).
        self.long_decoders = weakref.WeakSet()
        self.attention_ids = frozenset(i for i, layer in enumerate(model.layers) if hasattr(layer, "self_attn"))
        # Sessions can resume a long prompt from the checkpoints of an earlier one (TextSession.enable_prefix_reuse)
        # when long prompts are prefilled straight into the decoder's K/V.
        self.prefix_reuse = self.sparse and getattr(ops, "sparse_prompt_strided", None) is not None

    @contextmanager
    def gpu_turn(self):
        # Once a request has queued a step, a stream that just emitted a token
        # cannot reacquire the B70 ahead of it.
        ticket = object()
        with self.ready:
            self.turns.append(ticket)
            try:
                self.ready.wait_for(lambda: self.turns[0] is ticket)
            except BaseException:
                self.turns.remove(ticket)
                self.ready.notify_all()
                raise
        try:
            yield
        finally:
            with self.ready:
                self.turns.popleft()
                self.ready.notify_all()

    @contextmanager
    def request(self):
        with self.memory_changed:
            self.entered_requests += 1
        try:
            yield
        finally:
            with self.memory_changed:
                self.entered_requests -= 1
                self.memory_changed.notify_all()

    @property
    def active_requests(self):
        """Requests running now; those waiting for GPU memory in reserve_decoder do not count."""
        return self.entered_requests - self.decoder_queue

    def device_used(self):
        """Device memory in use (live tensors, captured graphs and what the driver holds for this process and
        any other), after returning the allocator's free blocks."""
        with self.gpu_turn():
            self.stream.synchronize()
            torch.xpu.empty_cache()
            reserved = torch.xpu.memory_reserved(self.device)
        used = reserved
        try:
            free, total = torch.xpu.mem_get_info(self.device)
        except (AttributeError, RuntimeError):
            free = total = 0
        if 0 < free <= total:
            used = max(used, total - free)
        self.device_overhead = used - reserved
        return used

    def memory_budget(self):
        return torch.xpu.get_device_properties(self.device).total_memory - CONTEXT_MARGIN_BYTES

    def release_bound_kv(self):
        """Drop the K/V an ended long MTP request left bound to its verification graph for reuse, when no request
        uses them. Call on the model stream's turn."""
        return self.mtp_decoder is not None and self.mtp_decoder.release_bound()

    def release_short_graphs(self):
        """Drop the captured 1-16-token prompt graphs; prefill captures them again when such a prompt arrives.
        Call on the model stream's turn."""
        if self.short_graphs:
            self.short_graphs = {}

    def release_idle(self, *, keep_bound=False):
        """Drop device buffers kept only so that a later request can reuse them: retained sessions' long decoders,
        batches of ended requests, the MTP graphs above the dense budget, the bound K/V of an ended long MTP request
        (unless ``keep_bound``: the caller is about to claim them), the packed prompt workspace and the short-prompt
        graphs. Rebuilding any of them gives the same results."""
        for hook in tuple(self.release_hooks):
            hook()
        if self.batch_worker is not None:
            self.batch_worker.release_idle()
        if self.mtp_decoder is not None:
            self.mtp_decoder.release_idle(keep_bound=keep_bound)
        with self.gpu_turn():
            self.packed_prompt_owner, self.packed_prompt = None, {}
            self.release_short_graphs()
        gc.collect()

    def finish_request(self, session, *, keep=False):
        """Free what only an ended request used. The session is invalidated first unless ``keep`` (it serves the
        next request of its conversation); then batches holding its decoder, the MTP graphs above the dense budget,
        bound K/V that another long decoder makes redundant and the allocator's free blocks go."""
        if not keep:
            owner = session.packed_owner
            if self.batch_worker is not None and session.run is not None:
                self.batch_worker.discard_graphs_for(session.run)
            session.invalidate()
        with self.gpu_turn():
            if not keep and self.packed_prompt_owner is owner:
                self.packed_prompt_owner, self.packed_prompt = None, {}
            if self.mtp_decoder is not None:
                self.mtp_decoder.drop_graphs(self.dense_budget)
                if self.other_long_decoder():
                    self.release_bound_kv()
            if torch.xpu.memory_reserved(self.device) - torch.xpu.memory_allocated(self.device) > IDLE_CACHE_BYTES:
                self.stream.synchronize()
                torch.xpu.empty_cache()

    def other_long_decoder(self):
        """Whether a decoder for the whole --context is alive besides the one using the bound K/V."""
        rows = None if self.mtp_decoder is None else self.mtp_decoder.bound_rows
        bound = set() if rows is None else {keys.data_ptr() for keys in rows.cache.keys.values()}
        return any(not any(attention.keys.data_ptr() in bound for attention in run.attention.values())
                   for run in list(self.long_decoders))

    @contextmanager
    def reserve_memory(self, need):
        """Hold a request that is about to allocate ``need`` (a MemoryNeed: a decoder with K/V for the whole
        --context, or the temporaries of a long prefill) until it fits in GPU memory beside the running requests.
        The driver would otherwise let the allocation exceed VRAM and spill to system memory, which slows every
        request on the GPU many times. Bound K/V nobody uses go before a new decoder is allocated; if the request
        still does not fit, buffers kept only for reuse are dropped. A request with nothing else running always
        proceeds, with a warning when it does not fit."""
        if not need.bytes:
            yield
            return
        base = need.bytes + self.first_request_bytes()
        budget = self.memory_budget()
        with self.memory_changed:
            self.decoder_queue += 1
        try:
            with self.decoder_gate:
                released, claim = False, need.claim
                while True:
                    if need.new_decoder and not claim:
                        with self.gpu_turn():
                            self.release_bound_kv()
                    size = base + (need.packed_bytes if need.packed_bytes and not self.packed_prompt else 0)
                    # The allocator's reserved memory bounds what is in use; measure exactly only when it is short.
                    used = torch.xpu.memory_reserved(self.device) + self.device_overhead
                    if used + self.pending_bytes + size > budget:
                        used = self.device_used()
                    with self.memory_changed:
                        alone = self.active_requests <= 0 and not self.pending_bytes
                        fits = used + self.pending_bytes + size <= budget
                        if fits or (alone and released):
                            self.pending_bytes += size
                            break
                    if not released:
                        self.release_idle(keep_bound=claim or bool(need.claim_bytes))
                        released = True
                        if (not claim and need.claim_bytes and self.mtp_decoder is not None
                                and self.mtp_decoder.claimable(self.capacity)):
                            # The released session held the bound K/V: this request takes them over (as it
                            # would have, had that session not been retained) instead of allocating a decoder.
                            claim, base = True, need.claim_bytes + self.first_request_bytes()
                        continue
                    with self.memory_changed:
                        self.memory_changed.wait(timeout=1.0)
                    released = False
        finally:
            with self.memory_changed:
                self.decoder_queue -= 1
        if not fits:
            print(f"KiloArc warning: a request needs about {size/2**30:.1f} GiB of GPU memory and "
                  f"{max(0, budget-used)/2**30:.1f} GiB are free; it runs anyway and may spill to system memory, "
                  f"which is slow", file=sys.stderr, flush=True)
        try:
            yield
        finally:
            with self.memory_changed:
                self.pending_bytes -= size
                self.memory_changed.notify_all()

    @contextmanager
    def try_reserve_memory(self, need):
        """Like reserve_memory, for memory a running request may do without (MTP's graphs when it speculates
        again): yields whether ``need`` fits beside the others, never waits and never runs past the budget. It does
        not take the gate's lock, which a request waiting for memory holds while it waits (that request counts
        what is reserved here); idle buffers are released once, unless such a request has released them already."""
        if not need.bytes:
            yield True
            return
        size = need.bytes + self.first_request_bytes()
        budget = self.memory_budget()

        def reserve():
            used = torch.xpu.memory_reserved(self.device) + self.device_overhead
            if used + self.pending_bytes + size > budget:
                used = self.device_used()
            with self.memory_changed:
                if used + self.pending_bytes + size > budget:
                    return False
                self.pending_bytes += size
                return True

        if need.new_decoder:
            with self.gpu_turn():
                self.release_bound_kv()
        granted = reserve()
        if not granted and self.decoder_gate.acquire(blocking=False):
            try:
                self.release_idle()
            finally:
                self.decoder_gate.release()
            granted = reserve()
        try:
            yield granted
        finally:
            if granted:
                with self.memory_changed:
                    self.pending_bytes -= size
                    self.memory_changed.notify_all()

    def memory_released(self):
        with self.memory_changed:
            self.memory_changed.notify_all()

    def first_request_bytes(self):
        """Memory the first request allocates once when the engine did not warm up (the command line)."""
        return MemoryModel.first_request(fresh=self.shared is None,
                                         mtp_layer=self.mtp_kernel is not None and self.mtp_decoder is None)

    def idle_memory(self):
        """Device memory the memory gate finds in use when a long request arrives with nothing else running and
        memory is short, once it has released what is kept only for reuse (the short-prompt graphs here): the
        allocations that stay, the driver's memory beyond the allocator and the free blocks the allocator keeps
        after emptying its cache, counted as RESIDUAL_SLACK_BYTES unless more is measured."""
        used = self.device_used()
        reserved = torch.xpu.memory_reserved(self.device)
        allocated = torch.xpu.memory_allocated(self.device)
        graphs = tuple(self.short_graphs.values()) if self.short_graphs else ()
        kept = allocated - sum(graph.bytes for graph in graphs)
        # The graphs' pools hold free blocks of their own, which go with them.
        pools = sum(max(0, getattr(graph, "reserved_bytes", 0) - graph.bytes) for graph in graphs)
        slack = reserved - allocated - pools
        return kept + (used - reserved) + max(RESIDUAL_SLACK_BYTES, slack)

    def context_limit(self):
        """Largest --context whose single request the memory gate admits on this GPU, as on a server started with
        that --context: the memory in use with nothing running (idle_memory) and what a first request sets up once
        without warm-up, plus that request's need as the gate counts it. With --mtp a warmed server keeps the K/V
        and verification graph of the whole --context bound (a long request takes them over): their size follows
        --context, so the estimate counts them at the --context it tries. An engine started with a --context within
        the dense budget has none bound; the estimate then counts the ones a longer --context would bind."""
        model, mtp = self.memory_model, self.mtp_kernel is not None
        speculative = self.mtp_decoder
        if self.sparse:
            claim = speculative is not None and speculative.claimable(self.capacity)
        else:
            claim = speculative is not None and speculative.share_decoder_kv
        bound = self.capacity if claim and self.sparse else 0
        base = self.idle_memory() + self.first_request_bytes()
        budget = self.memory_budget()

        def fits(tokens):
            taken = claim and tokens > model.dense_budget
            kept = base
            if taken:
                kept += (model.kv_bytes_per_slot * (tokens - bound)
                         + model.rows_graph(tokens) - model.rows_graph(bound))
            return kept + model.fresh_request(tokens, mtp=mtp, claim=taken) <= budget

        low, high = 0, self.model.config.max_position_embeddings
        while low < high:
            middle = (low + high + 1) // 2
            if fits(middle):
                low = middle
            else:
                high = middle - 1
        return low // 1024 * 1024

    def report_context(self, stream=None):
        limit = self.context_limit()
        print(f"KiloArc context: {self.capacity:,} tokens per request (--context); this GPU fits about "
              f"{limit:,} tokens for a single request", file=stream or sys.stderr, flush=True)
        if self.capacity > limit:
            print(f"KiloArc warning: --context {self.capacity:,} exceeds the estimated {limit:,}; long requests "
                  f"may run out of GPU memory", file=stream or sys.stderr, flush=True)
        return limit

    def speculative_decoder(self):
        if self.mtp_decoder is None:
            from qwen4_speculative import SpeculativeDecoder
            self.mtp_decoder = SpeculativeDecoder(self,self.mtp_kernel,self.mtp_drafts)
        return self.mtp_decoder

    def encode(self, text):
        return self.tokenizer.encode(text, add_special_tokens=False)

    def chat(self, messages, *, tools=None, effort="off", suffix=()):
        """Render a conversation; ``effort`` is off, low, high or xhigh reasoning."""
        if not self.tokenizer.chat_template:
            raise ValueError("the checkpoint has no chat template")
        thinking = dict(enable_thinking=False) if effort in (None, "off") else dict(reasoning_effort=effort)
        result = self.tokenizer.apply_chat_template(messages, tools=tools or None, tokenize=True,
                                                    add_generation_prompt=True, return_dict=False, **thinking)
        return list(result) + list(suffix)

    def vision_prompt(self, messages, images, **chat):
        from qwen4_vision import VisionEncoder
        with self.gpu_turn():
            if self._vision is None:
                self._vision = VisionEncoder(self)
            return self._vision.prompt(messages, images, **chat)

    def append_sparse(self, ids, cache=None, position=0, visual=None, *, attention=None,
                      packed_owner=None, decode_kv=None, checkpoint=None, own_packed=False, full_visual=False):
        """Prefill ``ids`` from ``position`` in chunks: up to the dense budget, then ``sparse_chunk`` rows.

        ``checkpoint(end, cache)`` is called after each chunk. ``own_packed``: a continuation packs the prompt's
        K/V into a workspace of its own, as a fresh prefill with MTP does. ``full_visual``: a continuation embeds
        the whole prompt with its images, as a fresh prefill does, and uses the rows from ``position`` on."""
        buffers = None
        if (position+len(ids)>self.dense_budget and (not position or attention is not None)
                and getattr(self.ops,"sparse_prompt_strided",None) is not None):
            if attention is not None:
                buffers = {i:(attn.keys,attn.values) for i,attn in attention.items()}
            else:
                buffers = {} if decode_kv is None else decode_kv
        packed = None
        if not position and self.packed_prompt_owner is packed_owner:
            self.packed_prompt_owner = None
        if (buffers is not None and packed_owner is not None
                and position+len(ids)>=8192 and getattr(self.ops,"sparse_prompt_packed",None) is not None):
            # The model stream owns one packed workspace. A different prefix
            # can reuse the storage after its covered ranges are reset.
            if self.packed_prompt_owner is not packed_owner:
                self.packed_prompt = {i:(keys,values,0) for i,(keys,values,_) in self.packed_prompt.items()}
                self.packed_prompt_owner = packed_owner
            packed = self.packed_prompt
        kv_slots = self.capacity if decode_kv is not None else position+len(ids)
        continuation = ChunkPrefill(self.model,self.ops,self.capacity,cache=cache,position=position,allow_sparse=True,
                                    fixed_kv=buffers,kv_slots=kv_slots,packed_kv=packed,
                                    packed_slots=position+len(ids),own_packed=own_packed and packed is None)
        embedded = None if visual is None or (position and not full_visual) else self._vision.embed(visual)
        positions = None if visual is None else visual.positions.to(self.device)
        with deterministic_prefill_mode(self.deterministic):
            offset = 0
            while offset < len(ids):
                at = position+offset
                take = min(len(ids)-offset, self.sparse_chunk if at >= self.dense_budget else self.dense_budget-at)
                hidden = continuation.append(
                    ids[offset:offset+take], position_ids=None if positions is None else positions[..., at:at+take],
                    inputs_embeds=None if embedded is None else embedded[:, at:at+take])
                offset += take
                if checkpoint is not None:
                    checkpoint(at+take, continuation.cache)
                self.trim_cache()
        return continuation.cache, hidden[:, -1]

    def trim_cache(self):
        # Each long-prompt chunk asks for slightly larger temporary buffers, so
        # the caching allocator keeps growing. The driver lets allocations
        # exceed VRAM by spilling to system memory, which makes every later
        # step slow; return cached blocks before that happens. The growth happens
        # within a chunk (at 196K tokens the allocator held 6.7 GiB more than was in
        # use and passed VRAM), so trim once reserved memory is within a chunk's
        # growth of the ceiling, not only past it.
        if self.memory_ceiling is None:
            self.memory_ceiling = (torch.xpu.get_device_properties(self.device).total_memory
                                   - CONTEXT_MARGIN_BYTES - TRIM_HEADROOM_BYTES)
        if torch.xpu.memory_reserved(self.device) > self.memory_ceiling:
            torch.xpu.empty_cache()

    def prepare(self):
        if self.shared is None:
            primer = self.model(input_ids=torch.tensor([PROMPT],device=self.device), use_cache=True)
            self.shared = ShortDecode(self.model,self.head,primer.cache,self.dense_budget,self.ops)

    def short_graph(self, length, visual=None):
        """Whether prefill replays a captured short-prompt graph for this request."""
        return self.short_graphs is not None and visual is None and 1 <= length <= min(16,self.capacity)

    def prefill(self, ids, visual=None, *, attention=None, packed_owner=None,
                capture_short=True, decode_kv=None, mixer_hook=None, checkpoint=None):
        """``mixer_hook`` sees the input of the final mixer, as a forward pre-hook would; ``checkpoint`` is
        called after each chunk of a long prompt (see append_sparse)."""
        self.prepare()
        length = len(ids)
        if capture_short and self.short_graph(length, visual):
            graph = self.short_graphs.get(length)
            if graph is None or (mixer_hook is not None and graph.mixer_input is None):
                keep = self.mtp_kernel is not None or mixer_hook is not None
                # What dropping the graph frees (allocations, and device memory with its pool), for the startup
                # estimate: measured with the allocator's free blocks returned before and after.
                self.stream.synchronize()
                torch.xpu.empty_cache()
                allocated, reserved = torch.xpu.memory_allocated(self.device), torch.xpu.memory_reserved(self.device)
                graph = self.short_graphs[length] = ShortTextGraph(self, ids, keep_mixer_input=keep)
                self.stream.synchronize()
                torch.xpu.empty_cache()
                graph.bytes = max(0, torch.xpu.memory_allocated(self.device) - allocated)
                graph.reserved_bytes = max(0, torch.xpu.memory_reserved(self.device) - reserved)
            result = graph.prefill(ids)
            if mixer_hook is not None:
                mixer_hook(None, (graph.mixer_input.clone(),))
            return result
        handle = (None if mixer_hook is None
                  else self.model.hyper_connection_mixer.register_forward_pre_hook(mixer_hook))
        try:
            return self._prefill(ids, visual, attention=attention, packed_owner=packed_owner, decode_kv=decode_kv,
                                 checkpoint=checkpoint)
        finally:
            if handle is not None:
                handle.remove()

    def _prefill(self, ids, visual, *, attention, packed_owner, decode_kv, checkpoint=None):
        if self.sparse:
            cache, last = self.append_sparse(ids,visual=visual,attention=attention,
                                             packed_owner=packed_owner,decode_kv=decode_kv,checkpoint=checkpoint)
            return cache, last
        with deterministic_prefill_mode(self.deterministic and len(ids)>=17):
            if visual is not None:
                result = LongPrompt(self.shared, len(ids)).backbone(
                    ids, inputs_embeds=self._vision.embed(visual), position_ids=visual.positions.to(self.device))
            elif len(ids) >= 17:
                result = LongPrompt(self.shared, len(ids)).backbone(ids)
            else:
                result = self.prefill_short_text(ids)
            return result.cache, result.last_hidden_state[:, -1]

    def prefill_short_text(self, ids):
        from transformers.cache_utils import DynamicCache
        tokens = torch.tensor([ids],device=self.device)
        cache = dict(cache=DynamicCache(config=self.model.config)) if qwen4_kv.quantized() else {}
        with ExitStack() as stack:
            if cache:
                stack.enter_context(qwen4_kv.quantizing_cache(cache["cache"]))
            if self.model.config._attn_implementation!="eager":
                return self.model(input_ids=tokens,use_cache=True,**cache)
            selection = self.short_indices(len(ids))
            # The short text decoder can see every causal key and has no
            # compressed-index state to carry into later decoding.
            for attention in self.shared.attention.values():
                stack.enter_context(patch.object(attention.block.indexer,"forward",lambda **_:selection))
            return self.model(input_ids=tokens,use_cache=True,**cache)

    def short_indices(self, length):
        if self.short_prompt_keys is None:
            positions = torch.arange(16,device=self.device,dtype=torch.int32)
            self.short_prompt_keys = positions.expand(16,-1).masked_fill(
                positions[None,:]>positions[:,None],-1).unsqueeze(0)
        return self.short_prompt_keys[:,:length,:length]

    def warmup(self):
        """Compile the commonly used prompt and decode paths before serving."""
        short = list(range(1, 17)) if self.short_graphs is not None else [4, 16]
        lengths = short + [17, 64, 128, 512]
        if self.sparse:
            lengths.append(self.dense_budget + 3)
        session = self.session()
        for n in lengths:
            if n + 1 > self.capacity:
                continue
            ids = (PROMPT * ((n + len(PROMPT) - 1) // len(PROMPT)))[:n]
            session.cached.clear()
            collect(session.generate(ids, 2, Sampling(), ignore_eos=True), lambda _: None)
        if self.mtp_kernel is not None and self.capacity >= MTP_MIN_TOKENS:
            # Do not seed from a short graph with a deferred compressed index.
            with self.gpu_turn(), torch.inference_mode(), torch.xpu.stream(self.stream):
                ids = PROMPT[:min(len(PROMPT), self.capacity-2)]
                cache, _ = self.prefill(ids, capture_short=False)
                self.speculative_decoder().warmup(cache, ids)
                # The warm-up requests above filled the MTP graph caches before the warmed graphs existed:
                # those entries duplicate warmed sizes or exceed the dense budget.
                self.mtp_decoder.drop_graphs()
        del session
        gc.collect()
        with self.gpu_turn():
            self.stream.synchronize()
            torch.xpu.empty_cache()

    def session(self):
        return TextSession(self)


class TextSession:
    def __init__(self, engine):
        self.engine = engine
        self.cached = []
        self.packed_owner = object()
        self.visual_id, self.rope_delta = None, 0
        self.graph_setup_s = 0.0
        self.decode_revision = 0
        self.batched_steps = 0
        self.mtp_seed = self.speculation = None
        self.run = self.graph = self.last_hidden = self.uniform = None
        self.decode_token = self.decode_ready = None
        self.sample_logits = self.sample_host = None
        self.controls, self.control_features, self.control_buffers = None, Features(), None
        self.spare_uniforms = deque()
        self.mtp_resume = self.pending_residual = self.mtp_capture = None
        self.mtp_room = self.request_end = self.mtp_resumes = 0
        # With prefix reuse and capture: the checkpoint resumed from carries draft state.
        self.restore_draft = False
        self.token_logprobs = []
        # Set by an owner that ends each request through TextEngine.finish_request (the HTTP server).
        self.managed = False
        # Prefix reuse (anonymous HTTP conversations): the checkpoints of the last long prompt, and the boundary
        # the next request resumes from (0: none).
        self.checkpoints = None
        self.restore_to = 0

    def invalidate(self):
        self.cached.clear()
        self.packed_owner = object()
        self.restore_to = 0
        if self.checkpoints is not None:
            self.checkpoints.clear()
        self.mtp_seed = self.speculation = self.mtp_capture = None
        self.mtp_resume = self.pending_residual = None
        self.run = self.graph = self.last_hidden = self.uniform = None
        self.decode_token = self.decode_ready = None
        self.sample_logits = self.sample_host = None

    def _layout(self, ids, slots, visual, mtp):
        """Index deferral, decoder capacity and slots of a request; whether it reuses the session's decoder."""
        engine = self.engine
        # A short prompt is prefilled by the captured graph, which defers its index, also
        # with MTP. Such a decoder then indexes each later position as it decodes it.
        short_mtp = mtp and engine.short_graph(len(ids),visual)
        defer_index = engine.defer_index and (not mtp or slots <= engine.dense_budget or short_mtp)
        capacity = engine.capacity
        if defer_index and ((len(ids) < engine.dense_budget and not mtp) or slots <= engine.dense_budget):
            capacity = engine.dense_budget
            slots = min(slots, capacity)
        delta = 0 if visual is None else visual.delta
        reuse_buffers = (self.run is not None and self.rope_delta == delta
                         and self.run.slot_positions.numel() == capacity
                         and self.defer_index == defer_index and self.use_dense_av == (not mtp))
        return short_mtp, defer_index, capacity, slots, reuse_buffers

    def _prefills_into_decoder(self, ids, reuse_buffers):
        """Whether a long prompt is written straight into the K/V of a new decoder for the whole --context."""
        engine = self.engine
        return (engine.sparse and not reuse_buffers and len(ids) > engine.dense_budget
                and getattr(engine.ops, "sparse_prompt_strided", None) is not None)

    def _memory_need(self, ids, slots, visual, mtp, capture=False):
        """What this request allocates from its prefill to its first verification step, when that is a decoder
        for the whole --context or a prefill past the dense budget; otherwise nothing is counted. ``capture``: a
        request without MTP that builds draft state during its prefill, to speculate once it decodes alone."""
        engine = self.engine
        if self.restore_to:
            return self._resume_need(ids, slots, mtp, capture)
        _, _, capacity, slots, reuse_buffers = self._layout(ids, slots, visual, mtp)
        same_prefix = (ids[:len(self.cached)] == self.cached
                       and (None if visual is None else visual.identity) == self.visual_id)
        reused = len(self.cached) if self.run is not None and same_prefix else 0
        prompt = len(ids) - reused
        decoder = capacity if capacity > engine.dense_budget and not reuse_buffers else 0
        if not decoder and prompt <= engine.dense_budget:
            return MemoryNeed()
        into_decoder = not reused and self._prefills_into_decoder(ids, reuse_buffers)
        speculative = engine.mtp_decoder
        claim = bool(mtp and decoder and into_decoder and speculative is not None
                     and speculative.claimable(engine.capacity))
        rows = None if speculative is None else speculative.bound_rows
        could_claim = bool(mtp and decoder and into_decoder and rows is not None and speculative.share_decoder_kv
                           and rows.capacity == engine.capacity)
        hooks = tuple(getattr(engine, "claim_hooks", ()))
        if could_claim and not claim and hooks:
            # An idle conversation kept for prefix reuse holds the bound K/V: it gives them up, so that this request
            # neither allocates a second decoder for the whole --context nor waits for the memory gate to free one.
            for hook in hooks:
                hook()
            claim = speculative.claimable(engine.capacity)
        packed = shared = 0
        if into_decoder and len(ids) >= 8192:
            # MTP requests pack their prompt into a workspace of their own; others share the engine's,
            # which covers the whole --context once allocated.
            packed = len(ids) if mtp else (0 if engine.packed_prompt else engine.capacity)
            if not mtp and engine.packed_prompt:
                shared = engine.memory_model.packed_bytes_per_token * engine.capacity
        long_mtp = mtp and slots > engine.dense_budget
        # A continuation that cannot keep its decoder (another attention mode) gathers the cached K/V and the new
        # rows into one copy, which the new decoder then takes in.
        layout = dict(decoder_slots=decoder, prompt=len(ids), start=reused, packed_slots=packed,
                      seed_tokens=prompt if mtp or capture else 0, mtp_slots=slots if long_mtp else 0,
                      copy_slots=len(ids) if reused and decoder else 0)
        size = engine.memory_model.need(claim=claim, rows_slots=decoder if long_mtp and not claim else 0, **layout)
        claim_bytes = 0
        if could_claim and not claim:
            # Bound K/V held by a retained session (an anonymous conversation kept for prefix reuse): if the gate
            # releases that session, this request takes them over as it would without retention.
            claim_bytes = engine.memory_model.need(claim=True, **layout)
        return MemoryNeed(size, new_decoder=bool(decoder) and not claim, claim=claim, claim_bytes=claim_bytes,
                          packed_bytes=shared)

    def enable_prefix_reuse(self):
        """Keep checkpoints of this session's long prompts, so that a later request whose prompt shares a prefix
        resumes from them instead of prefilling it again (see qwen4_prefix). Such a session never continues its
        cached history as it stands: each request either resumes from a checkpoint, bit-identical to a fresh
        prefill, or starts afresh."""
        engine = self.engine
        if engine.prefix_reuse and self.checkpoints is None:
            self.checkpoints = Checkpoints(engine.attention_ids, first=engine.dense_budget, chunk=engine.sparse_chunk)

    def reuse_length(self, ids, visual=None):
        """The prompt positions a request for ``ids`` would resume from in this session (0: none)."""
        if self.checkpoints is None or self.run is None:
            return 0
        return self.checkpoints.boundary_for(ids, None if visual is None else visual.identity,
                                             0 if visual is None else visual.delta, mtp=False)

    def _plan_reuse(self, ids, slots, visual, mtp, capture=False):
        """Choose the checkpoint a request resumes from; without one, start as a new session does."""
        engine = self.engine
        position = 0
        self.restore_draft = False
        if self.run is not None and self.checkpoints is not None:
            delta = 0 if visual is None else visual.delta
            visual_id = None if visual is None else visual.identity
            position = self.checkpoints.boundary_for(ids, visual_id, delta, mtp=mtp)
            # A request that captures draft state continues the draft from the checkpoint when it has it.
            self.restore_draft = (capture and position > 0 and getattr(engine.ops, "prepare_draft_kv", None) is not None
                                  and self.checkpoints.boundary_for(ids, visual_id, delta, mtp=True) == position)
            _, _, capacity, slots, _ = self._layout(ids, slots, visual, mtp)
            # The decoder must be one a fresh request of this prompt would get (it keeps the K/V before the
            # checkpoint); its attention mode follows MTP and is set again on resuming.
            if not (self.run.slot_positions.numel() == capacity > engine.dense_budget and slots > engine.dense_budget
                    and self.rope_delta == delta and self.checkpoints.matches(position, self.run.cache)
                    and (not mtp or getattr(engine.ops, "prepare_draft_kv", None) is not None)):
                position = 0
        self.restore_to = position
        if position:
            self.cached = list(ids[:position])
        elif self.run is not None:
            if engine.batch_worker is not None:
                engine.batch_worker.discard_graphs_for(self.run)
            self.invalidate()
        return position

    def _resume_need(self, ids, slots, mtp, capture=False):
        """GPU memory a resumed request allocates: the prefill of the rest of the prompt (sparse chunks from the
        checkpoint), the packed workspace a fresh prefill would use, with MTP (or capture) the draft state of the
        whole prompt (restored before the checkpoint, prefilled after it) and with MTP the request's draft graph
        and, unless bound to its decoder, its verification graph."""
        engine = self.engine
        position = self.restore_to
        long_mtp = mtp and slots > engine.dense_budget
        packed = len(ids) if mtp else (0 if engine.packed_prompt else engine.capacity)
        # The engine's shared workspace, if it exists, is counted apart: the gate may release it first.
        shared = engine.memory_model.packed_bytes_per_token * engine.capacity if not mtp and not packed else 0
        rows = 0
        if long_mtp:
            speculative = engine.mtp_decoder
            bound = speculative is not None and speculative._bound(self.run, slots, engine.mtp_drafts+1) is not None
            rows = 0 if bound else self.run.slot_positions.numel()
        draft = mtp or (capture and self.restore_draft)
        return MemoryNeed(engine.memory_model.need(prompt=len(ids), start=position, packed_slots=packed,
                                                   seed_tokens=len(ids) if draft else 0,
                                                   mtp_slots=slots if long_mtp else 0, rows_slots=rows),
                          packed_bytes=shared)

    def _set_attention_mode(self, use_dense_av):
        self.use_dense_av = use_dense_av
        for attention in self.run.attention.values():
            attention.use_dense_av = use_dense_av
            attention.compatible_av = not use_dense_av

    def _resume(self, ids, slots, sampling, visual, *, mtp, capture=False):
        """Prefill ``ids`` from the checkpoint at ``restore_to``: the decoder keeps the K/V and compressed index
        before it, the saved state replaces the rest, and the remaining prompt runs in the chunks of a fresh
        prefill, so the result equals prefilling ``ids`` in a new session."""
        engine = self.engine
        position, self.restore_to = self.restore_to, 0
        self.target_slots = slots
        _, _, _, slots, _ = self._layout(ids, slots, visual, mtp)
        visual_id = None if visual is None else visual.identity
        delta = 0 if visual is None else visual.delta
        checkpoints = self.checkpoints
        # Cut the K/V views and the index back to the checkpoint, restore the state saved there and the PLE
        # n-gram context.
        cache = self._cache_prefix(position)
        checkpoints.restore(position, cache)
        self._restore_ple_context(cache, position)
        if not mtp and engine.packed_prompt_owner is self.packed_owner:
            # The engine's packed workspace covers this session's earlier prompt: keep only what precedes the
            # checkpoint (packing is a layout change: the packed prefix is the same).
            engine.packed_prompt = {i: (keys, values, min(covered, position))
                                    for i, (keys, values, covered) in engine.packed_prompt.items()}
        draft = handle = None
        capture = capture and self.restore_draft
        if mtp or capture:
            # Seed the draft prefill with the draft state at the checkpoint; it continues on the same grid.
            engine.prepare()
            draft = engine.speculative_decoder().draft_prefill(ids, self.target_slots)
            checkpoints.restore_draft(position, draft, engine.device)
            handle = engine.model.hyper_connection_mixer.register_forward_pre_hook(draft.capture)
        checkpoints.begin(ids, visual_id, delta, position)
        try:
            # As in a fresh prefill: with MTP the prompt is packed into a workspace of its own, without MTP into
            # the engine's shared one.
            cache, self.last_hidden = engine.append_sparse(
                ids[position:], cache, position, visual, attention=self.run.attention,
                packed_owner=None if mtp else self.packed_owner, own_packed=mtp, full_visual=True,
                checkpoint=partial(checkpoints.take, draft=draft))
        finally:
            if handle is not None:
                handle.remove()
        if draft is not None:
            residual, prefilled = draft.finish()
            checkpoints.keep_draft(prefilled, position)
            if mtp:
                self.mtp_seed = cache, residual, prefilled
            else:
                self._capture(prefilled, residual, [])
        self.run.reset(cache, retained=position)
        self._set_attention_mode(not mtp)
        self.graph = None
        self.decode_revision += 1
        self.run.positions = self.run.slot_positions[:slots]
        # As after a fresh prefill: length-limited views of the decoder's K/V.
        for i, attention in self.run.attention.items():
            layer = self.run.cache.layers[i]
            layer.keys, layer.values = attention.keys[:, :, :len(ids)], attention.values[:, :, :len(ids)]
        self.cached, self.sampling, self.visual_id = ids.copy(), sampling, visual_id
        self.control_features = self.features
        self.rope_delta = delta
        return position

    def _start(self, ids, slots, sampling, visual, *, mtp=False, capture=False, prepared=None):
        """``capture``: without MTP, build the draft state of the prompt as MTP would (observing the prefill, whose
        arithmetic is unchanged), so that the request can speculate once it decodes alone."""
        engine = self.engine
        self.target_slots = slots
        if self.restore_to:
            return self._resume(ids, slots, sampling, visual, mtp=mtp, capture=capture)
        short_mtp, defer_index, capacity, slots, reuse_buffers = self._layout(ids, slots, visual, mtp)
        visual_id = None if visual is None else visual.identity
        same_prefix = ids[:len(self.cached)] == self.cached and visual_id == self.visual_id
        reused = len(self.cached) if self.run is not None and same_prefix else 0
        delta = 0 if visual is None else visual.delta
        attention = self.run.attention if reuse_buffers else None
        decode_kv = None
        claimed = False
        short = False
        checkpoint = draft = None
        if (self.checkpoints is not None and not reused and prepared is None
                and self._prefills_into_decoder(ids, reuse_buffers)):
            # A fresh long prefill of an anonymous conversation: save its state at each chunk boundary.
            self.checkpoints.begin(ids, visual_id, delta, 0)
            checkpoint = lambda position, cache: self.checkpoints.take(position, cache, draft)
        elif self.checkpoints is not None:
            self.checkpoints.clear()
        if capacity > engine.dense_budget and not reuse_buffers:
            # A new decoder for the whole --context: unused bound K/V go first, unless this request takes them.
            if not (mtp and not reused and prepared is None and self._prefills_into_decoder(ids, reuse_buffers)
                    and engine.mtp_decoder is not None and engine.mtp_decoder.claimable(engine.capacity)):
                engine.release_bound_kv()
        if reused == len(ids):
            cache = self.run.cache if reuse_buffers else self._cache_prefix(reused)
        elif reused:
            cache = self._cache_prefix(reused)
            self._restore_ple_context(cache, reused)
            if engine.sparse:
                cache, self.last_hidden = engine.append_sparse(
                    ids[reused:],cache,reused,visual,attention=attention,packed_owner=self.packed_owner)
            else:
                # The dense decoder has no selected-key dependence.
                continuation = ChunkPrefill(engine.model, engine.ops, min(engine.capacity,max(1024,slots)),
                                            cache=cache, position=reused, track_index=False)
                positions = None if visual is None else visual.positions[..., reused:].to(engine.device)
                with deterministic_prefill_mode(engine.deterministic):
                    self.last_hidden = continuation.append(ids[reused:], position_ids=positions)[:, -1]
        elif prepared is not None:
            cache,self.last_hidden,rows = prepared
            if capture and rows is not None:
                self._capture(None, rows, ids[1:])
        elif mtp:
            # Warm the shared decoder before capturing this request's rows.
            engine.prepare()
            # The draft's K/V follow each prefill chunk, so no copy of the target's residual
            # rows outlives the prefill.
            draft = engine.speculative_decoder().draft_prefill(ids, slots)
            residual, offset = None, 0
            if self._prefills_into_decoder(ids, reuse_buffers):
                # Allocate the full decode KV during prefill, so decode can
                # take ownership without retaining a second full prefix. The K/V of an
                # ended long MTP request are reused, with their verification graph.
                decode_kv = engine.speculative_decoder().claim_decoder_kv(self, engine.capacity)
                claimed = decode_kv is not None
                decode_kv = decode_kv or {}

            def capture(_module, inputs):
                nonlocal residual, offset
                rows = inputs[0]
                end = offset+rows.size(1)
                if residual is None and end==len(ids):
                    residual = rows
                else:
                    if residual is None:
                        residual = rows.new_empty((1,len(ids),rows.size(2)))
                    residual[:,offset:end].copy_(rows)
                offset = end

            # A short prompt replays the same captured graph as without MTP. Its
            # compressed index is deferred, which only a deferring decoder accepts.
            short = short_mtp and (defer_index or not engine.defer_index)
            cache,self.last_hidden = engine.prefill(ids,visual,attention=attention,capture_short=short,
                                                     decode_kv=decode_kv,
                                                     mixer_hook=capture if draft is None else draft.capture,
                                                     checkpoint=checkpoint)
            prefilled = None
            if draft is not None:
                residual, prefilled = draft.finish()
                if checkpoint is not None:
                    self.checkpoints.keep_draft(prefilled, 0)
            elif offset!=len(ids):
                raise RuntimeError("MTP prefill did not capture every request position")
            self.mtp_seed = cache, residual, prefilled
        else:
            if (engine.sparse and attention is None and capacity>engine.dense_budget and len(ids)>engine.dense_budget
                    and getattr(engine.ops,"sparse_prompt_strided",None) is not None):
                # Prefill writes the prompt into the decoder's K/V, which the decoder then owns: the end of a
                # long prefill does not hold a second copy of the prompt's K/V (as with MTP above).
                decode_kv = {}
            if capture:
                engine.prepare()
                draft = engine.speculative_decoder().draft_prefill(ids, self.target_slots)
            cache,self.last_hidden = engine.prefill(ids,visual,attention=attention,packed_owner=self.packed_owner,
                                                     decode_kv=decode_kv,checkpoint=checkpoint,
                                                     mixer_hook=None if draft is None else draft.capture)
            if draft is not None:
                residual, prefilled = draft.finish()
                if checkpoint is not None:
                    self.checkpoints.keep_draft(prefilled, 0)
                self._capture(prefilled, residual, [])
        if reuse_buffers:
            if reused != len(ids):
                self.run.reset(cache, retained=reused)
            if (self.run.positions.numel()!=slots or self.sampling!=sampling or 0<reused<len(ids)
                    or self.control_features!=self.features):
                # Appending can replace cache tensors. A different slot count
                # also changes the fixed mask seen by both decode graphs.
                self.graph = None
                self.decode_revision += 1
                self.run.positions = self.run.slot_positions[:slots]
        else:
            self._new_decode(cache, capacity, slots, delta, defer_index=defer_index,
                             use_dense_av=not mtp,decode_kv=decode_kv)
            if claimed:
                engine.speculative_decoder().hold_decoder_kv(self.run, self)
            self.uniform = torch.empty(1, dtype=torch.float32, device=engine.device)
        if engine.sparse:
            # The decoder owns K/V after prefill. Keep length-limited views in
            # the session cache so it does not pin a second copy of the prefix.
            for i,attn in self.run.attention.items():
                layer = self.run.cache.layers[i]
                layer.keys,layer.values = attn.keys[:,:,:len(ids)],attn.values[:,:,:len(ids)]
            if short:
                # The verification graphs read the prompt's index from the cache.
                self._cache_prefix(len(ids))
                if self.mtp_seed is not None:
                    # Reused decode buffers keep their own cache: the prefill's
                    # cache was copied into it and has no exported index.
                    self.mtp_seed = (self.run.cache, *self.mtp_seed[1:])
        self.cached, self.sampling, self.visual_id = ids.copy(), sampling, visual_id
        self.control_features = self.features
        self.rope_delta = delta
        return reused

    @property
    def features(self):
        return self.controls.features if self.controls is not None else Features()

    def _cache_prefix(self, length):
        cache = self.run.cache
        for i, attention in self.run.attention.items():
            layer = cache.layers[i]
            layer.keys = attention.keys[:, :, :length]
            layer.values = attention.values[:, :, :length]
            if self.engine.sparse:
                attention.flush_index(cache, length, self.run.rope)
                attention.export_index(layer, length)
        return cache

    def _restore_ple_context(self, cache, length):
        """Set the PLE n-gram context to the IDs before ``length`` for a continued prefill.

        Single-step decoding hashes the n-grams on the host from the session's IDs and does
        not keep the model's ID history in the cache, which a continued prefill reads."""
        for layer in self.engine.model.layers:
            ple = getattr(layer, "ple", None)
            if ple is None:
                continue
            embedding = ple.ple_embedding
            state = cache.layers[embedding.layer_idx].conv_states.get(2)
            if state is None:
                continue
            width = embedding.context_len
            context = self.cached[max(0, length-width):length]
            context = [embedding.eos_token_id]*(width-len(context)) + context
            state.copy_(torch.tensor(context, dtype=state.dtype).view_as(state))

    def _new_decode(self, cache, capacity, slots, delta, *, defer_index, use_dense_av, decode_kv=None):
        engine = self.engine
        self.defer_index, self.use_dense_av = defer_index, use_dense_av
        self.graph = None
        self.decode_revision += 1
        self.run = ShortDecode(engine.model, engine.head, cache, capacity, engine.ops,
                               slots, mapped_decode=True, shared=engine.shared,
                               allow_sparse=engine.sparse, defer_index=defer_index,decode_kv=decode_kv)
        if capacity > engine.dense_budget:
            engine.long_decoders.add(self.run)
        for attention in self.run.attention.values():
            attention.use_dense_av = use_dense_av
            attention.compatible_av = not use_dense_av
        if delta:
            positions = self.run.slot_positions + delta
            self.run.rope = engine.model.rotary_emb(self.run.head, positions.view(1, 1, -1))
        self.run.screen_head = engine.screen_head
        self.run.retain_hidden = True

    def _select(self, hidden, uniform):
        scores = project_head(hidden, self.engine.head)
        if not self.features.active:
            return self.sampling.select(scores,uniform,small_sampler=self.engine.small_sampler)
        return self._controlled(scores, uniform)

    def _controlled(self, logits, uniform):
        features, buffers = self.features, self.control_buffers
        adjusted = buffers.adjust(logits, features)
        token = adjusted.argmax() if self.sampling.greedy else self.sampling.select(adjusted, uniform)
        if features.logprobs:
            buffers.record(logits, token)
        return token

    def _promote_decode(self):
        budget = self.engine.dense_budget
        if (not self.defer_index or self.target_slots <= budget
                or self.run.positions.numel() > budget or len(self.cached) < budget):
            return
        cache = self._cache_prefix(budget)
        self.engine.release_bound_kv()
        self._new_decode(cache, self.engine.capacity, self.target_slots, self.rope_delta,
                         defer_index=True, use_dense_av=self.use_dense_av)

    def _decode(self, token, *, deferred=False):
        self._promote_decode()
        self.run.stage(self.cached,token)
        if self.graph is None:
            started = perf_counter()
            graph = torch.xpu.XPUGraph()
            sampling, engine = self.sampling, self.engine
            vocab = engine.model.config.vocab_size
            native_sample = (not sampling.greedy and engine.small_sampler is not None
                             and engine.ops.sample_shortlist is not None and 1 <= sampling.top_k <= 32
                             and 1e-7 <= sampling.top_p < 1 and sampling.temperature >= 1e-7
                             and vocab % 128 == 0 and sampling.top_k <= vocab // 128 <= 4096)
            self.sample_logits = self.sample_host = None
            host = engine.ops.sample_host_output(engine.stream) if native_sample else None
            with torch.xpu.graph(graph):
                if self.features.active:
                    self.result = self._controlled(self.run.step(return_logits=True), self.uniform)
                elif sampling.greedy:
                    self.result = self.run.step()
                else:
                    logits = self.run.step(return_logits=True)
                    if native_sample and logits.is_contiguous() and logits.dtype == torch.float32:
                        self.sample_logits, self.sample_host = logits, host
                        self.result = engine.ops.sample_vocabulary(
                            logits, self.uniform, sampling.top_k, sampling.temperature, sampling.top_p, host)
                    else:
                        self.result = sampling.select(logits, self.uniform, small_sampler=engine.small_sampler)
            self.graph = graph
            self.graph_setup_s = perf_counter()-started
        self.graph.replay()
        if deferred:
            if self.decode_token is None:
                self.decode_token = torch.empty((),dtype=torch.int64,pin_memory=True)
                self.decode_ready = torch.xpu.Event()
            self.decode_token.copy_(self.result[0],non_blocking=True)
            self.decode_ready.record(self.engine.stream)
            next_id = None
        elif self.features.active:
            next_id = int(self.result)
        elif self.sampling.greedy:
            next_id = self.run.resolve(self.result)
        else:
            if self.sample_host is not None:
                self.engine.stream.synchronize()
            next_id = int(self.result)
            if next_id < 0 and self.sample_logits is not None:
                next_id = int(self.sampling.select(self.sample_logits, self.uniform,
                                                   small_sampler=self.engine.small_sampler))
        self.last_hidden = self.run.final_hidden
        if self.mtp_resume is not None:
            if next_id is None:
                self.pending_residual = self.run.final_residual.clone()
            else:
                self.mtp_resume.record(self.run.final_residual,next_id)
        self.cached.append(token)
        return next_id

    def _finish_speculation(self, *, resume=False, length=None):
        self.mtp_seed = None
        if self.speculation is not None:
            self.speculation.commit(self, length)
            self.mtp_verified += self.speculation.verified
            self.mtp_accepted += self.speculation.accepted
            self.speculation = None
        if not resume:
            return
        # Continue with the attention weighting of ordinary decoding, so the rest of
        # the request produces the same IDs as a request without --mtp.
        self.use_dense_av = True
        for attention in self.run.attention.values():
            attention.use_dense_av = True
            attention.compatible_av = False
        self.graph = None
        self.decode_revision += 1

    def _draw(self, rng):
        """The request's next uniform number: first those MTP drew but did not use."""
        if self.spare_uniforms:
            return self.spare_uniforms.popleft()
        return min(rng.random(),1-2**-24)

    def _promotes(self):
        """Whether the next decode step replaces the dense decoder with one for the whole --context."""
        budget = self.engine.dense_budget
        return (self.defer_index and self.target_slots > budget
                and self.run.positions.numel() <= budget and len(self.cached) >= budget)

    def _next(self, token, remaining, sampling, rng, worker):
        if not self._promotes():
            return self._step(token, remaining, sampling, rng, worker)
        with ExitStack() as stack:
            # Wait for GPU memory outside the batch roster: the others in its group would wait for this step.
            with worker.paused(self) if worker is not None else nullcontext():
                engine = self.engine
                need = MemoryNeed(engine.memory_model.decoder(engine.capacity), new_decoder=True)
                stack.enter_context(engine.reserve_memory(need))
            return self._step(token, remaining, sampling, rng, worker, promoting=True)

    def _suspend_speculation(self, token):
        """The draft state a speculating request (or one whose seed is not used yet) keeps while it decodes with
        others, to speculate again once it is alone; ``token`` is the next input."""
        speculative = self.engine.speculative_decoder()
        if self.speculation is not None:
            return speculative.suspend(self.speculation)
        _, residual, prefilled = self.mtp_seed
        if prefilled is not None:
            # The draft prefill covers every prompt position but the last, whose row follows.
            return speculative.waiting(self.run.positions.numel(), prefilled, residual, [token])
        # Without the draft K/V kernel the seed is the rows of every prompt position: they are folded into the draft
        # state as decoded rows are.
        return speculative.waiting(self.run.positions.numel(), None, residual, self.cached[1:] + [token])

    def _capture(self, seed, rows, following):
        """Draft state built during a prefill without MTP; generate adds the first token."""
        self.mtp_capture = seed, rows, list(following)

    def _drop_waiting(self):
        """Forget the state kept for speculating again; a held draft graph goes back to the cache."""
        state, self.mtp_resume, self.pending_residual = self.mtp_resume, None, None
        if state is not None and state.graph is not None and self.engine.mtp_decoder is not None:
            with self.engine.gpu_turn():
                self.engine.mtp_decoder.give_back(state)

    def _reslot(self):
        """Room for the draft rows of a verification step past the generation limit, when the request was set up
        without it: more slots of the decoder it has (attention depends only on the causal length). A short
        request's dense decoder is not replaced for it; such a request does not speculate over its last tokens."""
        engine = self.engine
        drafts = engine.mtp_drafts
        if self.mtp_room >= drafts:
            return
        slots = min(engine.capacity, (self.request_end + drafts + 63) // 64 * 64)
        if slots <= self.target_slots or (slots > self.run.slot_positions.numel()
                                          and self.target_slots <= engine.dense_budget):
            return
        self.target_slots, self.mtp_room = slots, slots - self.request_end
        self.mtp_resume.capacity = slots
        if slots <= self.run.slot_positions.numel():
            self.run.positions = self.run.slot_positions[:slots]
            self.graph = None
            self.decode_revision += 1

    def _speculate_need(self, sampling, *, promoting=False):
        """What speculating again allocates: the decoder for the whole --context when the request decodes on the
        dense one (unless the caller reserved it), the draft graph and the verification graph of the request's
        slots unless it has them, and the growth of its draft state."""
        from qwen4_speculative import MTP_RESUME_SLACK_BYTES
        engine, state = self.engine, self.mtp_resume
        speculative = engine.speculative_decoder()
        slots, budget = self.target_slots, engine.dense_budget
        promote = self.run.slot_positions.numel() < slots
        size = state.growth_bytes()
        if promote and not promoting:
            size += engine.memory_model.decoder(engine.capacity)
        if slots > budget:
            if state.graph is None or state.graph.capacity != slots:
                size += MTP_DRAFT_BYTES_PER_SLOT * slots
            if engine.mtp_drafts > 1 or not sampling.greedy or self.rope_delta:
                if promote or speculative._bound(self.run, slots, engine.mtp_drafts + 1) is None:
                    size += engine.memory_model.rows_graph(engine.capacity)
            elif slots not in speculative.warm_targets and slots not in speculative.graphs:
                # One draft per step verifies on a pair graph with K/V of its own.
                size += engine.memory_model.decoder(slots)
        if size:
            size += MTP_RESUME_SLACK_BYTES
        return MemoryNeed(size, new_decoder=promote and not promoting)

    def _resume_speculation(self, token, remaining, sampling, rng, worker, *, promoting=False):
        """Speculate again once the request decodes alone. Returns the step's tokens, or None to decode without MTP
        (the state is dropped when memory or the verification graph does not allow it)."""
        engine = self.engine
        self._reslot()
        if remaining + self.mtp_room < engine.mtp_drafts + 1:
            return None
        state = self.mtp_resume
        if state.length != len(self.cached) or not state.ids or state.ids[-1] != token:
            self._drop_waiting()
            return None
        need = self._speculate_need(sampling, promoting=promoting)
        promote = self.run.slot_positions.numel() < self.target_slots
        if promote and engine.batch_worker is not None:
            # Batches hold the dense decoder that is replaced.
            engine.batch_worker.discard_graphs_for(self.run)
        with engine.try_reserve_memory(need) as granted:
            if not granted:
                self.mtp_stop = "memory"
                print(f"KiloArc: a request continues without MTP: speculating again needs about "
                      f"{need.bytes/2**30:.1f} GiB of GPU memory more", file=sys.stderr, flush=True)
                self._drop_waiting()
                return None
            with engine.gpu_turn(), torch.inference_mode(), torch.xpu.stream(engine.stream):
                started = perf_counter()
                if promote:
                    self._promote(len(self.cached))
                state.fold()
                if self.run.positions.numel() > engine.dense_budget:
                    # Past the dense budget a decoder indexes each position as it decodes it: nothing is deferred.
                    for attention in self.run.attention.values():
                        attention.indexed_length = max(attention.indexed_length, len(self.cached))
                # The verification graph starts from the decoder's state; deferred index rows are indexed first,
                # with the arithmetic single-step decoding uses.
                cache = self._cache_prefix(len(self.cached))
                self.speculation = engine.speculative_decoder().request(
                    self.run, cache, self.cached, state.rows[0], token, prefilled=state.seed, draft=state.graph,
                    sampling=sampling, rng=rng, small_sampler=engine.small_sampler, rope_delta=self.rope_delta,
                    owner=self)
                self.mtp_resume = self.pending_residual = None
                self.mtp_setup_s += perf_counter()-started
                if self.speculation is None:
                    self.mtp_stop = "unsupported"
                    return None
                if isinstance(getattr(self.speculation, "uniforms", None), deque) and self.spare_uniforms:
                    # Numbers drawn by an earlier speculation and not used come first.
                    self.speculation.uniforms = self.spare_uniforms
                    self.spare_uniforms = deque()
                self.mtp_resumes += 1
                self.mtp_stop = None
                return self.speculation.step(token, remaining)

    def _promote(self, length):
        """Replace the dense decoder by one for the whole --context at ``length`` committed positions."""
        cache = self._cache_prefix(length)
        self.engine.release_bound_kv()
        self._new_decode(cache, self.engine.capacity, self.target_slots, self.rope_delta,
                         defer_index=True, use_dense_av=self.use_dense_av)

    def _step(self, token, remaining, sampling, rng, worker, *, promoting=False):
        engine = self.engine
        if self.mtp_resume is not None and self.speculation is None and engine.active_requests<=1:
            # Alone again after concurrent requests (or started during them): speculate from here.
            result = self._resume_speculation(token, remaining, sampling, rng, worker, promoting=promoting)
            if result is not None:
                return result
        if self.mtp_resume is not None and self.mtp_resume.due():
            with engine.gpu_turn(), torch.inference_mode(), torch.xpu.stream(engine.stream):
                self.mtp_resume.fold()
        if self.mtp_seed is not None or self.speculation is not None:
            with engine.gpu_turn(), torch.inference_mode(), torch.xpu.stream(engine.stream):
                suspended = None
                if engine.active_requests>1:
                    self.mtp_stop = "concurrent"
                    suspended = self._suspend_speculation(token)
                elif remaining+self.mtp_room<engine.mtp_drafts+1:
                    # Only when the request fills the whole context: no slots are left
                    # for the draft rows of another verification step.
                    self.mtp_stop = "capacity"
                else:
                    if self.speculation is None:
                        started = perf_counter()
                        cache,residual,prefilled = self.mtp_seed
                        self.speculation = engine.speculative_decoder().request(
                            self.run,cache,self.cached,residual,token,prefilled=prefilled,
                            sampling=sampling,rng=rng,small_sampler=engine.small_sampler,
                            rope_delta=self.rope_delta,owner=self)
                        self.mtp_setup_s += perf_counter()-started
                        self.mtp_seed = None
                    if self.speculation is not None:
                        return self.speculation.step(token,remaining)
                    self.mtp_stop = "unsupported"
                self._finish_speculation(resume=True)
                self.mtp_resume = suspended
        # An isolated long MTP request can decode locally after fallback.
        # A queued batch would keep the last session's full KV alive while idle.
        long_speculation = self.mtp_verified and self.target_slots > engine.dense_budget
        if worker is not None and (not long_speculation or engine.active_requests>1):
            # Draw the request's random number here, in the same order as a solo request.
            uniform = None if sampling.greedy else self._draw(rng)
            return [worker.step(self,token,uniform)]
        controlled = self.features.active
        with engine.gpu_turn(), torch.inference_mode(), torch.xpu.stream(engine.stream):
            if not sampling.greedy:
                self.uniform.fill_(self._draw(rng))
            if controlled:
                self.controls.advance(token, self.control_buffers)
            deferred = (engine.active_requests>1 and sampling.greedy and not controlled
                        and isinstance(engine.screen_head,ScreenedW8Head))
            result = self._decode(token,deferred=deferred)
            if controlled and self.features.logprobs:
                self.token_logprobs.append(self.control_buffers.read())
        if deferred:
            # The per-session result stays valid while another request submits
            # work on the ordered queue.
            self.decode_ready.synchronize()
            result = self.run.resolve((self.decode_token,None))
            if self.mtp_resume is not None:
                self.mtp_resume.record(self.pending_residual,result)
                self.pending_residual = None
        return [result]

    def generate(self, ids, limit, sampling, *, stops=(), ignore_eos=False, visual=None,
                 controls=None, raw=False, stop_check=None):
        """Yield text pieces, or token IDs with ``raw``; return the request record.

        ``controls`` adds logit bias, penalties, a grammar or log-probabilities.
        ``stop_check(tokens)`` may end generation after any token.
        """
        engine = self.engine
        if not ids:
            raise ValueError("prompt must contain at least one token")
        if any(type(i) is not int or not 0 <= i < engine.model.config.vocab_size for i in ids):
            raise ValueError("prompt contains an ID outside the checkpoint vocabulary")
        if limit < 1 or len(ids)+limit-1 > engine.capacity:
            raise ValueError(f"prompt plus generated context exceeds {engine.capacity} tokens")
        if sampling.top_k > engine.model.config.vocab_size:
            raise ValueError("top-k exceeds the checkpoint vocabulary")
        if controls is not None and not controls.features.active:
            controls = None
        self.controls = controls
        self.token_logprobs = []
        if controls is not None and self.control_buffers is None:
            self.control_buffers = ControlBuffers(engine.device, engine.model.config.vocab_size)
        rng = random.Random(sampling.seed)
        output = TextOutput(engine.tokenizer, stops)
        tokens = []
        self.graph_setup_s = 0.0
        self.mtp_verified = self.mtp_accepted = 0
        self.mtp_setup_s,self.mtp_stop = 0.0,None
        # An anonymous conversation (prefix reuse) resumes from a checkpoint or starts afresh, never as a
        # continued session.
        reuse = self.checkpoints is not None
        retained = (not reuse and self.run is not None and bool(self.cached) and self.visual_id is None
                    and ids[:len(self.cached)] == self.cached)
        self.spare_uniforms = deque()
        self.mtp_resume = self.pending_residual = self.mtp_capture = None
        self.mtp_resumes = 0
        # A request MTP could serve speculates from the start when it is alone; otherwise it keeps the draft state
        # to speculate once it decodes alone (the output is the same either way).
        eligible = engine.mtp_kernel is not None and not retained and controls is None
        mtp = eligible and engine.active_requests<=1
        # With MTP the last verification step may write its draft rows past the
        # generation limit (they are dropped at the end): keep room for them. The
        # slot count does not change the output (attention depends only on the
        # causal length).
        need = len(ids)+limit-1+(engine.mtp_drafts if mtp else 0)
        slots = min(engine.capacity, ((need+63)//64)*64)
        self.request_end = len(ids)+limit-1
        self.mtp_room = slots-self.request_end
        if reuse:
            try:
                self._plan_reuse(ids, slots, visual, mtp, capture=eligible and not mtp)
            except BaseException:
                self.invalidate()
                raise
        stop_reason = "length"
        started = perf_counter()
        prefill_batch_size = 1
        try:
            prepared = None
            if engine.batch_worker is not None and visual is None and controls is None:
                from qwen4_batch_prefill import supports_prefill
                if not retained and not mtp and supports_prefill(engine,len(ids)):
                    prepared,prefill_batch_size = engine.batch_worker.prefill(ids)
            memory = engine.reserve_memory(self._memory_need(ids,slots,visual,mtp,capture=eligible and not mtp))
            with memory,engine.gpu_turn(),torch.inference_mode(),torch.xpu.stream(engine.stream):
                mtp = mtp and engine.active_requests<=1
                reused = self._start(ids,slots,sampling,visual,mtp=mtp,capture=eligible and not mtp,
                                     prepared=prepared)
                if not sampling.greedy:
                    self.uniform.fill_(min(rng.random(),1-2**-24))
                if controls is not None:
                    controls.start(self.control_buffers)
                device_token = self._select(self.last_hidden,self.uniform)
                if controls is not None and controls.logprobs:
                    self.token_logprobs.append(self.control_buffers.read())
                ready = None
                if engine.active_requests>1:
                    # Wait for this request's readback after the GPU turn is
                    # released. Later submissions cannot delay this event.
                    host_token = torch.empty(1,dtype=torch.long,pin_memory=True)
                    host_token.copy_(device_token.reshape(1),non_blocking=True)
                    ready = torch.xpu.Event()
                    ready.record(engine.stream)
                else:
                    token = int(device_token)
            if ready is not None:
                ready.synchronize()
                token = int(host_token[0])
            if self.mtp_capture is not None:
                seed, rows, following = self.mtp_capture
                self.mtp_capture = None
                self.mtp_resume = engine.speculative_decoder().waiting(self.target_slots, seed, rows,
                                                                     following + [token])
        except BaseException:
            self.invalidate()
            raise
        prefill_s = perf_counter()-started
        worker = None
        self.batched_steps = 0
        if engine.batch_worker is not None and controls is None:
            from qwen4_batch import BatchedDecode
            if BatchedDecode.supports(self.run):
                worker = engine.batch_worker
        decode_started = perf_counter()
        pending = deque([token])
        decoding = ExitStack()
        if worker is not None:
            # The worker groups the sessions that decode through it into fixed rosters.
            decoding.enter_context(worker.decoding(self))
        try:
            for i in range(limit):
                if not pending:
                    try:
                        pending.extend(self._next(token,limit-i,sampling,rng,worker))
                    except BaseException:
                        self.invalidate()
                        raise
                token = pending.popleft()
                if not ignore_eos and token in engine.eos:
                    stop_reason = "eos"
                    break
                tokens.append(token)
                if raw:
                    yield token
                else:
                    piece = output.push(tokens)
                    if piece:
                        yield piece
                    if output.stopped:
                        stop_reason = "stop"
                        break
                if controls is not None and controls.accept(token):
                    stop_reason = "stop"
                    break
                if stop_check is not None and stop_check(tokens):
                    stop_reason = "stop"
                    break
            if not raw:
                piece = output.push(tokens,final=True)
                if piece:
                    yield piece
        finally:
            decoding.close()
            if self.speculation is not None:
                # Without MTP the session holds the prompt and every returned token but the
                # last; after EOS, which is not returned, also the last. A verification step
                # can have consumed accepted drafts past the stop: leave them out, so the
                # retained session equals one decoded without MTP.
                consumed = len(ids)+len(tokens)-(stop_reason != "eos")
                with engine.gpu_turn(),torch.inference_mode(),torch.xpu.stream(engine.stream):
                    self._finish_speculation(length=consumed)
            self.mtp_seed = self.mtp_capture = None
            self._drop_waiting()
            if (not self.managed and mtp and self.mtp_verified and slots>engine.dense_budget
                    and torch.xpu.memory_reserved(engine.device)>MTP_LONG_RESERVED_BYTES):
                # Drop freed prefill allocations after a long request instead
                # of keeping them alongside the warmed verification graphs.
                with engine.gpu_turn(), torch.xpu.device(engine.device):
                    torch.xpu.empty_cache()
        return dict(text=output.emitted,ids=tokens,prompt_tokens=len(ids),reused_tokens=reused,
                    stop_reason=stop_reason,prefill_s=prefill_s,decode_s=perf_counter()-decode_started,
                    graph_setup_s=self.graph_setup_s,batched_steps=self.batched_steps,
                    prefill_batch_size=prefill_batch_size,
                    mtp_verified=self.mtp_verified,mtp_accepted=self.mtp_accepted,mtp_resumes=self.mtp_resumes,
                    mtp_setup_s=self.mtp_setup_s,mtp_stop=self.mtp_stop,
                    logprobs=self.token_logprobs[:len(tokens)] if controls is not None and controls.logprobs else None)



def collect(generator, emit):
    while True:
        try:
            part = next(generator)
        except StopIteration as finished:
            return finished.value
        emit(part)


def run_cli(engine, args, sampling):
    session = engine.session()
    from pathlib import Path
    try:
        images = [Path(filename).read_bytes() for filename in args.image]
    except OSError as error:
        raise ValueError(f"cannot read image: {error}") from error
    messages = []
    streaming = args.stream or args.interactive
    def generate(text):
        visual = None
        if args.chat or args.interactive or images:
            content = text
            if images and not messages:
                content = [{"type": "image"} for _ in images]+[{"type": "text", "text": text}]
            messages.append(dict(role="user", content=content))
            if images:
                visual = engine.vision_prompt(messages, images)
                ids = visual.ids
            else:
                ids = engine.chat(messages)
        else:
            ids = engine.encode(text)
        stream = session.generate(ids, args.tokens, sampling, stops=args.stop, ignore_eos=args.ignore_eos,
                                  visual=visual)
        if streaming:
            record = collect(stream, lambda part: print(part, end="", flush=True))
            print()
        else:
            record = collect(stream, lambda part: None)
            print(json.dumps(record, ensure_ascii=False) if args.json else record["text"])
        if args.interactive:
            messages.append(dict(role="assistant", content=record["text"]))

    if not args.interactive:
        generate(args.text)
        return
    while True:
        try:
            text = input("you> ")
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if text.strip():
            try:
                generate(text)
            except ValueError as error:
                messages.pop()
                print(f"error: {error}", flush=True)
