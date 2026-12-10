"""Stateful text generation over the native Linux Qwen4 decoder."""
from collections import deque
from contextlib import ExitStack, contextmanager
from copy import deepcopy
from functools import partial
from dataclasses import dataclass
import json
import math
import random
from threading import Condition
from time import perf_counter
from unittest.mock import patch

import torch
from transformers import AutoTokenizer

from qwen4_chunk_prefill import ChunkPrefill
from qwen4_controls import ControlBuffers, Features
import qwen4_kv
from qwen4_long_prompt import LongPrompt
from qwen4_screen_head import ScreenedW8Head
from qwen4_static import ShortDecode, StagedInputs, deterministic_prefill_mode, project_head
from qwen4_slice import PROMPT


# The MTP warm-up prompt needs this much context; requests use MTP at any length.
MTP_MIN_TOKENS = 64
MTP_LONG_RESERVED_BYTES = 24 * 2**30
# Measured on the B70 with the speed preset (32K, 128K and 256K requests): device
# memory a request needs on top of the loaded model. The per-token part is the
# attention K/V, the compressed index and the long-prompt buffers.
CONTEXT_BYTES_PER_TOKEN = 62 * 1024
# Of that, the part that scales with the K/V row width of --kv-cache-dtype: the
# cache, its packed copy and the long-prompt buffers. Fitted to the peak memory
# growth from 32K to 128K tokens: 63, 34 and 16 KB per token for BF16, fp8 and
# nvfp4, which this model puts at 62, 34.8 and 20.3.
CONTEXT_KV_BYTES_PER_TOKEN = 58 * 1024
CONTEXT_FIXED_BYTES = 2**30
CONTEXT_MARGIN_BYTES = 2**30


def context_bytes_per_token():
    """Device memory per context position of one request, for the active KV cache format."""
    kv = CONTEXT_KV_BYTES_PER_TOKEN * qwen4_kv.width() // qwen4_kv.DIM
    return CONTEXT_BYTES_PER_TOKEN - CONTEXT_KV_BYTES_PER_TOKEN + kv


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
        self.active_requests = 0
        self.mtp_kernel, self.mtp_decoder = mtp_kernel,None
        # Draft tokens proposed per verification step (--mtp N).
        self.mtp_drafts = mtp_drafts
        self.memory_ceiling = None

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
        with self.ready:
            self.active_requests += 1
        try:
            yield
        finally:
            with self.ready:
                self.active_requests -= 1

    def context_limit(self):
        """Largest --context one request can use on this GPU, from the memory left after loading."""
        total = torch.xpu.get_device_properties(self.device).total_memory
        free = total - torch.xpu.memory_reserved(self.device) - CONTEXT_FIXED_BYTES - CONTEXT_MARGIN_BYTES
        tokens = max(0, free) // context_bytes_per_token()
        return min(int(tokens) // 1024 * 1024, self.model.config.max_position_embeddings)

    def report_context(self, stream=None):
        import sys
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
                      packed_owner=None, decode_kv=None):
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
                                    packed_slots=position+len(ids))
        embedded = None if visual is None or position else self._vision.embed(visual)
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
                self.trim_cache()
        return continuation.cache, hidden[:, -1]

    def trim_cache(self):
        # Each long-prompt chunk asks for slightly larger temporary buffers, so
        # the caching allocator keeps growing. The driver lets allocations
        # exceed VRAM by spilling to system memory, which makes every later
        # step slow; return cached blocks before that happens.
        if self.memory_ceiling is None:
            self.memory_ceiling = (torch.xpu.get_device_properties(self.device).total_memory
                                   - CONTEXT_MARGIN_BYTES)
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
                capture_short=True, decode_kv=None, mixer_hook=None):
        """``mixer_hook`` sees the input of the final mixer, as a forward pre-hook would."""
        self.prepare()
        length = len(ids)
        if capture_short and self.short_graph(length, visual):
            graph = self.short_graphs.get(length)
            if graph is None or (mixer_hook is not None and graph.mixer_input is None):
                keep = self.mtp_kernel is not None or mixer_hook is not None
                graph = self.short_graphs[length] = ShortTextGraph(self, ids, keep_mixer_input=keep)
            result = graph.prefill(ids)
            if mixer_hook is not None:
                mixer_hook(None, (graph.mixer_input.clone(),))
            return result
        handle = (None if mixer_hook is None
                  else self.model.hyper_connection_mixer.register_forward_pre_hook(mixer_hook))
        try:
            return self._prefill(ids, visual, attention=attention, packed_owner=packed_owner, decode_kv=decode_kv)
        finally:
            if handle is not None:
                handle.remove()

    def _prefill(self, ids, visual, *, attention, packed_owner, decode_kv):
        if self.sparse:
            cache, last = self.append_sparse(ids,visual=visual,attention=attention,
                                             packed_owner=packed_owner,decode_kv=decode_kv)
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
        self.mtp_resume = self.pending_residual = None
        self.mtp_room = 0
        self.token_logprobs = []

    def invalidate(self):
        self.cached.clear()
        self.packed_owner = object()
        self.mtp_seed = self.speculation = None
        self.run = self.graph = self.last_hidden = self.uniform = None
        self.decode_token = self.decode_ready = None
        self.sample_logits = self.sample_host = None

    def _start(self, ids, slots, sampling, visual, *, mtp=False, prepared=None):
        engine = self.engine
        self.target_slots = slots
        # A short prompt is prefilled by the captured graph, which defers its index, also
        # with MTP. Such a decoder then indexes each later position as it decodes it.
        short_mtp = mtp and engine.short_graph(len(ids),visual)
        defer_index = engine.defer_index and (not mtp or slots <= engine.dense_budget or short_mtp)
        capacity = engine.capacity
        if defer_index and ((len(ids) < engine.dense_budget and not mtp) or slots <= engine.dense_budget):
            capacity = engine.dense_budget
            slots = min(slots, capacity)
        visual_id = None if visual is None else visual.identity
        same_prefix = ids[:len(self.cached)] == self.cached and visual_id == self.visual_id
        reused = len(self.cached) if self.run is not None and same_prefix else 0
        delta = 0 if visual is None else visual.delta
        reuse_buffers = (self.run is not None and self.rope_delta == delta
                         and self.run.slot_positions.numel() == capacity
                         and self.defer_index == defer_index and self.use_dense_av == (not mtp))
        attention = self.run.attention if reuse_buffers else None
        decode_kv = None
        claimed = False
        short = False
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
            cache,self.last_hidden = prepared
        elif mtp:
            # Warm the shared decoder before capturing this request's rows.
            engine.prepare()
            # The draft's K/V follow each prefill chunk, so no copy of the target's residual
            # rows outlives the prefill.
            draft = engine.speculative_decoder().draft_prefill(ids, slots)
            residual, offset = None, 0
            if (engine.sparse and attention is None and len(ids)>engine.dense_budget
                    and getattr(engine.ops,"sparse_prompt_strided",None) is not None):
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
                                                     mixer_hook=capture if draft is None else draft.capture)
            prefilled = None
            if draft is not None:
                residual, prefilled = draft.finish()
            elif offset!=len(ids):
                raise RuntimeError("MTP prefill did not capture every request position")
            self.mtp_seed = cache, residual, prefilled
        else:
            cache,self.last_hidden = engine.prefill(ids,visual,attention=attention,packed_owner=self.packed_owner)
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

    def _next(self, token, remaining, sampling, rng, worker):
        engine = self.engine
        if (self.mtp_resume is not None and self.speculation is None and engine.active_requests<=1
                and remaining+self.mtp_room>=engine.mtp_drafts+1):
            # Alone again after concurrent requests: continue speculating from here.
            with engine.gpu_turn(), torch.inference_mode(), torch.xpu.stream(engine.stream):
                started = perf_counter()
                self.speculation = engine.speculative_decoder().resume(
                    self.run,self.cached,self.mtp_resume,token,spare=self.spare_uniforms,
                    sampling=sampling,rng=rng,small_sampler=engine.small_sampler,rope_delta=self.rope_delta)
                self.mtp_setup_s += perf_counter()-started
                self.mtp_resume = None
                if self.speculation is not None:
                    self.mtp_stop = None
                    return self.speculation.step(token,remaining)
        if self.mtp_seed is not None or self.speculation is not None:
            with engine.gpu_turn(), torch.inference_mode(), torch.xpu.stream(engine.stream):
                suspended = None
                if engine.active_requests>1:
                    self.mtp_stop = "concurrent"
                    if self.speculation is not None:
                        suspended = engine.speculative_decoder().suspend(self.speculation)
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
        retained = (self.run is not None and bool(self.cached) and self.visual_id is None
                    and ids[:len(self.cached)] == self.cached)
        self.spare_uniforms = deque()
        self.mtp_resume = self.pending_residual = None
        mtp = (engine.mtp_kernel is not None and not retained
               and engine.active_requests<=1 and controls is None)
        # With MTP the last verification step may write its draft rows past the
        # generation limit (they are dropped at the end): keep room for them. The
        # slot count does not change the output (attention depends only on the
        # causal length).
        need = len(ids)+limit-1+(engine.mtp_drafts if mtp else 0)
        slots = min(engine.capacity, ((need+63)//64)*64)
        self.mtp_room = slots-(len(ids)+limit-1)
        stop_reason = "length"
        started = perf_counter()
        prefill_batch_size = 1
        try:
            prepared = None
            if engine.batch_worker is not None and visual is None and controls is None:
                from qwen4_batch_prefill import supports_prefill
                if not retained and not mtp and supports_prefill(engine,len(ids)):
                    prepared,prefill_batch_size = engine.batch_worker.prefill(ids)
            with engine.gpu_turn(),torch.inference_mode(),torch.xpu.stream(engine.stream):
                mtp = mtp and engine.active_requests<=1
                reused = self._start(ids,slots,sampling,visual,mtp=mtp,prepared=prepared)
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
            self.mtp_seed = None
            if (mtp and self.mtp_verified and slots>engine.dense_budget
                    and torch.xpu.memory_reserved(engine.device)>MTP_LONG_RESERVED_BYTES):
                # Drop freed prefill allocations after a long request instead
                # of keeping them alongside the warmed verification graphs.
                with engine.gpu_turn(), torch.xpu.device(engine.device):
                    torch.xpu.empty_cache()
        return dict(text=output.emitted,ids=tokens,prompt_tokens=len(ids),reused_tokens=reused,
                    stop_reason=stop_reason,prefill_s=prefill_s,decode_s=perf_counter()-decode_started,
                    graph_setup_s=self.graph_setup_s,batched_steps=self.batched_steps,
                    prefill_batch_size=prefill_batch_size,
                    mtp_verified=self.mtp_verified,mtp_accepted=self.mtp_accepted,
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
