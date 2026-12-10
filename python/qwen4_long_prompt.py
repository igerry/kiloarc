"""Exact-length, fresh, unpadded prompts followed by KiloArc's static decoder."""
from contextlib import ExitStack
import ctypes as c
from functools import partial
import time
from unittest.mock import patch

import torch

import qwen4_kv
from qwen4_static import StagedInputs, project_head


# Smallest prompt piece whose dense attention weights come from the fused causal softmax.
CAUSAL_SOFTMAX_ROWS = 64


def dense_causal_values(block, q, gate, keys, values, future, active_queries=None, *, ops=None,
                        causal_offset=None):
    """causal_offset: the callers whose mask is the plain causal one (query row r sees keys up to
    causal_offset + r, the last row the last key) pass the position of their first row."""
    keys, values = qwen4_kv.dense(keys, values)
    n = gate.size(1)
    scores = q @ keys.repeat_interleave(block.num_key_value_groups, 1).transpose(-1, -2)
    if (causal_offset is not None and active_queries is None and n >= CAUSAL_SOFTMAX_ROWS
            and getattr(ops,"prompt_softmax",None) is not None and scores.is_contiguous()
            and scores.shape[:2] == (1,16) and causal_offset+n == scores.size(-1) <= 2048):
        weights = ops.causal_softmax(scores,causal_offset,block.scaling)
    else:
        scores = (scores * block.scaling).masked_fill(future, float("-inf"))
        weights = scores.softmax(dim=-1, dtype=torch.float32).to(q.dtype)
    if (active_queries is None and 17<=n<=64 and n==values.size(2)
            and getattr(ops,"prompt_dense_av",None) is not None):
        mixed = ops.dense_prompt_values(weights,values,gate)
        if mixed is not None:
            return mixed
    out = (weights @ values.repeat_interleave(block.num_key_value_groups, 1)).transpose(1, 2)
    if active_queries is not None:
        out = out[:,active_queries]
    out = out.reshape(1, n, -1) * gate.reshape(1, n, -1).sigmoid()
    return out


def dense_causal_attention(block,q,gate,keys,values,future,active_queries=None,*,ops=None,causal_offset=None):
    mixed = dense_causal_values(block,q,gate,keys,values,future,active_queries,ops=ops,causal_offset=causal_offset)
    return block.o_proj(mixed),None


class LongPrompt:
    def __init__(self, run, length):
        self.run = run
        self.length = length
        if any(length > a.block.indexer.token_budget for a in run.attention.values()):
            raise ValueError("prompt exceeds dense QSA budget")
        self.positions = torch.arange(length, device=run.head.device)
        self.future = self.positions[None, :] > self.positions[:, None]
        self.inputs = StagedInputs(run.model, run.host_ple, length, run.head, run.mapped)

    def attention(self, attn, hidden_states, position_embeddings, cache, **kwargs):
        block = attn.block
        n = self.length
        keys = hidden_states.new_empty((1, 2, n, qwen4_kv.width()))
        values = torch.empty_like(keys)
        q, gate = self.run.ops.attention_inputs(block, hidden_states, position_embeddings,
                                                self.positions, keys, values)
        cache.update(keys, values, block.layer_idx)
        return dense_causal_attention(block,q,gate,keys,values,self.future,ops=self.run.ops,causal_offset=0)

    def backbone(self, ids=None, *, inputs_embeds=None, position_ids=None):
        run = self.run
        # Only this private, fresh cache is transferred to ShortDecode. It never
        # feeds a subsequent Transformers indexer or accepts a caller's mask.
        with ExitStack() as stack:
            for a in run.attention.values():
                stack.enter_context(patch.object(a.block, "forward", partial(self.attention, a)))
            pos = self.positions.view(1, -1) if position_ids is None else position_ids
            args = dict(use_cache=True, position_ids=pos,
                        attention_mask={"linear_attention": None, "indexed_attention": None})
            if ids is None:
                # HF creates CPU counters and copies them on first use. Capture
                # device-local zeroes so every replay starts from a fresh count.
                from transformers.cache_utils import DynamicCache
                cache = DynamicCache(config=run.model.config)
                for layer in cache.layers:
                    if hasattr(layer, "cumulative_length_linear"):
                        layer.cumulative_length_linear = torch.zeros_like(
                            layer.cumulative_length_linear, device=run.head.device)
                self.configure_cache(cache,stack)
                args["cache"] = cache
                ple = run.model.layers[1].ple.ple_embedding
                stack.enter_context(patch.object(ple, "forward", lambda *a, **kw: self.inputs.ple_value))
                args.update(inputs_embeds=self.inputs.embedding, ple_input_ids=self.positions.view(1, -1))
            else:
                tokens = torch.tensor([ids], device=run.head.device)
                if inputs_embeds is None:
                    args["input_ids"] = tokens
                else:
                    args.update(inputs_embeds=inputs_embeds, ple_input_ids=tokens)
            return run.model(**args)

    def configure_cache(self, cache, stack):
        pass

    def last_hidden(self, hidden):
        return hidden[:, -1]

    def stage(self, ids):
        if len(ids) != self.length:
            raise ValueError("graph replay requires the captured prompt length")
        self.inputs.stage(ids)

    def captured_forward(self, keep_hidden=False):
        pre = self.backbone()
        if keep_hidden:
            self.hidden = pre.last_hidden_state
        winner = project_head(self.last_hidden(pre.last_hidden_state), self.run.output_head).argmax(-1)
        self.run.reset(pre.cache)
        return winner

    def capture(self, warm_ids, *, keep_hidden=False):
        self.stage(warm_ids)
        self.captured_forward()
        self.graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(self.graph):
            self.result = self.captured_forward(keep_hidden)
        self.graph.replay()
        torch.xpu.synchronize()

    def __call__(self, ids):
        start = time.perf_counter()
        self.stage(ids)
        self.host_stage_s = time.perf_counter() - start
        self.graph.replay()
        return int(self.result)


def bucket_length(length):
    if not 64 <= length <= 256:
        raise ValueError("prompt buckets cover 64 to 256 tokens")
    if length in (64,256):
        return length
    return min(255, ((length+15)//16)*16)


class BucketPrompt(LongPrompt):
    """One experimental right-padded graph with a device-side valid length."""
    def __init__(self, run, length):
        super().__init__(run, bucket_length(length))
        self.pad_token = run.host_ple.eos
        self.valid = self.positions.new_empty(1)
        self.host_valid = torch.empty((1,),dtype=torch.long,pin_memory=True)
        self.conv_taps = self.positions.new_tensor([-4,-3,-2,-1])
        ple = run.model.layers[1].ple
        self.ple_taps = torch.arange(-ple.short_conv_state_len,0,device=self.positions.device)
        self.experts = [layer.mlp.experts for layer in run.model.layers]
        kernel = self.experts[0].kernel(run.ops.library, "qwen4_counted_xmx8_packed_limited")
        kernel.argtypes = [c.c_void_p]*15 + [c.c_size_t,c.c_char_p,c.c_size_t]
        kernel.restype = c.c_int
        self.grouped = kernel
        self.rows = run.ops.bind(run.ops.library.delta_rows_limited,8,count=True)
        if not all(expert.packed_expert_tiles for expert in self.experts):
            raise ValueError("prompt buckets require packed counted experts")

    def stage(self, ids):
        if bucket_length(len(ids)) != self.length:
            raise ValueError("prompt does not fit the captured bucket")
        self.inputs.stage([*ids, *([self.pad_token]*(self.length-len(ids)))])
        self.host_valid[0] = len(ids)
        self.valid.copy_(self.host_valid,non_blocking=True)

    def last_hidden(self, hidden):
        return hidden.index_select(1,self.valid-1).squeeze(1)

    def configure_cache(self, cache, stack):
        cache.kiloarc_prompt_valid = self.valid
        cache.kiloarc_prompt_conv_taps = self.conv_taps
        cache.kiloarc_prompt_rows = self.rows
        update = cache.update_conv_state
        def update_tail(states, layer_idx, state_idx=0, **kwargs):
            result = update(states,layer_idx,state_idx=state_idx,**kwargs)
            if state_idx == 1:
                tail = states.index_select(-1,self.valid+self.ple_taps)
                cache.get_conv_state(layer_idx,state_idx=state_idx).copy_(tail)
            return result
        cache.update_conv_state = update_tail

        def grouped(*args):
            # Existing entry ends with capacity, error pointer, error size.
            return self.grouped(*args[:-3], self.valid.data_ptr(), *args[-3:])
        for expert in self.experts:
            stack.enter_context(patch.object(expert,"grouped",grouped))
