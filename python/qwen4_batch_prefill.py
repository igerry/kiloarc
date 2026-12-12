"""Fresh dense text prompts sharing stateless projections on one B70."""
from contextlib import ExitStack, contextmanager
from functools import partial
from itertools import chain
from unittest.mock import patch

import torch
from torch import nn
from transformers.cache_utils import DynamicCache

import qwen4_kv
from qwen4_dense_w8 import W8Linear, per_request_dispatch
from qwen4_long_prompt import dense_causal_values
from qwen4_sparse import prefill_index
from qwen4_static import deterministic_prefill_mode

def supports_prefill(engine, length):
    # Below 64 tokens every row-count dependent kernel takes its short-prompt
    # form, which batched prefill reproduces with per_request_dispatch.
    return (17<=length<64
            and all(isinstance(layer.self_attn.q_proj,W8Linear) for layer in engine.model.layers
                    if hasattr(layer,"self_attn"))
            and all(getattr(layer.linear_attn,"prompt_rows",None) is not None
                    and length>=layer.linear_attn.prompt_min
                    for layer in engine.model.layers if hasattr(layer,"linear_attn")))


def batch_prefill(engine, inputs, *, all_hidden=False, residuals=False):
    """Prefill two to four fresh prompts together: per prompt its cache and last hidden row (every row with
    ``all_hidden``), and with ``residuals`` the multi-stream rows before the final mixer (None otherwise)."""
    model,ops = engine.model,engine.ops
    sizes = [len(ids) for ids in inputs]
    if not 2<=len(sizes)<=4 or any(not supports_prefill(engine,n) for n in sizes):
        raise ValueError("batch prefill needs two or four fresh dense text prompts")
    engine.prepare()
    caches = [DynamicCache(config=model.config) for _ in sizes]
    counts = torch.arange(max(sizes)+1,device=engine.device)
    local = counts[:-1]
    ids = torch.tensor([list(chain.from_iterable(inputs))],device=engine.device)
    position_ids = torch.cat([local[:n] for n in sizes]).unsqueeze(0)
    future = local[None,:]>local[:,None]

    def attention(block, hidden_states, position_embeddings, **kwargs):
        projected = block.q_proj(hidden_states),block.k_proj(hidden_states),block.v_proj(hidden_states)
        ropes = [tensor.split(sizes,dim=1) for tensor in position_embeddings]
        values = []
        projected_parts = zip(*(t.split(sizes,dim=1) for t in projected),strict=True)
        for n,cache,x,parts,rope in zip(sizes,caches,hidden_states.split(sizes,dim=1),projected_parts,
                                       zip(*ropes,strict=True),strict=True):
            k = parts[0].new_empty((1,2,n,qwen4_kv.width()))
            v = torch.empty_like(k)
            rope = tuple(t.contiguous() for t in rope)
            q,gate = ops.append_qkv(block,*parts,rope,local[:n],k,v)
            cache.update(k,v,block.layer_idx)
            if engine.sparse:
                prefill_index(block.indexer,x,rope,counts[:n+1].view(1,-1),cache,choose=False,prefix=0)
            values.append(dense_causal_values(block,q,gate,k,v,future[:n,:n],ops=ops))
        return block.o_proj(torch.cat(values,dim=1)),None

    def delta(block, hidden_states, **kwargs):
        projected = block.project_prompt(hidden_states)
        parts = zip(*(t.split(sizes,dim=1) for t in projected),strict=True)
        values = [block.prompt_features(items,cache) for items,cache in zip(parts,caches,strict=True)]
        return block.original.out_proj(torch.cat(values,dim=1))

    def ple(forward, hidden_states, ids, _cache, **kwargs):
        return torch.cat([forward(x,y,cache,**kwargs)
                          for x,y,cache in zip(hidden_states.split(sizes,dim=1),ids.split(sizes,dim=1),
                                               caches,strict=True)],dim=1)

    def per_request(forward, x, *args, **kwargs):
        # oneDNN picks its blocking from the row count, so a BF16 projection
        # of the joined rows can round differently from the same rows alone.
        dim = x.dim()-2
        if x.dim()<2 or x.size(dim)!=sum(sizes):
            return forward(x,*args,**kwargs)
        return torch.cat([forward(part.contiguous(),*args,**kwargs) for part in x.split(sizes,dim=dim)],dim=dim)

    with deterministic_prefill_mode(engine.deterministic), per_request_dispatch(max(sizes)), ExitStack() as stack:
        for module in model.modules():
            if type(module) is nn.Linear:
                stack.enter_context(patch.object(module,"forward",partial(per_request,module.forward)))
        for layer in model.layers:
            if layer.ple is not None:
                stack.enter_context(patch.object(layer.ple,"forward",partial(ple,layer.ple.forward)))
            if hasattr(layer,"self_attn"):
                block = layer.self_attn
                stack.enter_context(patch.object(block,"forward",partial(attention,block)))
            else:
                block = layer.linear_attn
                stack.enter_context(patch.object(block,"forward",partial(delta,block)))
        seen = []
        if residuals:
            # Observes the final mixer's input; the arithmetic is unchanged.
            stack.enter_context(observe(model.hyper_connection_mixer, seen))
        result = model(input_ids=ids,position_ids=position_ids,use_cache=False,
                       attention_mask={"linear_attention":None,"indexed_attention":None})
    chunks = result.last_hidden_state.split(sizes,dim=1)
    rows = seen[-1].split(sizes,dim=1) if seen else (None,)*len(sizes)
    return [(cache,x if all_hidden else x[:,-1],row) for cache,x,row in zip(caches,chunks,rows,strict=True)]


@contextmanager
def observe(module, seen):
    handle = module.register_forward_pre_hook(lambda _module, args: seen.append(args[0]))
    try:
        yield
    finally:
        handle.remove()
