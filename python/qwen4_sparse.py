"""Causal Qwen4 compressed-key attention for long contexts."""
import math

import torch
from transformers.models.qwen4_moe.modeling_qwen4_moe import apply_rotary_pos_emb, prepare_compression_groups

import qwen4_kv
from qwen4_static import CachedAttention


def project_index(indexer, hidden, rope, *, query_needed=True):
    dim = indexer.index_head_dim
    q, k = indexer.index_qk_proj(hidden).split((indexer.index_n_heads*dim,dim),dim=-1)
    cos,sin = rope
    q = (apply_rotary_pos_emb(indexer.q_layernorm(q.unflatten(-1,(-1,dim))),
                              cos=cos,sin=sin,unsqueeze_dim=2) if query_needed else None)
    return q, torch.cat((k,cos,sin),dim=-1)


_row_chunks = {}


def row_chunk(projection, sample):
    """The most rows per call (16, 8, 4 or 2, else 1) for which this projection gives every row
    bit-identical to projecting that row alone. Linear kernels may round by row count, so
    this is checked once per shape and device instead of assumed."""
    key = (projection.in_features, projection.out_features, sample.dtype, str(sample.device))
    if key not in _row_chunks:
        generator = torch.Generator().manual_seed(0)
        x = (torch.randn((1, 16, projection.in_features), generator=generator)*1.5).to(sample.dtype).to(sample.device)
        single = torch.cat([projection(x[:, j:j+1]) for j in range(16)], dim=1)
        _row_chunks[key] = next((size for size in (16, 8, 4, 2)
                                 if torch.equal(torch.cat([projection(x[:, j:j+size]) for j in range(0, 16, size)],
                                                          dim=1), single)), 1)
    return _row_chunks[key]


def index_projection_rows(projection, hidden):
    """Index projections of many rows, each as single-step decoding computes it."""
    size = row_chunk(projection, hidden)
    return torch.cat([projection(hidden[:, j:j+size]) for j in range(0, hidden.size(1), size)], dim=1).contiguous()


def compress(indexer, groups):
    dim = indexer.index_head_dim
    rope_width = (groups.size(-1)-dim)//2
    key, cos, sin = groups.split((dim,rope_width,rope_width),dim=-1)
    pooled = indexer.k_layernorm(key.float().mean(dim=-2).to(key.dtype))
    return apply_rotary_pos_emb(pooled.unsqueeze(2), cos=cos[...,0,:], sin=sin[...,0,:],
                                unsqueeze_dim=2).squeeze(2)


def group_scores(query, pools, dim):
    scores = (query.float() @ pools.float().transpose(-1,-2).unsqueeze(1)).relu().sum(dim=-2)
    return scores*(1/math.sqrt(dim))


def select(indexer, query, pools, lengths):
    """Unpadded batch-one selection with a stable group-ID tie break."""
    ratio, budget = indexer.compress_ratio, indexer.token_budget
    device = query.device
    shape = tuple(query.shape[:2])
    if pools.size(1) == 0:
        offsets = torch.arange(ratio-1, device=device).view(1, 1, -1).expand(*shape, -1)
        return offsets.masked_fill(offsets>=lengths.unsqueeze(-1),-1)
    scores = group_scores(query,pools,indexer.index_head_dim)
    order = torch.arange(pools.size(1), device=device)
    complete = lengths.unsqueeze(-1)//ratio
    ranked = (scores.contiguous().view(torch.int32).long() << 32) | (0xffffffff-order)
    ranked.masked_fill_(order>=complete, -1)
    chosen = ranked.topk(min(budget//ratio, pools.size(1)),dim=-1,sorted=False).indices
    offsets = torch.arange(ratio,device=device)
    full = (chosen.unsqueeze(-1)*ratio+offsets).masked_fill(chosen.unsqueeze(-1)>=complete.unsqueeze(-1), -1)
    tail = complete*ratio+offsets[:-1]
    tail = tail.masked_fill(tail>=lengths.unsqueeze(-1),-1)
    indices = torch.cat((full.flatten(-2), tail),dim=-1)
    # Physical KV order makes the floating-point reduction reproducible across
    # different top-k algorithms. Unused entries occupy only the right padding.
    marker = 0x7fffffff
    ordered = indices.masked_fill(indices<0,marker).sort(dim=-1).values
    return ordered.masked_fill(ordered==marker,-1)


def append_unpadded_groups(indexer, states, tail, cache, prefix):
    ratio = indexer.compress_ratio
    past, remainder = divmod(prefix,ratio)
    if remainder:
        if tail is None:
            raise ValueError("the retained compressed-key tail is missing")
        states = torch.cat((tail[:,:remainder],states),dim=1)
    complete, remainder = divmod(states.size(1),ratio)
    end = complete*ratio
    layer = cache.layers[indexer.layer_idx]
    pools = layer.compressed_states.get("indexer")
    if past and (pools is None or pools.size(1)<past):
        raise ValueError("the retained compressed-key prefix is incomplete")
    if pools is not None:
        pools = pools[:,:past]
    if complete:
        packed = compress(indexer,states[:,:end].unflatten(1,(-1,ratio)))
        pools = packed if pools is None or not past else torch.cat((pools,packed),dim=1)
    if pools is None:
        pools = states.new_empty((1,0,indexer.index_head_dim))
    if remainder:
        tail = torch.nn.functional.pad(states[:,end:],(0,0,0,ratio-remainder))
    else:
        tail = states.new_zeros((1,ratio,states.size(-1)))
    layer.compressed_states["indexer"] = pools
    layer.compression_tails["indexer"] = tail
    return pools


def prefill_index(indexer, hidden, rope, counts, cache, *, choose, native=None, prefix=None):
    query, states = project_index(indexer,hidden,rope,query_needed=choose)
    n = hidden.size(1)
    ratio = indexer.compress_ratio
    tail = cache.get_compression_tail(indexer.layer_idx)
    if prefix is not None and not cache.is_recording_past(indexer.layer_idx):
        pools = append_unpadded_groups(indexer,states,tail,cache,prefix)
    else:
        groups,tail = prepare_compression_groups(states,counts,group_size=ratio,tail=tail)
        pools = cache.update_compressed_states(compress(indexer,groups),indexer.layer_idx,counts,n,
                                               group_size=ratio,tail=tail,groups=groups)
    if not choose:
        return None
    return native(query,pools) if native is not None else select(indexer,query,pools,counts[:,-n:])


def sparse_values(query, gate, keys, values, indices, scale):
    dim = query.size(-1)
    kv_heads = keys.size(1)
    groups = query.size(1)//kv_heads
    width = indices.size(-1)
    outputs = []
    # Bound gathered K/V workspace independently of the model's chunk size.
    for offset in range(0, query.size(2), 128):
        selection = indices[:,offset:offset+128]
        rows = selection.size(1)
        index = selection.reshape(-1).clamp_min(0)
        k, v = qwen4_kv.dense(*(x[0].index_select(1,index).unsqueeze(0) for x in (keys,values)))
        k, v = (x[0].reshape(kv_heads,rows,width,dim).transpose(0,1) for x in (k,v))
        q = query[:,:,offset:offset+rows].transpose(1,2).reshape(rows,kv_heads,groups,dim)
        scores = (q @ k.transpose(-1,-2))*scale
        scores = scores.masked_fill(selection.reshape(rows,1,1,width)<0, float("-inf"))
        p = scores.softmax(dim=-1,dtype=torch.float32).to(query.dtype)
        outputs.append((p @ v).reshape(1,rows,-1))
    out = outputs[0] if len(outputs)==1 else torch.cat(outputs,dim=1)
    return out*gate.reshape_as(out).sigmoid()


def sparse_projection(block, query, gate, keys, values, indices):
    return block.o_proj(sparse_values(query,gate,keys,values,indices,block.scaling))


def sparse_decode_values(ops, block, q, gate, keys, values, query, pools, pos, slots):
    indexer = block.indexer
    ratio, budget = indexer.compress_ratio, indexer.token_budget
    native = getattr(ops,"native_qsa",None) is not None
    if (native and getattr(ops,"live_index",None) is not None
            and ops.live_gather is not None and slots > budget and ratio == 4 and budget == 2048
            and query.shape == (1,1,4,128) and query.dtype == pools.dtype == torch.bfloat16):
        return ops.sparse_attention(q,keys,values,gate,pos,query,pools,slots,block.scaling)
    indices = select(indexer,query,pools[:,:max(1,slots//ratio)],(pos+1).view(1,1))
    if getattr(ops,"invariant_qsa",None) is not None and q.size(2)==1 and indices.size(-1)<=2051:
        # Selected keys are in KV order; below the token budget they are all
        # the keys, so this equals dense decode bit for bit.
        index = indices.reshape(-1).clamp_min(0)
        selected_keys,selected_values = (tensor.index_select(2,index) for tensor in (keys,values))
        last = (indices>=0).sum().reshape(1)-1
        return ops.invariant_attention(q,selected_keys,selected_values,gate,last,indices.size(-1),block.scaling)
    if native and indices.size(-1)>128:
        index = indices.reshape(-1).clamp_min(0)
        selected_keys,selected_values = (tensor.index_select(2,index) for tensor in (keys,values))
        last = (indices>=0).sum().reshape(1)-1
        return ops.native_attention(q,selected_keys,selected_values,gate,last,indices.size(-1),block.scaling)
    return sparse_values(q,gate,keys,values,indices,block.scaling)


class SparseCachedAttention(CachedAttention):
    """Static full K/V plus compressed-key slots at absolute positions."""
    def __init__(self, block, prefix, capacity, ops, *, shared=None, defer_index=False, decode_kv=None):
        super().__init__(block,prefix,capacity,ops,shared=shared,allow_sparse=True,decode_kv=decode_kv)
        self.indexer = block.indexer
        ratio = self.indexer.compress_ratio
        self.pools = prefix.keys.new_empty((1, (capacity+ratio-1)//ratio, self.indexer.index_head_dim))
        tail = prefix.compression_tails.get("indexer")
        # Short service graphs can leave the initial index entirely deferred.
        # Their indexer stores 128 key features and two 64-wide RoPE vectors.
        shape = (1, ratio, self.indexer.index_head_dim + 2*64)
        self.tail = (prefix.keys.new_empty(shape) if tail is None else torch.empty_like(tail))
        self.offsets = torch.arange(ratio,device=self.tail.device)
        self.deferred_rows = (prefix.keys.new_empty((1, self.indexer.token_budget, 2048)) if defer_index else None)
        self.reset_index(prefix)

    def reset_index(self, prefix, *, retained=0):
        pending = getattr(prefix, "kiloarc_index_rows", None)
        if pending is not None:
            self.deferred_rows[:,:pending.size(1)].copy_(pending)
            self.tail.zero_()
            self.indexed_length = 0
            del prefix.kiloarc_index_rows
            return
        ratio = self.indexer.compress_ratio
        begin, complete = retained//ratio, prefix.keys.size(2)//ratio
        self.pools[:,begin:complete].copy_(prefix.compressed_states["indexer"][:,begin:complete])
        # Unused index slots are masked by the current causal length.
        self.pools[:,complete:].zero_()
        self.tail.copy_(prefix.compression_tails["indexer"])
        self.indexed_length = prefix.keys.size(2)

    @property
    def native_index(self):
        indexer = self.indexer
        return (getattr(self.ops, "index_update", None) is not None
                and indexer.compress_ratio == 4 and self.tail.shape == (1, 4, 256)
                and (indexer.index_n_heads, indexer.index_kv_heads, indexer.index_head_dim) == (4, 1, 128))

    def remember_rows(self, slots):
        return self.deferred_rows if slots <= self.indexer.token_budget else None

    def flush_index(self, cache, length, rope):
        start = self.indexed_length
        if self.deferred_rows is None or length <= start:
            return
        if length > self.indexer.token_budget:
            # Sparse decode maintains its index as it consumes each token.
            length = self.indexer.token_budget
            if length <= start:
                return
            raise ValueError("deferred QSA rows were not committed before sparse decode")
        layer = cache.layers[self.indexer.layer_idx]
        if self.native_index:
            # Index the rows as single-step decoding does, so a position's compressed key
            # does not depend on whether it was decoded, verified or deferred.
            rows = self.deferred_rows[:, start:length]
            if getattr(self.ops, "index_update_rows", None) is not None:
                projected = index_projection_rows(self.indexer.index_qk_proj, rows)
                self.ops.update_sparse_index_rows(self.indexer, projected, rope, start, self.tail, self.pools)
            else:
                positions = torch.arange(start, length, device=self.tail.device)
                for j in range(length-start):
                    self.ops.update_sparse_index(self.indexer, rows[:, j:j+1], rope, positions[j:j+1],
                                                 self.tail, self.pools)
            self.indexed_length = length
            self.export_index(layer, length)
            return
        self.export_index(layer, start)
        row_rope = tuple(part[:,start:length] for part in rope)
        _, states = project_index(self.indexer, self.deferred_rows[:,start:length], row_rope, query_needed=False)
        pools = append_unpadded_groups(self.indexer, states, layer.compression_tails["indexer"], cache, start)
        first = start // self.indexer.compress_ratio
        self.pools[:,first:pools.size(1)].copy_(pools[:,first:])
        self.tail.copy_(layer.compression_tails["indexer"])
        self.indexed_length = length

    def export_index(self, layer, length):
        ratio = self.indexer.compress_ratio
        layer.compressed_states["indexer"] = self.pools[:,:length//ratio]
        layer.compression_tails["indexer"] = self.tail.masked_fill(
            self.offsets.view(1,-1,1)>=length%ratio,0)

    def __call__(self,x,pos,rope,mask):
        q,gate = self.ops.attention_inputs(self.block,x,rope,pos,self.keys,self.values,
                                           self.decode_q,self.decode_qkv,remember=self.remember_rows(mask.numel()))
        values,project = self.attend_sparse(x,q,gate,pos,rope,mask)
        return project(values)

    def attend_sparse(self, x, q, gate, pos, rope, mask):
        slots = mask.numel()
        dense = slots<=self.indexer.token_budget
        if dense and self.deferred_rows is not None:
            return self.attend(q,gate,pos,mask,self.keys,self.values),self.decode_o
        ratio = self.indexer.compress_ratio
        if not dense and self.native_index:
            query = self.ops.update_sparse_index(self.indexer, x, rope, pos, self.tail, self.pools)
        else:
            row_rope = tuple(part.index_select(1,pos) for part in rope)
            query,states = project_index(self.indexer,x,row_rope,query_needed=not dense)
            self.tail.index_copy_(1,pos.remainder(ratio),states)
            self.pools.index_copy_(1,pos//ratio,compress(self.indexer,self.tail.unsqueeze(1)))
        if dense:
            mixed = self.attend(q,gate,pos,mask,self.keys,self.values)
        else:
            mixed = sparse_decode_values(self.ops,self.block,q,gate,self.keys,self.values,query,self.pools,pos,slots)
        return mixed,self.decode_o
