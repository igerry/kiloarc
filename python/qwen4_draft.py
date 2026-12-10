"""Qwen4's checkpoint MTP layer and its independent causal KV state."""
from copy import deepcopy
from dataclasses import dataclass
from functools import partial
from types import SimpleNamespace

import torch
from torch.nn.functional import linear
from transformers.cache_utils import DynamicCache
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextDecoderLayer, Qwen4MoeTextGatedResidual, Qwen4MoeTextRotaryEmbedding,
)

from qwen4_long_prompt import dense_causal_attention
from qwen4_sparse import compress, prefill_index, project_index, sparse_decode_values, sparse_projection
from qwen4_static import project_head
from qwen4_xpu import PackedRoutedExperts, packed_launcher


def rms(x, weight, epsilon):
    value = x.float()
    return (value * (value.square().mean(dim=-1,keepdim=True)+epsilon).rsqrt()
            * (1+weight.float())).to(x.dtype)


def load_parameters(module, source, prefix, device):
    weights = {key:source.tensor(prefix+key).to(device=device) for key in module.state_dict()}
    module.load_state_dict(weights,assign=True)
    return module.eval()


class DraftPredictor:
    """Combine target residual streams with the next token's embedding."""
    def __init__(self, source, model, head, ops, kernel):
        self.source, self.embeddings, self.head, self.ops = source, model.embed_tokens, head, ops
        self.device = model.rotary_emb.inv_freq.device
        self.config = cfg = deepcopy(model.config)
        settings = getattr(cfg,"mtp",{})
        if settings.get("num_hidden_layers",1)!=1 or getattr(cfg,"mtp_use_dedicated_embeddings",False):
            raise ValueError("the checkpoint needs a different MTP architecture")
        cfg.num_hidden_layers = 1
        cfg.layer_types = ["indexed_attention"]
        cfg.ple_layer_ids = []
        cfg.rope_parameters = dict(cfg.rope_parameters)
        if "rope_theta" in settings:
            cfg.rope_parameters["rope_theta"] = settings["rope_theta"]
        cfg._attn_implementation = "eager"
        cfg._experts_implementation = "eager"
        self.rotary = Qwen4MoeTextRotaryEmbedding(cfg).to(self.device)
        with torch.device("meta"):
            layer = Qwen4MoeTextDecoderLayer(cfg,0)
            mixer = Qwen4MoeTextGatedResidual(cfg,use_combine=False)
        prefix = "mtp.layers.0."
        layer.mlp.experts = PackedRoutedExperts(source,prefix+"mlp.experts",self.device,packed_launcher(kernel),
                                               gate_library=ops.library,bf16_intermediate=True,
                                               count_routes=True)
        self.layer = load_parameters(layer,source,prefix,self.device)
        self.mixer = load_parameters(mixer,source,"mtp.hyper_connection_mixer.",self.device)
        self.fc_embedding = source.tensor("mtp.fc_embedding.weight").to(self.device)
        self.fc_hidden = source.tensor("mtp.fc_hidden.weight").to(self.device)
        self.embedding_norm = source.tensor("mtp.pre_fc_norm_embedding.weight").to(self.device)
        self.hidden_norm = source.tensor("mtp.pre_fc_norm_hidden.weight").to(self.device)
        self.decode = NativeDraftDecode(self) if (
            ops.hc_down is not None and ops.hc_up is not None and ops.route_and_activate is not None
            and getattr(ops,"native_qsa_stage",None)=="weighted") else None

    def initial_hidden(self, hidden, tokens):
        embedded = self.embeddings(tokens).to(device=hidden.device,non_blocking=True)
        return self.merge_hidden(hidden,embedded)

    def merge_hidden(self, hidden, embedded):
        epsilon = self.config.rms_norm_eps
        residual = linear(rms(hidden,self.hidden_norm,epsilon).unflatten(-1,
                          (self.config.hc_count,self.config.hidden_size)),self.fc_hidden)
        common = linear(rms(embedded,self.embedding_norm,epsilon),self.fc_embedding)
        return (residual+common.unsqueeze(-2)).flatten(-2)

    def session(self, *, storage=None):
        return DraftSession(self,DynamicCache(config=self.config),storage=storage)


    def finish_layer(self, residual, inject, attended, *, multi=False):
        x = residual+(attended.unsqueeze(-2)*inject.unsqueeze(-1)).flatten(-2)
        inp,residual,inject = self.layer.mlp_hyper_connection(x)
        value = self.layer.mlp(inp)
        x = residual+(value.unsqueeze(-2)*inject.unsqueeze(-1)).flatten(-2)
        return (self.mixer(x), x) if multi else self.mixer(x)


class DraftHCWeights(SimpleNamespace):
    __hash__ = object.__hash__
    __eq__ = object.__eq__


class NativeDraftDecode:
    """Dense drafts use the same projection and residual kernels as target decode."""
    def __init__(self, predictor):
        from qwen4_dense_w8 import W8Linear, W8Router
        from qwen4_mtp_hc import NativeHCMix
        from qwen4_pointwise import SharedAndRouted

        self.p = predictor
        ops, layer = predictor.ops, predictor.layer
        launcher = W8Linear.bind(ops.library, hc_g32=True)

        def pack(weight):
            return W8Linear.pack(weight, launcher, group=32)

        def hc_weights(block):
            return DraftHCWeights(
                hc_norm=block.hc_norm, hc_count=block.hc_count,
                input_mix_weight_down=pack(block.input_mix_weight_down.weight),
                input_mix_weight_up=pack(block.input_mix_weight_up.weight),
                block_inject_weight=block.block_inject_weight,
            )

        attn = layer.self_attn
        self.fc_hidden, self.fc_embedding = pack(predictor.fc_hidden), pack(predictor.fc_embedding)
        self.attn_hc, self.mlp_hc = hc_weights(layer.attn_hyper_connection), hc_weights(layer.mlp_hyper_connection)
        self.hc_pair = NativeHCMix(ops, ops.library, 2)
        self.hc_rows = {}
        self.qkv = pack(torch.cat([proj.weight for proj in (attn.q_proj, attn.k_proj, attn.v_proj)]))
        self.out = pack(attn.o_proj.weight)
        mlp = layer.mlp
        shared = mlp.shared_expert
        self.moe = SharedAndRouted(SimpleNamespace(
            gate=W8Router(mlp.gate, pack(mlp.gate.weight)),
            shared_expert=SimpleNamespace(gate_proj=pack(shared.gate_proj.weight),
                                          up_proj=pack(shared.up_proj.weight),
                                          down_proj=pack(shared.down_proj.weight)),
            shared_expert_gate=mlp.shared_expert_gate, experts=mlp.experts), ops)
        self.final_down = pack(predictor.mixer.input_mix_weight_down.weight)
        up = predictor.mixer.input_mix_weight_up.weight
        self.final_up = up.reshape(4,128,16,16,8,2).permute(1,0,3,4,2,5).contiguous()

    def mix(self, rows):
        if rows == 1:
            return self.p.ops.mix
        if rows == 2:
            return self.hc_pair
        if rows not in self.hc_rows:
            from qwen4_mtp_rows import NativeRowsHC
            self.hc_rows[rows] = NativeRowsHC(self.p.ops, rows)
        return self.hc_rows[rows]

    def __call__(self, hidden, embeddings, positions, graph, chosen=None, *, multi=False):
        """The last row's output; with ``multi``, also its multi-stream hidden state
        (the input of the final mixer), which chained drafts take as the next hidden."""
        p, rows = self.p, embeddings.size(1)
        ops, attn = p.ops, p.layer.self_attn
        eps = p.config.rms_norm_eps
        residual = self.fc_hidden(rms(hidden,p.hidden_norm,eps).unflatten(-1,(4,2048)))
        common = self.fc_embedding(rms(embeddings,p.embedding_norm,eps))
        x = (residual+common.unsqueeze(-2)).flatten(-2)
        mix = self.mix(rows)
        normalized, residual, inject = mix(self.attn_hc, x)
        query, gate = ops.attention_inputs(attn, normalized, graph.rope, positions, graph.keys, graph.values,
                                          qkv=self.qkv)
        if graph.sparse:
            # Every row extends the compressed index, as target decoding does; only the
            # last row selects keys and attends, since only it produces a proposal.
            index_query = None
            for j in range(rows):
                index_query = ops.update_sparse_index(attn.indexer, normalized[:, j:j+1], graph.rope,
                                                      positions[j:j+1], graph.tail, graph.pools)
            value = ops.sparse_attention(query[:, :, -1:], graph.keys, graph.values, gate[:, -1:], positions[-1:],
                                         index_query, graph.pools, graph.capacity, attn.scaling)
            return self.finish(self.out(value), residual[:, -1:], inject[:, -1:], multi=multi)
        # Both positions contribute K/V. Only the last position produces a
        # proposal, so the preceding position need not run the rest of the layer.
        if chosen is None:
            query, gate, pos = query[:, :, -1:], gate[:, -1:], positions[-1:]
            residual, inject = residual[:, -1:], inject[:, -1:]
        else:
            query, pos = query.index_select(2, chosen), positions.index_select(0, chosen)
            # Retain the native QSA ABI's q/g interleaved stride.
            staged_gate = gate.new_empty((1,1,16,512))[...,256:]
            staged_gate.copy_(gate.index_select(1,chosen))
            gate = staged_gate
            residual, inject = residual.index_select(1,chosen), inject.index_select(1,chosen)
        if graph.capacity<=128 and ops.short_attention is not None:
            dots = query.reshape(1,2,8,256) @ graph.keys.transpose(-1,-2)
            value = ops.weighted_values(dots,graph.values,gate,pos,attn.scaling)
        elif graph.capacity>128:
            value = ops.native_attention(query, graph.keys, graph.values, gate, pos,
                                         graph.capacity, attn.scaling, dense=True)
        else:
            value, _ = dense_causal_attention(attn,query,gate,graph.keys,graph.values,
                                               graph.slots[None,:]>pos[:,None])
            # The reference helper includes the BF16 output projection.
            return self.finish(value,residual,inject,multi=multi)
        return self.finish(self.out(value),residual,inject,multi=multi)

    def finish(self, x, residual, inject, *, multi=False):
        p, ops = self.p, self.p.ops
        combined,norm = ops.combine_norm(self.mlp_hc,residual,x,inject)
        inp,residual,inject = ops.mix(self.mlp_hc,combined,norm)
        final,norm = ops.combine_norm(p.mixer,residual,self.moe(inp),inject)
        low = torch.nn.functional.silu(self.final_down(norm)*.25)
        output = final.new_empty((1,1,2048))
        ops.hc_up(low,self.final_up,norm,ops.sigmoid_lut,output)
        return (output[:, -1], final) if multi else output[:, -1]


@dataclass
class DraftSession:
    predictor: DraftPredictor
    cache: DynamicCache
    length: int = 0
    storage: tuple | None = None

    def append(self, hidden, following_ids, *, position_delta=0, sparse=False, cache_only=False, seed_index=True):
        """Follow each target hidden row with the actual next-token embedding."""
        p = self.predictor
        rows = len(following_ids)
        if not rows or hidden.shape != (1,rows,p.config.hc_count*p.config.hidden_size):
            raise ValueError("draft hidden rows must match the following token IDs")
        # The shared checkpoint embedding table is mapped on the host.
        tokens = torch.tensor([following_ids],device="cpu",dtype=torch.long)
        x = p.initial_hidden(hidden,tokens)
        positions = torch.arange(self.length,self.length+rows,device=p.device)
        rope = p.rotary(x,(positions+position_delta).view(1,1,-1))
        block = p.layer.self_attn
        inp, residual, inject = p.layer.attn_hyper_connection(x)
        end = self.length+rows
        if cache_only and self.storage is not None and p.ops.prepare_draft_kv is not None:
            keys,values = self.storage
            p.ops.seed_attention_cache(block,inp,rope,keys,values,self.length)
            layer = self.cache.layers[0]
            if not layer.is_initialized:
                layer.lazy_initialization(keys,values)
            layer.keys,layer.values = keys[:,:,:end],values[:,:,:end]
        else:
            keys = x.new_empty((1,2,rows,256))
            values = torch.empty_like(keys)
            q,gate = p.ops.attention_inputs(block,inp,rope,torch.arange(rows,device=p.device),keys,values)
            keys,values = self.cache.update(keys,values,0)
        if cache_only and not seed_index:
            self.length = end
            return None
        counts = torch.arange(end+1,device=p.device).view(1,-1)
        budget = block.indexer.token_budget
        native_layout = sparse and self.length>=budget and rows<=1024
        native_index = (partial(p.ops.sparse_prompt_indices,prefix=self.length)
                        if native_layout and getattr(p.ops,"prompt_index",None) is not None else None)
        indices = prefill_index(block.indexer,inp,rope,counts,self.cache,choose=not cache_only and end>budget,
                                native=native_index,prefix=self.length if sparse else None)
        if cache_only:
            # All cached values are projected before the draft attention and MLP.
            self.length = end
            return None
        if indices is None:
            all_positions = torch.arange(end,device=p.device)
            attended, _ = dense_causal_attention(block,q,gate,keys,values,all_positions>positions[:,None])
        elif native_layout and getattr(p.ops,"sparse_prompt",None) is not None:
            attended = block.o_proj(p.ops.sparse_prompt_attention(q,keys,values,gate,indices,block.scaling))
        else:
            attended = sparse_projection(block,q,gate,keys,values,indices)
        output = p.finish_layer(residual,inject,attended)
        self.length = end
        return output

    def proposal(self, hidden, following_ids, *, position_delta=0):
        values = self.append(hidden,following_ids,position_delta=position_delta)
        return int(project_head(values[:,-1],self.predictor.head).argmax(-1))


class DraftGraph:
    """Retain draft KV at fixed addresses for one to four inputs."""
    def __init__(self, predictor, capacity, screen, *, workspace=None, graph_pool=None):
        self.predictor, self.screen = predictor, screen
        indexer = predictor.layer.self_attn.indexer
        self.sparse = capacity>indexer.token_budget
        self.capacity = capacity
        self.graph_pool = graph_pool
        if workspace is None:
            self.keys = torch.zeros((1,2,capacity,256),device=predictor.device,dtype=torch.bfloat16)
            self.values = torch.zeros_like(self.keys)
        else:
            size = 2 * capacity * 256
            self.keys = workspace.keys.view(-1)[:size].view(1, 2, capacity, 256)
            self.values = workspace.values.view(-1)[:size].view_as(self.keys)
        self.slots = torch.arange(capacity,device=predictor.device)
        self.position = self.slots.new_empty(1)
        self.rope = predictor.rotary(self.keys,self.slots.view(1,1,-1))
        self.rope_base = 0
        ops = predictor.ops
        # Native sparse drafting: the target's single-row index update and live selection.
        self.native_sparse = (self.sparse and getattr(ops, "index_update", None) is not None
                              and getattr(ops, "live_index", None) is not None
                              and getattr(ops, "live_gather", None) is not None
                              and indexer.compress_ratio == 4 and indexer.token_budget == 2048)
        if self.sparse:
            ratio, width = indexer.compress_ratio, indexer.index_head_dim
            self.pools = self.keys.new_zeros((1,(capacity+ratio-1)//ratio,width))
            self.tail = self.keys.new_zeros((1,ratio,width+2*self.rope[0].size(-1)))
        self.graphs = {}
        self.length = 0
        self.embedding_table = None
        table = predictor.embeddings
        if not self.sparse and getattr(table,"parts",0) == 1:
            raw = table.src.tensor(table.name(0))
            if raw.dtype == table.dtype == torch.bfloat16 and raw.is_contiguous():
                self.embedding_table = raw
                self.embedding_ids = torch.empty(4, dtype=torch.long)
                self.embedding_host = torch.empty((4,raw.size(1)),dtype=raw.dtype,pin_memory=True)

    def set_position_base(self, base):
        if base==self.rope_base:
            return
        positions = self.slots.view(1,1,-1)+base
        for dst, src in zip(self.rope,self.predictor.rotary(self.keys,positions),strict=True):
            dst.copy_(src)
        self.rope_base = base

    def reset(self, seed):
        if seed.predictor is not self.predictor or seed.length>self.capacity:
            raise ValueError("draft graph seed differs from the active model or capacity")
        if seed.length:
            cache = seed.cache.layers[0]
            if self.keys.data_ptr()!=cache.keys.data_ptr():
                self.keys[:,:,:seed.length].copy_(cache.keys)
            if self.values.data_ptr()!=cache.values.data_ptr():
                self.values[:,:,:seed.length].copy_(cache.values)
            if self.sparse:
                groups = seed.length//self.predictor.layer.self_attn.indexer.compress_ratio
                self.pools[:,:groups].copy_(cache.compressed_states["indexer"][:,:groups])
                self.pools[:,groups:].zero_()
                self.tail.copy_(cache.compression_tails["indexer"])
        elif self.sparse:
            self.pools.zero_()
            self.tail.zero_()
        # Native AV loads full 16-token blocks and masks through zero
        # probabilities. Clear unretained values across shared slot shapes.
        self.keys[:,:,seed.length:].zero_()
        self.values[:,:,seed.length:].zero_()
        self.length = seed.length

    def forward(self, hidden, embeddings):
        p = self.predictor
        rows = embeddings.size(1)
        positions = self.position+self.slots[:rows]
        if p.decode is not None and (not self.sparse or self.native_sparse):
            output, multi = p.decode(hidden,embeddings,positions,self,multi=True)
            token = self.screen(output) if self.screen is not None else project_head(output,p.head).argmax(-1)
            return token, multi
        x = p.merge_hidden(hidden,embeddings)
        block = p.layer.self_attn
        normalized,residual,inject = p.layer.attn_hyper_connection(x)
        query,gate = p.ops.attention_inputs(block,normalized,self.rope,positions,self.keys,self.values)
        if self.sparse:
            indexer = block.indexer
            rope = tuple(part.index_select(1,positions) for part in self.rope)
            index_query,raw = project_index(indexer,normalized,rope)
            values = []
            for j in range(rows):
                pos = positions[j:j+1]
                ratio = indexer.compress_ratio
                self.tail.index_copy_(1,pos.remainder(ratio),raw[:,j:j+1])
                self.pools.index_copy_(1,pos//ratio,compress(indexer,self.tail.unsqueeze(1)))
                values.append(sparse_decode_values(p.ops,block,query[:,:,j:j+1],gate[:,j:j+1],self.keys,
                                                   self.values,index_query[:,j:j+1],self.pools,pos,self.capacity))
            value = torch.cat(values,dim=1)
        else:
            query = query.transpose(1,2).reshape(rows,2,8,256)
            dots = (query @ self.keys.transpose(-1,-2))*block.scaling
            future = (self.slots>positions[:,None]).view(rows,1,1,self.capacity)
            probabilities = dots.masked_fill(future,float("-inf")).softmax(-1,dtype=torch.float32).to(query.dtype)
            value = (probabilities @ self.values).reshape(1,rows,4096)
            value = value*gate.reshape_as(value).sigmoid()
        output, multi = p.finish_layer(residual,inject,block.o_proj(value),multi=True)
        output = output[:,-1]
        token = self.screen(output) if self.screen is not None else project_head(output,p.head).argmax(-1)
        return token, multi[:,-1:]

    def capture(self, rows):
        p = self.predictor
        hidden = self.keys.new_zeros((1, rows, p.config.hc_count * p.config.hidden_size))
        embeddings = self.keys.new_zeros((1, rows, p.config.hidden_size))
        graph = torch.xpu.XPUGraph()
        with torch.xpu.graph(graph, pool=self.graph_pool):
            output, multi = self.forward(hidden, embeddings)
        self.graphs[rows] = graph, hidden, embeddings, output, multi

    def warmup(self, rows=2):
        self.position.zero_()
        for rows in range(1, max(rows, 2)+1):
            self.capture(rows)
            self.graphs[rows][0].replay()
        torch.xpu.current_stream(self.predictor.device).synchronize()

    def proposal(self, hidden, following_ids):
        rows = len(following_ids)
        if not 1<=rows<=4 or self.length+rows>self.capacity or hidden.size(1)!=rows:
            raise ValueError("draft graph needs one to four aligned hidden rows within its capacity")
        self.position.fill_(self.length)
        # The tied checkpoint table lives on the host. Stage its selected
        # rows before capture rather than reading IDs back from the device.
        if self.embedding_table is not None:
            for i,token in enumerate(following_ids):
                self.embedding_ids[i] = token
            torch.index_select(self.embedding_table,0,self.embedding_ids[:rows],out=self.embedding_host[:rows])
            embeddings = self.embedding_host[:rows].unsqueeze(0)
        else:
            embeddings = self.predictor.embeddings(torch.tensor([following_ids])).to(hidden.device)
        if rows not in self.graphs:
            self.capture(rows)
        graph,model_input,staged,output,_ = self.graphs[rows]
        model_input.copy_(hidden)
        staged.copy_(embeddings,non_blocking=True)
        graph.replay()
        token = self.screen.resolve(output) if self.screen is not None else int(output)
        self.length += rows
        return token

    def chain(self, hidden, following_ids, count):
        """Propose ``count`` tokens. The first follows the target's hidden rows; each later
        one follows the draft's own multi-stream hidden state and the token before it.
        Only the target's rows stay in the draft cache."""
        tokens = [self.proposal(hidden, following_ids)]
        committed = self.length
        multi = self.graphs[len(following_ids)][4]
        try:
            while len(tokens) < count and self.length < self.capacity:
                tokens.append(self.proposal(multi, [tokens[-1]]))
                multi = self.graphs[1][4]
        finally:
            self.length = committed
        return tokens + tokens[-1:] * (count - len(tokens))
