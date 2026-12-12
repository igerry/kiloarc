"""Shared-weight decode for independent B70 requests."""
from collections import OrderedDict, deque
from concurrent.futures import Future
from contextlib import contextmanager
import ctypes as c
from threading import Condition, Thread
from time import perf_counter

import torch

from qwen4_batch_prefill import batch_prefill
from qwen4_dense_w8 import W8Linear
from qwen4_static import project_head
from qwen4_sparse import SparseCachedAttention


def addresses(tensors):
    return (c.c_void_p*len(tensors))(*(v.data_ptr() for v in tensors))


class BatchedDecode:
    """Capture a fixed roster while leaving KV and recurrent state with each request."""
    def __init__(self, runs, samplers=None, small_sampler=None):
        """``samplers`` gives each row's (Sampling, uniform tensor); greedy rows take the argmax."""
        self.runs = tuple(runs)
        self.samplers = tuple(samplers) if samplers is not None else None
        self.small_sampler = small_sampler
        self.rows = len(self.runs)
        if self.rows not in (2,3,4) or not all(self.supports(run) for run in self.runs):
            raise ValueError("shared-weight decode requires two to four compatible W8 requests")
        one = self.runs[0]
        if any(run.model is not one.model or run.ops is not one.ops for run in self.runs):
            raise ValueError("requests in a batch must share model weights and runtime")
        self.model, self.ops = one.model, one.ops
        self.layers, self.head = one.mlp, one.output_head
        suffix = {2:"_pair",3:"_three",4:"_four"}[self.rows]
        lib = self.ops.library
        self.hc_down = self.ops.bind(getattr(lib,"qwen4_w8_hc_down_staged"+suffix),8)
        self.hc_up = self.ops.bind(getattr(lib,"qwen4_w8_hc_up_mix_g32"+suffix),6)
        self.hc_norm = self.ops.bind(lib.qwen4_hc_norm_decode_batch,3,epsilon=True,count=True)
        self.residual_norm = self.ops.bind(lib.qwen4_residual_norm_decode_batch,6,epsilon=True,count=True)
        self.hc_final = self.ops.bind(lib.qwen4_hc_final_batch,5,count=True)
        self.delta_project = lib.qwen4_w8_project_conv_batch
        self.delta_project.argtypes = [c.c_void_p]*9+[c.c_size_t,c.c_char_p,c.c_size_t]
        self.delta_project.restype = c.c_int
        self.delta_step = lib.qwen4_delta_step_batch
        self.delta_step.argtypes = [c.c_void_p]*6+[c.c_size_t,c.c_char_p,c.c_size_t]
        self.delta_step.restype = c.c_int
        route = lib.qwen4_route_with_shared_gate_batch
        route.argtypes = self.ops.route_with_gate.argtypes
        route.restype = c.c_int
        self.route = route
        experts = self.model.layers[0].mlp.experts
        self.expert_gate = self.ops.bind(experts.kernel(lib,"qwen4_gate_xmx_shared_down"+suffix),8)
        self.expert_down = self.ops.bind(experts.kernel(lib,"qwen4_down_xmx_bf16"),8,count=True)
        self.delta_buffers = {}
        for i in range(len(self.model.layers)):
            if i in one.attention:
                continue
            layers = [run.cache.layers[i] for run in self.runs]
            conv = addresses([layer.conv_states[0] for layer in layers])
            counts = addresses([layer.cumulative_length_linear for layer in layers])
            recurrent = addresses([layer.recurrent_states[0] for layer in layers])
            self.delta_buffers[i] = conv,counts,recurrent
        self.graph = None
        self.setup_s = 0.0

    @staticmethod
    def supports(run):
        return (run is not None and run.cached_final_mix and run.mlp
                and next(iter(run.mlp.values())).combined_shared_down is not None
                and hasattr(run.ops.library,"qwen4_delta_step_batch")
                and all(isinstance(attention.decode_qkv,W8Linear) for attention in run.attention.values()))

    def mix(self, block, x, norm):
        if norm is None:
            norm = torch.empty_like(x)
            self.hc_norm(x,block.hc_norm.weight,norm,eps=block.hc_norm.eps,tokens=self.rows)
        low = x.new_empty((1,self.rows,256))
        inject = x.new_empty((1,self.rows,4))
        mixed = x.new_empty((1,self.rows,2048))
        dots = x.new_empty((self.rows,65536),dtype=torch.float32)
        down,up = block.input_mix_weight_down,block.input_mix_weight_up
        self.hc_down(norm,down.data,down.scales,block.block_inject_weight.weight,
                     self.ops.silu_quarter,dots,low,inject)
        self.hc_up(low,up.data,up.scales,norm,self.ops.sigmoid_lut,mixed)
        return mixed,x,inject

    def combine(self, block, residual, value, inject):
        out,norm = torch.empty_like(residual),torch.empty_like(residual)
        self.residual_norm(residual,block.hc_norm.weight,norm,value,inject,out,
                           eps=block.hc_norm.eps,tokens=self.rows)
        return out,norm

    def attention(self, index, x, ropes, masks):
        first = self.runs[0].attention[index]
        qgate,k,v = first.decode_qkv(x).split((8192,512,512),dim=-1)
        value = []
        for row,run in enumerate(self.runs):
            cached = run.attention[index]
            parts = (t[:,row:row+1] for t in (qgate,k,v))
            remember = cached.remember_rows(masks[row].numel()) if isinstance(cached,SparseCachedAttention) else None
            query,gate = self.ops.append_qkv(cached.block,*parts,ropes[row],run.pos,cached.keys,cached.values,
                                             hidden=x[:,row:row+1],remember=remember)
            if isinstance(cached,SparseCachedAttention):
                mixed,_ = cached.attend_sparse(x[:,row:row+1],query,gate,run.pos,ropes[row],masks[row])
            else:
                mixed = cached.attend(query,gate,run.pos,masks[row],cached.keys,cached.values)
            value.append(mixed)
        return first.decode_o(torch.cat(value,dim=1))

    def delta(self, index, delta, x):
        block = delta.original
        proj = delta.packed_in
        conv,lengths,recurrent = self.delta_buffers[index]
        packed = x.new_empty((1,self.rows,12352))
        out = x.new_empty((1,self.rows,4096))
        norm = torch.empty_like(out)
        error = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        if self.delta_project(queue,proj.data.data_ptr(),proj.scales.data_ptr(),x.data_ptr(),
                              conv,block.conv1d.weight.data_ptr(),self.ops.conv_silu.data_ptr(),
                              lengths,packed.data_ptr(),self.rows,error,len(error)):
            raise RuntimeError(error.value.decode())
        if self.delta_step(queue,packed.data_ptr(),block.A_log.data_ptr(),block.dt_bias.data_ptr(),
                           recurrent,out.data_ptr(),self.rows,error,len(error)):
            raise RuntimeError(error.value.decode())
        gate = packed[:,:,8192:12288].contiguous()
        self.ops.prompt_delta_norm(out,gate,block.norm.weight,norm,eps=block.norm.variance_epsilon,tokens=self.rows)
        return delta.packed_out(norm)

    def moe(self, index, x):
        block = self.layers[index]
        x = x.reshape(self.rows,2048)
        router,gate,up = block.packed(x).split((256,512,512),dim=-1)
        scalar = x.new_empty((self.rows,1))
        weights,ids,active = self.ops.shared_inputs(router,gate,up,block.block.gate.norm_topk_prob,
                                      scalar=(x,block.scalar_weight,scalar),scalar_launch=self.route)
        expert,down = block.block.experts,block.combined_shared_down
        intermediate = x.new_empty((self.rows,8,512))
        shared,out = torch.empty_like(x),torch.empty_like(x)
        self.expert_gate(x,ids,expert.gate_packets,intermediate,active,down.data,down.scales,shared)
        self.expert_down(ids,weights,expert.down_packets,intermediate,out,shared,scalar,self.ops.sigmoid_lut,
                         tokens=self.rows)
        return out.view(1,self.rows,2048)

    def forward(self):
        inputs,ple_values,ropes,masks = zip(*(run.decode_inputs() for run in self.runs),strict=True)
        x = torch.cat(inputs,dim=1)
        norm = None
        for i,layer in enumerate(self.model.layers):
            if layer.ple is not None:
                values = []
                for row,run in enumerate(self.runs):
                    branch = run.ple_cached if i in run.cached_ple_layers else run.ple_reference
                    values.append(branch(layer.ple,x[:,row:row+1],ple_values[row]))
                x = torch.cat(values,dim=1)
            inp,residual,inject = self.mix(layer.attn_hyper_connection,x,norm)
            if i in self.runs[0].attention:
                attended = self.attention(i,inp,ropes,masks)
            else:
                attended = self.delta(i,layer.linear_attn,inp)
            x,norm = self.combine(layer.mlp_hyper_connection,residual,attended,inject)
            inp,residual,inject = self.mix(layer.mlp_hyper_connection,x,norm)
            value = self.moe(i,inp)
            if i+1==len(self.model.layers):
                x,norm = self.combine(self.model.hyper_connection_mixer,residual,value,inject)
            elif self.model.layers[i+1].ple is None:
                x,norm = self.combine(self.model.layers[i+1].attn_hyper_connection,residual,value,inject)
            else:
                x,norm = self.ops.residual(residual,value,inject),None
        block = self.model.hyper_connection_mixer
        self.residual = x
        low = torch.nn.functional.silu(block.input_mix_weight_down(norm)*.25)
        mixed = norm.new_empty((1,self.rows,2048))
        self.hc_final(low,self.ops.hc_up_weights[block],norm,self.ops.sigmoid_lut,mixed,tokens=self.rows)
        logits = project_head(mixed[0],self.head)
        if self.samplers is None or all(sampling.greedy for sampling,_ in self.samplers):
            return mixed,logits,logits.argmax(-1)
        # Each row samples with its own request's settings and uniform draw, the
        # same selection a request uses when it decodes alone.
        ids = [logits[row].argmax() if sampling.greedy else
               sampling.select(logits[row],uniform,small_sampler=self.small_sampler).reshape(())
               for row,(sampling,uniform) in enumerate(self.samplers)]
        return mixed,logits,torch.stack(ids)

    def replay(self, histories, tokens=None):
        if tokens is None:
            tokens = (None,) * self.rows
        for run,history,token in zip(self.runs,histories,tokens,strict=True):
            run.stage(history,token)
        self.setup_s = 0.0
        if self.graph is None:
            started = perf_counter()
            self.graph = torch.xpu.XPUGraph()
            with torch.xpu.graph(self.graph):
                self.hidden,self.logits,self.ids = self.forward()
            self.setup_s = perf_counter()-started
        self.graph.replay()
        return self.ids.tolist()


class BatchWorker:
    """Collect ready decode steps while first-token work keeps the normal GPU queue.

    Sessions that decode through the worker are split into fixed groups of four, in the
    order they started decoding (the last group takes the rest). A group runs when all its
    members have their next step queued, so the rosters, and the captured graphs, stay
    the same from step to step; the groups change only when a session starts or stops
    decoding. A member that is late by more than ``roster_wait`` seconds (its client reads
    slowly, say) does not hold the others: what is queued then runs, up to four steps."""
    roster_wait = 0.005

    def __init__(self, engine):
        self.engine = engine
        self.condition = Condition()
        self.pending = deque()
        self.prefills = deque()
        self.prefill_next = True
        self.active = 0
        self.decoders = []
        self.groups = {}
        self.closed = False
        self.graphs = OrderedDict()
        self.thread = Thread(target=self._serve,name="kiloarc-decode",daemon=True)
        self.thread.start()

    @contextmanager
    def request(self):
        with self.condition:
            self.active += 1
            self.condition.notify_all()
        try:
            yield
        finally:
            with self.condition:
                self.active -= 1
                self.condition.notify_all()

    @contextmanager
    def decoding(self, session):
        """Register ``session`` as decoding through the worker until the block ends."""
        with self.condition:
            self.decoders.append(session)
            self._regroup()
        try:
            yield
        finally:
            with self.condition:
                self.decoders.remove(session)
                self._regroup()

    @contextmanager
    def paused(self, session):
        """Take a decoding ``session`` out of the rosters for the block, while it waits for GPU memory."""
        with self.condition:
            self.decoders.remove(session)
            self._regroup()
        try:
            yield
        finally:
            with self.condition:
                self.decoders.append(session)
                self._regroup()

    def release_idle(self):
        """Drop captured batches with a member that no longer decodes here: a batch keeps its members' buffers."""
        with self.engine.gpu_turn():
            with self.condition:
                live = {id(session.run) for session in self.decoders}
            for key in tuple(self.graphs):
                if any(member not in live for member, _ in key):
                    del self.graphs[key]

    def _regroup(self):
        # Fours in the order the sessions started decoding: fuller rosters cost less per row
        # (4+1 rows take less time than 3+2), and requests prefilled together decode together.
        self.groups = {id(session): index//4 for index, session in enumerate(self.decoders)}
        self.condition.notify_all()

    def _roster(self):
        """The queued steps of the first group (in queue order) whose members are all queued."""
        queued = {id(task[0]) for task in self.pending}
        seen = set()
        for task in self.pending:
            group = self.groups.get(id(task[0]))
            if group is None:
                # Not registered: it runs on its own, now.
                return [task]
            if group in seen:
                continue
            seen.add(group)
            members = [key for key, value in self.groups.items() if value == group]
            if all(key in queued for key in members):
                return [t for t in self.pending if self.groups.get(id(t[0])) == group]
        return None

    def step(self, session, token, uniform=None):
        """Queue one decode step; ``uniform`` is the request's random draw when it samples."""
        result = Future()
        with self.condition:
            if self.closed:
                raise RuntimeError("the GPU batch worker has stopped")
            self.pending.append((session,token,uniform,result))
            self.condition.notify_all()
        return result.result()

    def prefill(self, ids):
        result = Future()
        with self.condition:
            if self.closed:
                raise RuntimeError("the GPU batch worker has stopped")
            self.prefills.append((ids,result))
            self.condition.notify_all()
        return result.result()

    def close(self):
        with self.condition:
            self.closed = True
            self.condition.notify_all()
        self.thread.join()
        self.graphs.clear()

    def discard_graphs_for(self, run):
        # A captured batch retains its participants' device buffers.
        run_id = id(run)
        with self.engine.gpu_turn():
            for key in tuple(self.graphs):
                if any(member == run_id for member, _ in key):
                    del self.graphs[key]

    def _ready(self):
        with self.condition:
            self.condition.wait_for(lambda: self.closed or self.pending or self.prefills)
            if not self.pending and not self.prefills:
                return None
            prefill = bool(self.prefills and (self.prefill_next or not self.pending))
            self.prefill_next = not prefill
            if prefill:
                if not self.closed:
                    self.condition.wait_for(lambda: self.closed or len(self.prefills)>=4,timeout=.003)
                count = min(4,len(self.prefills))
                return True,[self.prefills.popleft() for _ in range(count)]
            deadline = perf_counter()+self.roster_wait
            roster = self._roster()
            while roster is None and not self.closed and not self.prefills:
                remaining = deadline-perf_counter()
                if remaining <= 0:
                    break
                self.condition.wait(remaining)
                roster = self._roster()
            if roster is None:
                count = min(len(self.pending),4)
                return False,[self.pending.popleft() for _ in range(count)]
            for task in roster:
                self.pending.remove(task)
            return False,roster

    def _execute_prefill(self, tasks):
        inputs,results = zip(*tasks,strict=True)
        with self.engine.gpu_turn(),torch.inference_mode(),torch.xpu.stream(self.engine.stream):
            # With MTP each prompt's multi-stream rows are kept (observed, not recomputed): the request builds its
            # draft state from them to speculate once it decodes alone.
            rows = self.engine.mtp_kernel is not None
            try:
                if len(inputs)>1:
                    states = batch_prefill(self.engine,inputs,residuals=rows)
                else:
                    seen = []
                    hook = (lambda _module, args: seen.append(args[0])) if rows else None
                    states = [(*self.engine.prefill(inputs[0],mixer_hook=hook),seen[-1] if seen else None)]
            except Exception as error:
                for result in results:
                    result.set_exception(error)
                return
        for result,state in zip(results,states,strict=True):
            result.set_result((state,len(states)))

    def _execute(self, tasks):
        for session,_,uniform,_ in tasks:
            if uniform is not None:
                session.uniform.fill_(uniform)
        if len(tasks)==1:
            session,token,_,_ = tasks[0]
            return [session._decode(token)]
        sessions,tokens,_,_ = zip(*tasks,strict=True)
        for session in sessions:
            session._promote_decode()
        key = tuple((id(session.run),session.decode_revision) for session in sessions)
        if key not in self.graphs:
            if len(self.graphs)>=2:
                self.graphs.popitem(last=False)
            self.graphs[key] = BatchedDecode([session.run for session in sessions],
                                             [(session.sampling,session.uniform) for session in sessions],
                                             small_sampler=self.engine.small_sampler)
        self.graphs.move_to_end(key)
        graph = self.graphs[key]
        winners = graph.replay([s.cached for s in sessions], tokens)
        # Members that will speculate once they decode alone keep each row's multi-stream state (one copy).
        residual = graph.residual.clone() if any(s.mtp_resume is not None for s in sessions) else None
        for row,(session,token) in enumerate(zip(sessions,tokens,strict=True)):
            if session.mtp_resume is not None:
                session.mtp_resume.add(residual[:,row:row+1],[winners[row]])
            session.cached.append(token)
            session.last_hidden = graph.hidden[:,row]
            session.batched_steps += 1
            session.graph_setup_s += graph.setup_s
        return winners

    def _serve(self):
        while ready := self._ready():
            prefill,tasks = ready
            if prefill:
                self._execute_prefill(tasks)
                continue
            # Order the roster by session identity across replays. The model
            # and its mutable stream still have one owner for this GPU turn.
            tasks.sort(key=lambda item: id(item[0]))
            with self.engine.gpu_turn(),torch.inference_mode(),torch.xpu.stream(self.engine.stream):
                try:
                    winners = self._execute(tasks)
                except Exception as error:
                    for session,_,_,result in tasks:
                        session.invalidate()
                        result.set_exception(error)
                    self.graphs.clear()
                    continue
            for (_,_,_,result),token in zip(tasks,winners,strict=True):
                result.set_result(token)
