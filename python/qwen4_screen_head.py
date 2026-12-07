"""Use an INT8 dot product to bound greedy logits, then refine overlapping rows."""
import ctypes as c

import torch
from torch.nn import functional as F


class ScreenedHead:
    def __init__(self, weight, library):
        rows, width = weight.shape
        if weight.dtype != torch.bfloat16 or width != 2048 or not weight.is_contiguous():
            raise ValueError("screened output head requires contiguous 2048-wide BF16 rows")
        self.dense = weight
        self.quant = torch.empty_like(weight, dtype=torch.int8)
        self.scales = weight.new_empty(rows, dtype=torch.float32)
        self.norm = torch.empty_like(self.scales)
        self.error = torch.empty_like(self.scales)
        for start in range(0, rows, 2048):
            sl = slice(start, start + 2048)
            w = weight[sl].float()
            scale = w.abs().amax(dim=1).clamp_min(1e-20) / 127
            q = (w / scale[:, None]).round().clamp(-127, 127).to(torch.int8)
            self.quant[sl].copy_(q)
            self.scales[sl] = scale
            # Accumulate offline norms in FP64. Inflate before storing as FP32.
            wd = w.double()
            self.norm[sl] = wd.norm(dim=1) * 1.00001
            self.error[sl] = (wd - q.double() * scale.double()[:, None]).norm(dim=1) * 1.00001
        if not torch.isfinite(self.norm).all().item() or self.norm.max().item() > 1e12:
            raise ValueError("checkpoint head outside the finite screening range")
        self.bounds = library.qwen4_head_bounds
        self.bounds.argtypes = [c.c_void_p] * 10 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.bounds.restype = c.c_int
        self.refine = library.qwen4_refine_head
        self.refine.argtypes = [c.c_void_p] * 9 + [c.c_size_t, c.c_char_p, c.c_size_t]
        self.refine.restype = c.c_int
        self.fallback_count = 0

    def __call__(self, x):
        xf = x.float()
        # The clamp also makes the all-zero hidden state well defined.
        scale = xf.abs().amax().clamp_min(1e-20) / 127
        q = (xf / scale).round().clamp(-127, 127).to(torch.int8)
        dot = torch._int_mm(q, self.quant.T).view(-1)
        nx = xf.norm()
        ex = (xf - q.float() * scale).norm()
        # w*x - wq*xq = (w-wq)*x + wq*(x-xq). The kernel applies
        # Cauchy-Schwarz to both terms and includes FP32 rounding slack.
        rows = self.dense.size(0)
        upper = x.new_empty(rows)
        block_lower = x.new_empty((rows+255)//256)
        err = c.create_string_buffer(256)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        args = (dot, scale, self.scales, nx, ex, self.norm, self.error, upper, block_lower)
        if self.bounds(queue, *(t.data_ptr() for t in args), rows, err, len(err)):
            raise RuntimeError(err.value.decode())
        threshold = block_lower.amax()
        lower_result = torch.empty_like(upper)
        upper_result = torch.empty_like(upper)
        args = (self.dense, x, upper, threshold, self.norm, nx, lower_result, upper_result)
        if self.refine(queue, *(t.data_ptr() for t in args),
                       self.dense.size(0), err, len(err)):
            raise RuntimeError(err.value.decode())
        best = lower_result.argmax().view(1)
        upper_result.scatter_(0, best, lower_result.gather(0, best))
        certified = (upper_result.argmax() == best) & (nx < 1e12) & torch.isfinite(threshold)
        return torch.where(certified, best, -1), x

    def resolve(self, result):
        token, x = result
        token = int(token)
        if token >= 0:
            return token
        self.fallback_count += 1
        return int(F.linear(x, self.dense).argmax(-1))


class ScreenedW8Head:
    """Use the high four bits as an index into the authoritative W8A16 head."""
    def __init__(self, head, library):
        if (head.in_features != 2048 or head.scales.size(1) != 64 or head.out_features % 16
                or head.output_dtype != torch.float32):
            raise ValueError("W8 screening requires group 32, 2048 inputs and FP32 logits")
        valid = (head.scales >= 0) & (head.scales <= 1.e6)
        if not valid.all().item():
            raise ValueError("output scales outside the supported finite range")
        self.head = head
        self.tiles = head.out_features//16
        self.fallback_count = 0
        self.index = torch.empty((head.out_features,1024), device=head.data.device,dtype=torch.uint8)
        for start in range(0,head.out_features,2048):
            raw = head.data[start:start+2048].view(torch.uint8).reshape(-1,1024,2)
            self.index[start:start+2048].copy_((raw[:,:,0] >> 4) | (raw[:,:,1] & 0xf0))
        self.bounds = library.qwen4_w8_head_bounds
        self.bounds.argtypes = [c.c_void_p]*7 + [c.c_size_t,c.c_char_p,c.c_size_t]
        self.bounds.restype = c.c_int
        self.exact = library.qwen4_w8_head_exact
        self.exact.argtypes = [c.c_void_p]*8 + [c.c_size_t,c.c_int,c.c_char_p,c.c_size_t]
        self.exact.restype = c.c_int
        self.bind_pair(library)

    def bind_pair(self, library):
        self.bounds_pair = getattr(library, "qwen4_w8_head_bounds_pair", None)
        self.refine_pair = getattr(library, "qwen4_w8_head_refine_pair", None)
        if self.bounds_pair is None or self.refine_pair is None:
            self.bounds_pair = self.refine_pair = None
            return
        for kernel, pointers in ((self.bounds_pair,7),(self.refine_pair,8)):
            kernel.argtypes = [c.c_void_p]*pointers + [c.c_size_t,c.c_char_p,c.c_size_t]
            kernel.restype = c.c_int

    def pair_winners(self, x):
        if x.shape != (2,2048) or x.dtype != torch.bfloat16:
            raise ValueError("expected two BF16 vocabulary projections")
        x = x.contiguous()
        l1 = x.new_empty((2,64),dtype=torch.float32)
        estimates = x.new_empty((2,self.tiles),dtype=torch.float32)
        upper = torch.empty_like(estimates)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        error = c.create_string_buffer(256)
        args = (self.index,self.head.scales,x,l1,estimates,upper)
        if self.bounds_pair(queue,*(t.data_ptr() for t in args),self.tiles,error,len(error)):
            raise RuntimeError(error.value.decode())
        seeds = estimates.argmax(dim=-1)
        threshold = estimates.new_empty(2)
        winners = x.new_empty((2,self.tiles),dtype=torch.int64)
        args = (self.head.data,self.head.scales,x,seeds,threshold,upper,winners)
        if self.refine_pair(queue,*(t.data_ptr() for t in args),self.tiles,error,len(error)):
            raise RuntimeError(error.value.decode())
        return 0x7fffffff - (winners.amax(dim=-1) & 0x7fffffff)

    def scores(self, x, *, full=False):
        if x.shape != (1,2048) or x.dtype != torch.bfloat16:
            raise ValueError("expected a single BF16 vocabulary projection")
        x = x.contiguous()
        l1 = x.new_empty(64,dtype=torch.float32)
        estimates = x.new_empty(self.tiles,dtype=torch.float32)
        upper = estimates.new_empty(self.tiles)
        queue = torch.xpu.current_stream(x.device).sycl_queue
        error = c.create_string_buffer(256)
        args = (self.index,self.head.scales,x,l1,estimates,upper)
        if self.bounds(queue,*(t.data_ptr() for t in args),self.tiles,error,len(error)):
            raise RuntimeError(error.value.decode())
        seed = estimates.argmax()
        def refine(threshold, output, mode):
            args = (self.head.data,self.head.scales,x,seed)
            if self.exact(queue,*(t.data_ptr() for t in args),threshold,upper.data_ptr(),
                          output.data_ptr(),self.tiles,mode,error,len(error)):
                raise RuntimeError(error.value.decode())
        threshold = upper.new_empty(())
        refine(None,threshold,1)
        if full:
            logits = upper.new_empty(self.head.out_features)
            refine(threshold.data_ptr(),logits,0)
            return logits, upper, threshold
        winners = x.new_empty(self.tiles,dtype=torch.int64)
        refine(threshold.data_ptr(),winners,2)
        return winners.amax(), upper, threshold

    def __call__(self, x):
        winner, _, _ = self.scores(x)
        return winner, x

    def resolve(self, result):
        return 0x7fffffff-(int(result[0]) & 0x7fffffff)

    def inspect(self, x):
        logits, upper, threshold = self.scores(x,full=True)
        reference = self.head(x).flatten()
        keep = ~(upper < threshold)
        by_tile = reference.reshape(-1,16)
        check = dict(tiles=self.tiles, kept=int(keep.sum()), threshold=float(threshold),
                     bound_violations=int((by_tile.amax(1)>upper).sum()),
                     kept_score_differences=int((logits.reshape(-1,16)[keep]!=by_tile[keep]).sum()),
                     same_id=self.resolve(self(x))==int(logits.argmax())==int(reference.argmax()))
        if check["bound_violations"] or check["kept_score_differences"] or not check["same_id"]:
            raise ValueError(f"W8 head screening mismatch {check}")
        return check
