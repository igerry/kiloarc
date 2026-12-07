"""Parallel, request-local expansion of the model's mapped FP8 PLE rows."""
import ctypes as c
from concurrent.futures import ThreadPoolExecutor
import resource
import time

import torch

from qwen4_slice import Rows


class PromptRows(Rows):
    def __init__(self, old, library, pool):
        super().__init__(old.src, old.base, old.parts, old.dtype)
        self.pool = pool
        self.tables = {i:self.src.tensor(self.name(i)) for i in range(self.parts)}
        self.width = self.tables[0].size(1)
        if self.scale.numel() != 1 or self.dtype != torch.bfloat16:
            raise ValueError('expected a scalar PLE scale and BF16 output')
        for i,t in self.tables.items():
            if (not t.is_contiguous() or t.dtype != torch.float8_e4m3fn or t.size(1) != self.width
                    or not 0 < t.size(0) <= self.height or (i < self.parts-1 and t.size(0) != self.height)):
                raise ValueError('unsupported FP8 shard layout')
        self.addresses = (c.c_void_p*self.parts)(*(t.data_ptr() for t in self.tables.values()))
        self.limit = sum(t.size(0) for t in self.tables.values())
        self.lut = (torch.arange(256,dtype=torch.uint8).view(torch.float8_e4m3fn).float()*self.scale).bfloat16()
        self.gather = library.qwen4_ple_rows
        self.gather.argtypes = [c.c_void_p]*4+[c.c_size_t]*4
        self.gather.restype = None

    def forward(self, ids):
        if ids.numel() < 64:
            return super().forward(ids)
        indices = ids.to(device='cpu',dtype=torch.long).contiguous().view(-1)
        if int(indices.min()) < 0 or int(indices.max()) >= self.limit:
            raise ValueError('PLE row outside mapped table')
        out = torch.empty((*ids.shape,self.width),dtype=self.dtype)
        args = (self.addresses,self.lut.data_ptr(),indices.data_ptr(),out.data_ptr())
        size = (len(indices)+3)//4
        work = [self.pool.submit(self.gather,*args,start,min(start+size,len(indices)),self.height,self.width)
                for start in range(0,len(indices),size)]
        for task in work:
            task.result()
        return out.to(ids.device)


def configure(model, library, parallel, profile, stack):
    samples = []
    pool = stack.enter_context(ThreadPoolExecutor(max_workers=4)) if parallel else None
    for layer in model.layers:
        if layer.ple is None:
            continue
        embedding = layer.ple.ple_embedding
        table = embedding.ngram_embedding
        if parallel:
            table = PromptRows(table,library,pool)
            embedding.ngram_embedding = table
        if profile:
            def before(module, args):
                module.ple_usage = resource.getrusage(resource.RUSAGE_SELF)
                module.ple_start = time.perf_counter()
            def after(module, args, output):
                ms = 1000*(time.perf_counter()-module.ple_start)
                usage = resource.getrusage(resource.RUSAGE_SELF)
                samples.append(dict(row_ids=args[0].numel(),ms=ms,
                                    minor_faults=usage.ru_minflt-module.ple_usage.ru_minflt,
                                    major_faults=usage.ru_majflt-module.ple_usage.ru_majflt))
            stack.callback(table.register_forward_pre_hook(before).remove)
            stack.callback(table.register_forward_hook(after).remove)
    return samples


def prefault_ple(shards, *, populate, check_residency=True, resident_only=False):
    """Measure file-cache residency and optionally install read PTEs for mapped FP8 rows."""
    import os

    import numpy as np

    libc = c.CDLL(None, use_errno=True)
    page = os.sysconf("SC_PAGE_SIZE")
    libc.mincore.argtypes = [c.c_void_p, c.c_size_t, c.c_void_p]
    libc.madvise.argtypes = [c.c_void_p, c.c_size_t, c.c_int]
    madv_populate_read = 22  # Linux requires 5.14 or newer.
    ranges = []
    for tensor in shards:
        if tensor.device.type != "cpu" or tensor.dtype != torch.float8_e4m3fn or not tensor.is_contiguous():
            raise ValueError("expected contiguous CPU-mapped FP8 PLE shards")
        start = tensor.data_ptr() // page * page
        end = tensor.data_ptr() + tensor.nbytes
        ranges.append((start, (end-start+page-1)//page))

    mapped_pages = sum(pages for _,pages in ranges)
    resident = None
    if check_residency or resident_only:
        resident = 0
        for addr, pages in ranges:
            vector = (c.c_uint8 * pages)()
            if libc.mincore(addr, pages*page, vector):
                code = c.get_errno()
                raise OSError(code, os.strerror(code))
            resident += int(np.count_nonzero(np.frombuffer(vector,dtype=np.uint8) & 1))
    if resident_only:
        populate = populate and resident == mapped_pages
    before = resource.getrusage(resource.RUSAGE_SELF)
    start = time.perf_counter()
    if populate:
        for addr, pages in ranges:
            if libc.madvise(addr, pages*page, madv_populate_read):
                code = c.get_errno()
                raise OSError(code, os.strerror(code))
    elapsed = time.perf_counter() - start
    after = resource.getrusage(resource.RUSAGE_SELF)
    return dict(populate=populate, page_size=page, mapped_pages=mapped_pages,
                resident_pages_before=resident,populate_s=elapsed,
                minor_faults=after.ru_minflt-before.ru_minflt,
                major_faults=after.ru_majflt-before.ru_majflt)



def prefetch_resident_ple(source, stack):
    """Populate the shared tensor mappings during checkpoint loading if their file pages are hot."""
    names = sorted(key for key in source.index
                   if ".ple.ple_embedding.ngram_embedding.shard_" in key and key.endswith(".weight"))
    if not names:
        return None, None
    shards = [source.tensor(name) for name in names]
    mappings = {tensor.data_ptr() for tensor in shards}
    def populate():
        started = time.perf_counter()
        try:
            record = prefault_ple(shards, populate=True, resident_only=True)
        except OSError as exc:
            record = dict(populate=False,reason=str(exc))
        record["background_s"] = time.perf_counter() - started
        return record
    executor = stack.enter_context(ThreadPoolExecutor(max_workers=1))
    return executor.submit(populate), mappings
