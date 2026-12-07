"""Teacher-forced CPU FP32 reference and dense-weight ablations for the fixed 35B corpus."""
import argparse
from collections import Counter
from contextlib import ExitStack
from functools import cache
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import torch
import transformers

from qwen4_prefix_logits import FP32DenseLoader
from qwen4_slice import Checkpoint, PackedExperts, PREFIX, load_backbone


FAMILIES = ('delta', 'hc', 'qsa', 'shared', 'router', 'head')
EXPECTED = dict(delta=150, hc=160, qsa=40, shared=120, router=40, head=1)


def family(name):
    if name == 'lm_head.weight':
        return 'head'
    if name.endswith(('.input_mix_weight_up.weight', '.input_mix_weight_down.weight')):
        return 'hc'
    if name.endswith('.mlp.gate.weight'):
        return 'router'
    parent = name.rsplit('.', 2)[0]
    for suffix, group in [('.linear_attn', 'delta'), ('.self_attn', 'qsa'), ('.mlp.shared_expert', 'shared')]:
        if parent.endswith(suffix) and (name.endswith('_proj.weight') or name.rsplit('.', 2)[1].startswith('in_proj_')):
            return group


class ResidentExperts(PackedExperts):
    # One process reuses the exact FP32 expansion across all sequences and formats.
    @cache
    def matrix(self, expert, proj):
        return super().matrix(expert, proj)


def derive_row(ref, scores, offset):
    r, v = ref.double(), scores.double()
    p, q = r.log_softmax(-1), v.log_softmax(-1)
    kl = (p.exp() * (p-q)).sum(-1)
    best = r.topk(2).values
    ulp = torch.exp2((torch.frexp(best[:, 0].abs()).exponent - 8).clamp_min(-133).double())
    clear = best[:, 0] - best[:, 1] > 2 * ulp
    match = r.argmax(-1) == v.argmax(-1)
    diff = (r-v).abs().flatten()
    index = int(diff.argmax())
    pos, vocab_id = divmod(index, r.size(-1))
    return dict(n=len(ref), kl_sum=float(kl.sum()), matches=int(match.sum()), clear=int(clear.sum()),
                clear_matches=int((clear & match).sum()), max_abs=float(diff[index]), pos=offset+pos, vocab_id=vocab_id)


def aggregate(rows):
    total = {key:sum(row[key] for row in rows) for key in ('n','kl_sum','matches','clear','clear_matches')}
    worst = max(rows, key=lambda r:r['max_abs'])
    return dict(**total, mean_kl=total['kl_sum']/total['n'], top1=total['matches']/total['n'],
                clear_top1=total['clear_matches']/total['clear'] if total['clear'] else None,
                **{k:worst[k] for k in ('max_abs','pos','vocab_id','sequence')})


def dump(path, data):
    with tempfile.NamedTemporaryFile('w', dir=path.parent, delete=False) as tmp:
        json.dump(data, tmp, indent=2, allow_nan=False)
        tmp.write('\n')
    Path(tmp.name).replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.inference_mode()
def run(args, stack):
    torch.set_num_threads(args.threads)
    torch.set_float32_matmul_precision('highest')
    src = Checkpoint(args.checkpoint, stack)
    seqs = json.loads(args.fixture.read_text())['sequences']
    if len(seqs) != 9 or sum(len(s['ids'])-1 for s in seqs) != 2273:
        raise ValueError('expected nine fixed sequences with 2273 prediction positions')
    variants = {f:{f} for f in FAMILIES}
    variants.update(reference=set(), all=set(FAMILIES))
    dst = args.output
    dst.mkdir(exist_ok=True, parents=True)
    files = [Path(__file__).with_name(n) for n in ('qwen4_corpus_fp32.py','qwen4_prefix_logits.py','qwen4_dense_w8.py','qwen4_slice.py')]
    names = sorted(k for k in src.index if (k.startswith(PREFIX+"layers.") or k=="lm_head.weight") and family(k))
    actual = Counter(family(k) for k in names)
    if actual != EXPECTED:
        raise ValueError(f'wrong matrix inventory: {actual}')
    def stamp(path):
        st = path.stat()
        return (st.st_size, st.st_mtime_ns)
    key = dict(fixture=sha(args.fixture),index=sha(src.root/'model.safetensors.index.json'), config=sha(src.root/'config.json'),
               root=str(src.root.resolve()),cache=str(args.cache.resolve()),threads=args.threads,torch=str(torch.__version__),
               transformers=transformers.__version__,checkpoint_files={n:stamp(src.root/n) for n in sorted(set(src.index.values()))},
               cache_fingerprint=hashlib.sha256(repr([(k,stamp(args.cache/(k+'.g32.safetensors'))) for k in names]).encode()).hexdigest(),
               implementation={p.name:sha(p) for p in files},direction='KL(original BF16 dense || candidate), CPU FP32',
               positions='zero-based input index predicting the next fixture token',vocab=248320)
    manifest = dst/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text()) != json.loads(json.dumps(key)):
        raise ValueError('reference provenance changed; use a fresh output directory')
    dump(manifest,key)
    loader = FP32DenseLoader(src,'cpu',None,args.cache,'hc-both-head',hc_g32=True,delta_g32=True,delta_scope='all',
                             qsa_g32=True, shared_g32=True, router_g32=True, up_head_g32=True)
    model = load_backbone(src,40,'cpu',torch.float32,ResidentExperts)
    original_head = src.tensor('lm_head.weight').float()
    owners = {k:model.get_submodule(k.removeprefix(PREFIX).removesuffix('.weight')) for k in names if family(k)!='head'}
    originals = {k:m.weight for k,m in owners.items()}
    @cache
    def w8(k):
        return loader(k).weight
    for label in ['reference', *FAMILIES, 'all', 'mixed']:
        if label == 'mixed':
            sensitive = max(FAMILIES, key=lambda f: json.loads((dst/(f+'.json')).read_text())['total']['mean_kl'])
            variants[label] = set(FAMILIES)-{sensitive}
        selected = variants[label]
        if (dst/(label+'.json')).exists():
            continue
        print('starting',label, sorted(selected),flush=True)
        for k,m in owners.items():
            m.weight = w8(k) if family(k) in selected else originals[k]
        head = w8('lm_head.weight') if 'head' in selected else original_head
        rows = []
        for seq in seqs:
            name,ids = seq['name'],seq['ids'][:-1]
            path = dst/(name+'.npy')
            partial = dst/(label+'-'+name+'.json')
            if partial.exists() and (label!='reference' or path.exists()):
                rows.append(json.loads(partial.read_text()))
                continue
            hidden = model(input_ids=torch.tensor([ids]),use_cache=True).last_hidden_state[0]
            if label=='reference':
                tmp = path.with_suffix('.tmp.npy')
                logits = np.lib.format.open_memmap(tmp,'w+',dtype=np.float32,shape=(len(ids),248320))
            else:
                logits = np.load(path,mmap_mode='r')
            chunks = []
            for i in range(0,len(ids),8):
                scores = torch.nn.functional.linear(hidden[i:i+8],head)
                if not torch.isfinite(scores).all():
                    raise ValueError(f'nonfinite logits at {name}:{i}')
                if label=='reference':
                    logits[i:i+len(scores)] = scores.numpy()
                else:
                    row = derive_row(torch.from_numpy(logits[i:i+len(scores)].copy()),scores,i)
                    chunks.append(dict(sequence=name,**row))
            if label=='reference':
                logits.flush()
                del logits
                tmp.replace(path)
                row = dict(sequence=name,n=len(ids))
            else:
                row = aggregate(chunks)
            dump(partial,row)
            rows.append(row)
            print(label,name,len(ids),flush=True)
        total = aggregate(rows) if selected else dict(n=sum(r['n'] for r in rows))
        dump(dst/(label+'.json'),dict(w8_families=sorted(selected),w8_matrices=sum(EXPECTED[f] for f in selected),
                                      total=total,sequences=rows))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ('checkpoint','cache','fixture','output'):
        p.add_argument(arg,type=Path)
    p.add_argument('--threads',type=int,default=8)
    with ExitStack() as stack:
        run(p.parse_args(),stack)
