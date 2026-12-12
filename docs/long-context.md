# Long context

**English** · [简体中文](long-context.zh-CN.md)

The longest request is set with `--context` (prompt plus answer, default 2,048 tokens). There is no fixed upper limit: it depends on the GPU memory left after the weights are loaded. At startup KiloArc prints what fits:

```
KiloArc context: 131,072 tokens per request (--context); this GPU fits about 188,416 tokens for a single request
```

On a B70 with the default attention cache that is about 187,000 tokens for one request. The number is nearly the same whatever `--context` you started with (it can move by a few thousand tokens), and KiloArc warns when `--context` is larger.

On a server, a request longer than 2,048 tokens reserves attention cache for the whole `--context`, so set `--context` no larger than you need. The startup log says how many such requests fit at once. A long request that does not fit beside the running ones waits until memory is free. A request too long to fit even alone still runs, with a warning: the driver then moves part of it to system memory, which is slow.

## Speed

Measured on a B70 with the official FP8 weights, Qwen/Qwen4-35B-A3B-FP8:

| | Short prompt | 128K-token prompt |
|---|---:|---:|
| Prefill | 3,679 token/s (512 tokens) | about 4,500 token/s (about 29 s) |
| Generation | about 141 token/s | about 120 token/s |

The server does not prefill a conversation again on every turn: when a request begins with the same tokens as an earlier one, only the rest is computed (see [HTTP API](http-api.md#prefix-reuse)). The next turn of a 127,000-token conversation gets its first token after 1.2 s instead of 33 s. On the command line, `--interactive` does the same for a chat.

## Smaller attention cache

`--kv-cache-dtype` chooses how the attention cache is stored. The names follow vLLM.

| Value | Storage | Longest single request on a B70 | With `--mtp` | Effect |
|---|---|---:|---:|---|
| `auto`, `bfloat16` | 16 bits | about 187,000 tokens | about 145,000 | reference |
| `fp8` | 8 bits, one scale per vector | about 318,000 tokens | about 239,000 | average loss +0.4% |
| `nvfp4` | 4 bits, one 8-bit scale per 16 values (Qwen4 was trained for this format) | about 509,000 tokens | about 360,000 | average loss +0.6% |

The lengths are what a server prints at startup; each was checked with one request of 98% of that length. MTP keeps a draft cache and verification buffers for the whole context, which is why less fits with it. The loss figures are on thirty 1,024-token documents. Generation speed stays about the same; prefill of a 128K-token prompt takes 12% (fp8) or 16% (nvfp4) longer.
