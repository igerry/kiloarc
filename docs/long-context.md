# Long context

**English** · [简体中文](long-context.zh-CN.md)

The longest request is set with `--context` (prompt plus answer, default 2,048 tokens). There is no fixed upper limit: it depends on the GPU memory left after the weights are loaded. At startup KiloArc prints what fits:

```
KiloArc context: 131,072 tokens per request (--context); this GPU fits about 162,816 tokens for a single request
```

On a B70 with the default attention cache that is about 160,000 tokens for one request. A server holds `--max-num-seqs` requests at once, and each may grow to `--context`, so lower one of the two when you raise the other. The server warns at startup when they do not fit together.

## Speed

Measured on a B70 with Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE:

| | Short prompt | 128K-token prompt |
|---|---:|---:|
| Reading the prompt | 2,663 token/s (512 tokens) | about 2,200 token/s (about 60 s) |
| Generation | about 137 token/s | about 84 token/s |

Within a chat, use `session_id` (HTTP) or `--interactive` (command line) so that each turn reads only its new tokens instead of the whole conversation again.

## Smaller attention cache

`--kv-cache-dtype` chooses how the attention cache is stored. The names follow vLLM.

| Value | Storage | Longest single request on a B70 | Effect |
|---|---|---:|---|
| `auto`, `bfloat16` | 16 bits | about 160,000 tokens | reference |
| `fp8` | 8 bits, one scale per vector | about 290,000 tokens | average loss +0.4% |
| `nvfp4` | 4 bits, one 8-bit scale per 16 values (Qwen4 was trained for this format) | about 500,000 tokens | average loss +0.6% |

The loss figures are on thirty 1,024-token documents. Generation speed stays about the same; reading a long prompt takes up to 9% longer.
