# Command line

**English** · [简体中文](usage.zh-CN.md)

```
kiloarc WEIGHTS [KERNEL_LIBRARY] [options]
```

`WEIGHTS` is a Hugging Face name such as `Qwen/Qwen4-35B-A3B-FP8` (downloaded on first use) or a local folder. `KERNEL_LIBRARY` is only needed to test a library you built yourself. `kiloarc --help` lists every option.

## Modes

| Command | What it does |
|---|---|
| `kiloarc W --interactive` | Chat in the terminal. Each turn keeps the conversation's cache, so later turns do not read the earlier ones again. Ctrl-D or Ctrl-C ends it. |
| `kiloarc W --chat --text "..."` | One question with the chat template; prints the answer. |
| `kiloarc W --text "..."` | Plain text continuation, without the chat template. |
| `kiloarc W --serve 127.0.0.1:8080` | OpenAI-compatible HTTP server; see [HTTP API](http-api.md). |

With `--text`, `--stream` prints the answer as it is generated and `--json` prints one JSON record with the text, token IDs and timing instead.

## Generation

| Option | Default | |
|---|---|---|
| `--tokens N` | 128 | Most tokens to generate (alias `--max-new-tokens`). |
| `--temperature T` | 0 | Zero is greedy decoding; above zero samples. With `--serve`, these four options set the defaults for requests; without them, requests use the weights' `generation_config.json`. |
| `--top-k K`, `--top-p P` | 0 (all), 1.0 | Sampling filters. |
| `--seed S` | none | The same seed gives the same sampled text. |
| `--stop TEXT` | none | Stop before this text; repeat for several. |
| `--ignore-eos` | off | Keep generating past the end-of-answer token. |
| `--image FILE` | none | Include an image in the first message (repeatable); use with `--chat` or `--interactive`. |
| `--mtp [N]` | off | Multi-token prediction: `N` (1 to 3, default 3) tokens are guessed per step and checked together. The output is the same as without it, for greedy requests and for sampled requests with the same seed, with or without images. More guesses pay off on predictable text: code generates at 190 token/s with 1, 218 with 2 and 247 with 3, against 141 without MTP; English prose at 178, 197 and 205; Chinese prose, where the guesses often miss, at 156, 156 and 144, against 140. Long prompts gain less: with 3, after a 4,096-token prompt code is 73% faster and English prose 35%; after 16,384 tokens 15% and 27%; summing up a 128K-token document 19%. After a long prompt, text where the guesses keep missing is no faster and can be slightly slower. While several requests decode together MTP pauses, and it continues when a request is alone again, also for a request that started while others were running. |

The command line does not think before answering. For thinking, use the server with `reasoning_effort` (see [HTTP API](http-api.md)).

## Memory and context

| Option | Default | |
|---|---|---|
| `--context N` | 2,048 | Longest request in tokens, prompt plus answer. The startup log prints how many tokens fit in GPU memory: about 187,000 on a B70, less with `--mtp` (see [Long context](long-context.md)). |
| `--kv-cache-dtype D` | `auto` (BF16) | `fp8` or `nvfp4` store the attention cache in 8 or 4 bits; see [Long context](long-context.md). |
| `--dense-w8-dir DIR` | `~/.cache/kiloarc/dense-w8a16-g128` | Where the 8-bit dense layers are written on the first run and reused. |

## Server

| Option | Default | |
|---|---|---|
| `--serve [HOST:PORT]` | | Listen for HTTP requests. Use `127.0.0.1` to accept local connections only. |
| `--max-num-seqs N` | 4 | Requests processed at once; later ones wait in a queue. A long request that does not fit in GPU memory beside the running ones also waits. |
| `--api-key KEY` | none | Require `Authorization: Bearer KEY`. |
| `--served-model-name NAME` | `Qwen4-35B-A3B` | The model ID clients must send. |
| `--reasoning-effort E` | `off` | Thinking for chat requests that do not set `reasoning_effort`: `off`, `low`, `high` or `xhigh`. |
| `--no-batch-decode` | batching on | Run concurrent requests one decode step at a time instead of together. Batching never changes a request's output. |
| `--no-warmup` | warm-up on | Start listening without warming up the inference paths; the first requests are then slower. |
