<div align="center">

# KiloArc

**Run Qwen4-35B-A3B on a single Intel Arc Pro B70, at about 140 tokens/s.**

[![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#requirements)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B-615CED)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![PyTorch](https://img.shields.io/badge/torch-2.15.0%2Bxpu-EE4C2C?logo=pytorch&logoColor=white)](https://download.pytorch.org/whl/xpu)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

</div>

---

KiloArc is a Linux inference engine for one model on one card. It runs the 35-billion-parameter Qwen4 mixture-of-experts model, with text, images and prompts of over 100K tokens, on a 32 GB Arc Pro B70, using its own GPU kernels.

| | KiloArc | llama.cpp (Vulkan), same weights |
|---|---:|---:|
| Generation speed | **137–140 tokens/s** | 55 tokens/s |
| Reading a 512-token prompt | **0.19 s** | 0.48 s |

It comes with an **OpenAI-compatible server** (chat, completions and responses, streaming, tool calling, JSON output, thinking mode), several users at once, multi-turn sessions, image input and optional multi-token prediction (`--mtp`, about 20% faster generation).

## Requirements

- Linux with an **Intel Arc Pro B70** (32 GB) and its `xe` driver
- **64 GB of RAM** recommended (32 GB minimum)
- About **50 GB of disk** for the model
- **Python 3.13** and the **Intel oneAPI** compiler (`icpx`)

## Quick start

```bash
# 1. Get the code and install the Python packages
git clone https://github.com/igerry/kiloarc.git && cd kiloarc
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
.venv/bin/pip install -r requirements.txt

# 2. Build the GPU kernels (about 1.5 minutes)
. /opt/intel/oneapi/setvars.sh
make

# 3. Download the model (43 GB)
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir models/qwen4

# 4. Check that everything works (about 30 seconds)
scripts/smoke.sh models/qwen4
```

Step 4 should end with `PASS: 65 tokens match the reference`.

**Chat in the terminal**

```bash
./kiloarc models/qwen4 --interactive
```

**Start the HTTP server**

```bash
./kiloarc models/qwen4 --serve 127.0.0.1:8080
```

Any OpenAI client works. The model name is `Qwen4-35B-A3B`:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "Hello!"}],
)
print(reply.choices[0].message.content)
```

<details>
<summary><b>More options</b></summary>

- `--context 131072`: the longest request in tokens, prompt plus answer (default 2,048). The startup log prints how many tokens fit in your GPU's memory, about 160,000 on a B70.
- `--kv-cache-dtype fp8` or `nvfp4`: keep the attention cache in 8 or 4 bits instead of 16 (the names follow vLLM; Qwen4 was trained for NVFP4). Up to about 290,000 (fp8) or 500,000 (nvfp4) tokens then fit on a B70, and generation speed stays about the same. Answers change slightly: on thirty 1,024-token documents the average loss rises by 0.4% (fp8) and 0.6% (nvfp4).
- `--max-num-seqs 4`: how many HTTP requests run at once (default 8). Later requests wait in a queue. Each running request needs its own context memory.
- `--api-key KEY`: require `Authorization: Bearer KEY` on every request.
- `--reasoning-effort high`: think before answering by default. Requests can also set `reasoning_effort`; the thinking text is returned as `reasoning_content`.
- `--mtp`: faster greedy text generation. The output can differ slightly from a run without it.
- `--preset fidelity`: closer to the original model, slower generation.
- `--temperature 0.7 --seed 1`: sampling instead of greedy decoding.
- `--image photo.jpg`: ask about an image (with `--chat --text '...'`).
- `./kiloarc --help` lists everything.

The server implements `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/models`, including streaming, `n`, `stop`, `seed`, `logprobs`, `logit_bias`, presence and frequency penalties, tools and `tool_choice`, `response_format` with JSON schemas, images as URLs or data URIs, and `previous_response_id`. Unsupported parameters return an OpenAI-style error. A `session_id` field keeps a chat's cache between requests.

</details>

## Limits

- Supports one GPU and one model: the [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) checkpoint.
- Tested only on the Arc Pro B70.
- Long prompts take time to read: about 60 s for 128K tokens. Generation slows from about 137 tokens/s on short prompts to about 84 at 128K.
- No embeddings, audio or image generation endpoints.
- The first request after the server starts, and the first request with a prompt length it has not seen before, take up to about 0.4 s longer.

## License

MIT. The model weights have their own license. KiloArc is an independent project, not affiliated with Intel or the Qwen team.
