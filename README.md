<div align="center">

# KiloArc

**A dedicated inference engine for Qwen models on the Intel Arc Pro B70. Qwen4-35B-A3B runs at about 140 token/s.**

[![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#requirements)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B-615CED)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![PyTorch](https://img.shields.io/badge/torch-2.15.0%2Bxpu-EE4C2C?logo=pytorch&logoColor=white)](https://download.pytorch.org/whl/xpu)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

**English** · [简体中文](README.zh-CN.md)

</div>

---

KiloArc is an inference engine built for one job: running Qwen models on the Intel Arc Pro B70, on Linux. Every GPU kernel is written for this card. It currently supports Qwen4-35B-A3B, the 35-billion-parameter mixture-of-experts model, with text, images and prompts of over 100K tokens in the B70's 32 GB. Support for more Qwen models is planned.

| | KiloArc | llama.cpp (Vulkan), same weights |
|---|---:|---:|
| Generation speed | **140–143 token/s** | 55 token/s |
| Prefill speed (512-token prompt) | **3,679 token/s** | 1,073 token/s |

It comes with an **OpenAI-compatible server** (chat, completions and responses, streaming, tool calling, JSON output, thinking mode), several users at once, chats that reuse their earlier turns, image input and optional multi-token prediction (`--mtp`, up to 1.7× faster generation of code, same output).

## Multi-token prediction (`--mtp`)

With `--mtp`, each step guesses a few tokens and checks them at once; the output is exactly the same as without it. Predictable text such as code gets much faster; text where the guesses often miss, such as Chinese prose, gains little.

| Generation speed, token/s | Off | `--mtp 1` | `--mtp 2` | `--mtp 3` (default) |
|---|---:|---:|---:|---:|
| Code | 140.6 | 189.6 | 217.3 | **245.4** |
| English prose | 140.4 | 177.5 | 196.5 | **204.1** |
| Chinese prose | 139.4 | 155.3 | 155.9 | **142.6** |

The longer the prompt, the smaller the gain: with `--mtp 3`, after 4,096 prompt tokens code goes from 129.1 to 221.6 token/s and English prose from 129.1 to 173.4; after 16,384, from 126.8 to 145.0 and from 126.7 to 160.3; summing up a 128K-token document, from 120.1 to 142.9. After a long prompt, text where the guesses keep missing is no faster with MTP and can be slightly slower. MTP pauses while several requests generate together and continues when a request is alone again. Measured with the official FP8 weights, 256 greedy tokens, median of the last four of five requests.

## Why it is faster

Both engines run the same weights and give the same answer on the reference test; the difference is how the work is done.

- **Written for one model and one card.** Every GPU kernel is shaped for this model's matrices and the B70's matrix units, and compiled ahead of time for the B70.
- **Close to the memory bandwidth.** Each generated token reads about 3.4 GB of weights. The kernels keep the card's memory busy, and the experts read 16-bit activations directly, with no extra conversion step.
- **One submission per token.** A generation step is about 670 small GPU kernels. They are recorded once as a GPU graph and replayed with a single submission, and related steps are fused into one kernel.
- **Batched prefill.** Prompt tokens that go to the same expert are computed together, with dedicated prefill kernels for the recurrent layers.

## Requirements

- Linux with an **Intel Arc Pro B70** (32 GB; Intel's own card or a partner card) and its `xe` driver
- **64 GB of RAM** recommended (32 GB minimum)
- About **65 GB of disk** for the default weights (about 50 GB for the 4-bit ones under [Supported weights](#supported-weights))
- **Python 3.13**

## Quick start

```bash
# 1. Install (about 2 minutes). Install PyTorch for Intel GPUs first,
#    or pip will fetch the CUDA build instead.
python3 -m venv kiloarc-env && . kiloarc-env/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
pip install kiloarc
# xgrammar pulls in the CUDA build of Triton, which overwrites PyTorch's own: put it back.
pip uninstall -y triton
pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu

# 2. Check that everything works. The first run downloads the weights (60 GB).
kiloarc-check Qwen/Qwen4-35B-A3B-FP8
```

Step 2 should end with `PASS: 65 tokens match the reference`. The GPU kernels come compiled for the B70 inside the package; no compiler is needed. The model goes to the Hugging Face cache (`~/.cache/huggingface`). To keep it elsewhere, run `hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir DIR` and pass `DIR` instead of the name.

**Chat in the terminal**

```bash
kiloarc Qwen/Qwen4-35B-A3B-FP8 --interactive
```

**Start the HTTP server**

```bash
kiloarc Qwen/Qwen4-35B-A3B-FP8 --serve 127.0.0.1:8080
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

- `--context 131072`: the longest request in tokens, prompt plus answer (default 2,048). The startup log prints how many tokens fit in your GPU's memory, about 187,000 on a B70.
- `--kv-cache-dtype fp8` or `nvfp4`: keep the attention cache in 8 or 4 bits instead of 16 (the names follow vLLM; Qwen4 was trained for NVFP4). Up to about 318,000 (fp8) or 509,000 (nvfp4) tokens then fit on a B70. Generation speed stays about the same; prefill of a 128K-token prompt takes 12% (fp8) or 16% (nvfp4) longer. Answers change slightly: on thirty 1,024-token documents the average loss rises by 0.4% (fp8) and 0.6% (nvfp4).
- `--max-num-seqs 2`: how many HTTP requests run at once (default 4). Later requests wait in a queue, and so does a long request that does not fit in GPU memory beside the running ones.
- `--api-key KEY`: require `Authorization: Bearer KEY` on every request.
- `--reasoning-effort high`: think before answering by default. Requests can also set `reasoning_effort`; the thinking text is returned as `reasoning_content`.
- `--mtp [N]`: faster generation with the same output as without it (greedy, or sampled with the same seed); `N` (1 to 3, default 3) tokens are guessed per step, which helps most on predictable text such as code. The gain is smaller after long prompts, and text where the guesses keep missing can be slightly slower. MTP uses GPU memory of its own, so the longest request is shorter with it: about 145,000 tokens on a B70 (239,000 with fp8, 360,000 with nvfp4).
- `--temperature 0.7 --seed 1`: sampling instead of greedy decoding.
- `--image photo.jpg`: ask about an image (with `--chat --text '...'`).
- `kiloarc --help` lists everything.

The server implements `/v1/chat/completions`, `/v1/completions`, `/v1/responses` and `/v1/models`, including streaming, `n`, `stop`, `seed`, `logprobs`, `logit_bias`, presence and frequency penalties, tools and `tool_choice`, `response_format` with JSON schemas, images as URLs or data URIs, and `previous_response_id`. Unsupported parameters return an OpenAI-style error. When a request begins with the same tokens as an earlier one, such as the next turn of a chat, the server reuses that part instead of computing it again, and `usage` reports it as `cached_tokens`.

</details>

## Supported weights

KiloArc reads the weight format from the files, so no option is needed: pass the Hugging Face name or a downloaded folder. The default is Qwen's official FP8 release. Its experts are converted to 4 bits while loading, which takes no longer than loading the 4-bit weights (about 11 s). On our two test sets the answers of all five are equally good, within measurement noise, except GPTQ: on a hundred short documents its average loss is 0.8% higher.

| Weights | Download | Generation, token/s | Longest request, tokens |
|---|---:|---:|---:|
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) (default) | 60 GB | 143.3 | 187,392 |
| [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) | 46 GB | 143.1 | 187,392 |
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 47 GB | 141.4 | 187,392 |
| [intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound) | 47 GB | 142.0 | 187,392 |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | 67 GB | 143.3 | 187,392 |

Qwen's official BF16 release, [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B), also runs: its experts are quantized to 4 bits dynamically while loading, the same way as the FP8 release. We do not recommend it: the download is 121 GB, twice the FP8 release, and the model that runs is the same kind of 4-bit model.

`kiloarc-check` knows the reference output of each of the weights in the table. The other figures in this README were measured with the official FP8 weights, Qwen/Qwen4-35B-A3B-FP8.

## Limits

- One GPU, and so far one model: Qwen4-35B-A3B, in the weights listed under [Supported weights](#supported-weights).
- Tested on Intel's own Arc Pro B70. Partner B70 cards have the same GPU (device ID 0xE223) and memory, so the same build runs on them, but they have not been tested; their power limits differ (160–310 W), which can change the speed.
- Long prompts take time to prefill: a 128K-token prompt is prefilled at about 4,500 token/s (about 29 s). Generation slows from about 141 token/s on short prompts to about 120 token/s at 128K.
- While the server prefills a long prompt, the other running requests stop generating until it is done, so a short request can wait as long as that prefill takes (about 29 s for a 128K-token prompt).
- No embeddings, audio or image generation endpoints.
- The first request after the server starts, and the first request with a prompt length it has not seen before, take up to about 0.4 s longer.

## Build from source

Needs the Intel oneAPI compiler (`icpx`) in addition to the requirements above.

```bash
git clone https://github.com/igerry/kiloarc.git && cd kiloarc
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
.venv/bin/pip install -r requirements.txt
.venv/bin/pip uninstall -y triton
.venv/bin/pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu
. /opt/intel/oneapi/setvars.sh
make                                    # about 1.5 minutes
scripts/smoke.sh Qwen/Qwen4-35B-A3B-FP8
```

In the source tree, `./kiloarc` takes the same options as `kiloarc`. Tests, make targets and the source layout are in [Building and testing](docs/development.md).

## Documentation

- [Installation and troubleshooting](docs/install.md)
- [Command line](docs/usage.md)
- [HTTP API](docs/http-api.md): endpoints, parameters, extensions, errors
- [Long context](docs/long-context.md): memory, speed, smaller attention cache
- [Building and testing](docs/development.md)

## License

MIT. The model weights have their own license. KiloArc is an independent project, not affiliated with Intel or the Qwen team.
