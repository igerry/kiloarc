# Building and testing

**English** · [简体中文](development.zh-CN.md)

## Build from source

Needs the Intel oneAPI DPC++ compiler (`icpx`) in addition to the [requirements](install.md#what-you-need).

```bash
git clone https://github.com/igerry/kiloarc.git && cd kiloarc
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
.venv/bin/pip install -r requirements.txt
.venv/bin/pip uninstall -y triton
.venv/bin/pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu
. /opt/intel/oneapi/setvars.sh
make                                    # build/b70/libkiloarc.so, about 1.5 minutes
scripts/smoke.sh Qwen/Qwen4-35B-A3B-FP8
```

In the source tree, `./kiloarc` takes the same options as the installed `kiloarc` command. It uses `.venv/bin/python`, or the Python named by `KILOARC_PYTHON`. The converted 8-bit dense layers go to `build/b70/dense-w8a16-g128`.

| Make target | Builds |
|---|---|
| `make`, `make kiloarc-b70` | `build/b70/libkiloarc.so`, compiled ahead of time for the B70; the official build |
| `make kiloarc-jit` | `build/libkiloarc.so`, compiled for the GPU when first used; the first request takes about 0.85 s longer |

`scripts/build_wheel.sh [PYTHON]` builds the library and a wheel containing it in `dist/` (the Python needs the `build` package).

## Source layout

| Path | |
|---|---|
| `python/` | The engine: model, checkpoint formats, scheduling, the OpenAI API (`qwen4_openai.py`, `qwen4_http.py`), the command line (`qwen4_w4_decode.py`, `cli.py`) |
| `gpu/xe2/` | SYCL kernels for the B70: routed experts in each weight format, dense 8-bit layers, attention and its cache, recurrent layers |
| `gpu/host/` | Host-side C++: n-gram table gathers and input staging |
| `tests/` | The test suite and `smoke-speed.json`, the reference outputs |
| `scripts/` | `smoke.sh` and `build_wheel.sh` |

## Tests

```bash
.venv/bin/pip install pytest openai
.venv/bin/python -m pytest                                          # everything this machine can run
.venv/bin/python -m pytest tests/unit                               # CPU only
KILOARC_MODEL=Qwen/Qwen4-35B-A3B-FP8 .venv/bin/python -m pytest tests/model
```

| Tier | Needs | Covers |
|---|---|---|
| `tests/unit` | CPU only; runs in CI | API request validation, output parsing (reasoning, tool calls, stop strings), logit controls, weight-format detection and decoding, the load-time 4-bit conversion, n-gram table reads, `kiloarc-check` |
| `tests/gpu` | the kernel library and a B70 | Expert kernels for every weight format (bit for bit against their 4-bit equivalent, and against an FP64 reference), the 4-bit conversion kernel, n-gram gathers, the 8- and 4-bit attention cache, the attention group selector, decode attention (the same output for every cache size, dense or sparse layout) |
| `tests/model` | a B70 and weights in `KILOARC_MODEL` | The reference output, every API endpoint and parameter through the official OpenAI SDK, batching that never changes output, the request queue, session reuse |

Tests that cannot run on the machine are skipped, not failed. `KILOARC_LIBRARY` selects another kernel library. On a B70 the GPU tests take about 6 minutes; the model tests start one server for the session (32K context) and take about 2 minutes once the weights are downloaded.

## Rules for changes

- **Output does not change by accident.** `scripts/smoke.sh` must pass after any change to `python/` or `gpu/`. A change that is meant to keep the arithmetic the same must keep the 65 reference tokens; a change that alters them on purpose updates `tests/smoke-speed.json` and says why.
- **Batching and other speed features never change a request's result.** Greedy and fixed-seed requests must give the same tokens alone and batched.
- **Numbers come from measurements.** Speeds are in token/s, measured after a warm-up as the median of several complete requests.
