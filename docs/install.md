# Installation and troubleshooting

**English** · [简体中文](install.zh-CN.md)

## What you need

- Linux with an Intel Arc Pro B70 (Intel's own card or a partner card) and the `xe` kernel driver
- 64 GB of RAM recommended, 32 GB minimum
- Disk: about 60 GB for the default weights, 46–67 GB for the others and 121 GB for the official BF16 release (see [Supported weights](../README.md#supported-weights)), plus 2.3 GB of converted weights that KiloArc keeps in its cache
- Python 3.13

No oneAPI and no compiler are needed: the GPU kernels come compiled for the B70 inside the package, and the runtime libraries they need are installed with PyTorch.

## Install

```bash
python3 -m venv kiloarc-env && . kiloarc-env/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
pip install kiloarc
pip uninstall -y triton
pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu
kiloarc-check Qwen/Qwen4-35B-A3B-FP8
```

Install PyTorch from the XPU index **first**. Otherwise `pip install kiloarc` fetches the CUDA build of PyTorch from PyPI, which cannot use the B70.

The two lines after `pip install kiloarc` repair Triton. KiloArc uses `xgrammar` for JSON output, and `xgrammar` requires the package `triton`, so pip installs its CUDA build, whose files overwrite `triton-xpu`, the build that PyTorch for Intel GPUs uses. KiloArc itself does not use Triton, but other code in the same environment would fail, for example `torch.compile`. After the repair, `pip check` reports that xgrammar requires triton, which is not installed; that is expected. Repeat the two lines after anything that installs `triton` again, such as upgrading kiloarc.

`kiloarc-check` runs a fixed 65-token request and compares the output with the reference output of the same weights. It prints `PASS` and the generation speed, `FAIL` with the first differing token, or `NOTE` when it has no reference for the weights you gave it.

## Where files go

| What | Where | Size |
|---|---|---|
| Weights given by Hugging Face name | the Hugging Face cache, `~/.cache/huggingface` (`HF_HOME` moves it) | 46–67 GB |
| Dense layers converted to 8 bits, written on the first run and reused | `~/.cache/kiloarc/dense-w8a16-g128` (`XDG_CACHE_HOME` moves it; `--dense-w8-dir` sets it) | 2.3 GB |

To keep the weights somewhere else, download them once and pass the folder instead of the name:

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /data/Qwen4-35B-A3B-FP8
kiloarc /data/Qwen4-35B-A3B-FP8 --interactive
```

A folder is used as it is and never contacts Hugging Face. With a name and no network, set `HF_HUB_OFFLINE=1` to use the cached copy.

## Troubleshooting

**`torch.xpu.is_available()` is `False`.** Check in this order:

```bash
python -c "import torch; print(torch.__version__, torch.xpu.is_available())"   # needs +xpu in the version
ls -l /dev/dri/                     # a renderD* device must exist
id                                  # your user must be in the group that owns renderD* (usually render)
```

A version without `+xpu` means the CUDA or CPU build is installed: run `pip install --force-reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu`. A missing `renderD*` device means the `xe` driver is not loaded for the card.

**`import triton` fails with `cannot import name 'intel'`.** The CUDA build of Triton replaced the one for Intel GPUs. Run the two Triton lines of [Install](#install).

**`... is neither a local directory nor a Hugging Face model`.** The name is misspelt, or the path does not exist. Names have the form `owner/model`.

**Not a Qwen4-35B-A3B folder.** KiloArc runs only the weights listed in the README. Other models fail while loading.

**The first run is slow to start.** It downloads the weights and writes the 2.3 GB of converted dense layers. Later starts take about 11–17 s to load, depending on the weights.

**`--context` larger than what fits.** The startup log prints how many tokens fit, for example:

```
KiloArc context: 131,072 tokens per request (--context); this GPU fits about 162,816 tokens for a single request
```

With a larger value KiloArc warns and long requests may fail. A server running several requests at once needs room for each of them; it warns at startup when `--max-num-seqs` × `--context` does not fit. A request that runs out of GPU memory gets an HTTP 503 with code `out_of_device_memory`; the server keeps running.

**Partner cards.** They have the same GPU (device ID 0xE223) and memory as Intel's card, so the same package runs on them, but they have not been tested. Their power limits differ (160–310 W), which can change the speed.
