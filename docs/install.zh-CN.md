# 安装与排错

[English](install.md) · **简体中文**

## 需要什么

- Linux，一张 Intel Arc Pro B70（Intel 原厂或友商版均可），内核驱动为 `xe`
- 内存建议 64 GB，最少 32 GB
- 磁盘：默认权重约 60 GB，其他权重 46–67 GB、官方 BF16 版 121 GB（见[支持的权重](../README.zh-CN.md#支持的权重)），另有 2.3 GB 转换后的权重存在 KiloArc 的缓存目录
- Python 3.13

不需要 oneAPI，也不需要编译器：安装包里带有为 B70 编译好的 GPU 内核，它所需的运行库随 PyTorch 一起安装。

## 安装

```bash
python3 -m venv kiloarc-env && . kiloarc-env/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
pip install kiloarc
pip uninstall -y triton
pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu
kiloarc-check Qwen/Qwen4-35B-A3B-FP8
```

一定要**先**从 XPU 索引装 PyTorch，否则 `pip install kiloarc` 会从 PyPI 装上 CUDA 版的 PyTorch，用不了 B70。

`pip install kiloarc` 后面两行用来修复 Triton。KiloArc 用 `xgrammar` 约束 JSON 输出，而 `xgrammar` 要求装 `triton` 这个包，pip 于是装上 CUDA 版，它的文件会覆盖 Intel 显卡版 PyTorch 用的 `triton-xpu`。KiloArc 本身不用 Triton，但同一环境里的其他代码会出错，比如 `torch.compile`。修复后 `pip check` 会提示 xgrammar 需要的 triton 没有安装，这是正常的。以后凡是又装上 `triton` 的操作（比如升级 kiloarc），都要再运行这两行。

`kiloarc-check` 跑一个固定的 65 token 请求，把输出和同一份权重的参考输出比对。结果是 `PASS` 加生成速度；或 `FAIL` 加第一个不同的 token 位置；或者在没有这份权重的参考输出时给出 `NOTE`。

## 文件放在哪里

| 内容 | 位置 | 大小 |
|---|---|---|
| 按 Hugging Face 名称下载的权重 | Hugging Face 缓存 `~/.cache/huggingface`（用 `HF_HOME` 改） | 46–67 GB |
| 转成 8 位的稠密层，第一次运行时生成，之后复用 | `~/.cache/kiloarc/dense-w8a16-g128`（用 `XDG_CACHE_HOME` 改，或用 `--dense-w8-dir` 指定） | 2.3 GB |

想把权重放到别处，先下载一次，再传目录代替名称：

```bash
hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir /data/Qwen4-35B-A3B-FP8
kiloarc /data/Qwen4-35B-A3B-FP8 --interactive
```

传目录时原样使用，不会访问 Hugging Face。传名称但没有网络时，设 `HF_HUB_OFFLINE=1` 使用缓存里的副本。

## 排错

**`torch.xpu.is_available()` 是 `False`。** 按顺序检查：

```bash
python -c "import torch; print(torch.__version__, torch.xpu.is_available())"   # 版本号里要有 +xpu
ls -l /dev/dri/                     # 要有 renderD* 设备
id                                  # 当前用户要在 renderD* 所属的组里（通常是 render）
```

版本号里没有 `+xpu`，说明装的是 CUDA 版或 CPU 版：运行 `pip install --force-reinstall torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu`。没有 `renderD*` 设备，说明 `xe` 驱动没有接管这张卡。

**`import triton` 报 `cannot import name 'intel'`。** CUDA 版的 Triton 替换了 Intel 显卡版。运行[安装](#安装)里关于 Triton 的两行。

**`... is neither a local directory nor a Hugging Face model`。** 名称拼错了，或者路径不存在。名称的格式是 `owner/model`。

**目录不是 Qwen4-35B-A3B。** KiloArc 只能运行 README 里列出的权重，其他模型会在加载时报错。

**第一次启动慢。** 要下载权重，并写入 2.3 GB 转换后的稠密层。之后每次加载约 11–17 秒，视权重而定。

**`--context` 超过显存能放下的长度。** 启动日志会打印能放下多少 token，例如：

```
KiloArc context: 131,072 tokens per request (--context); this GPU fits about 162,816 tokens for a single request
```

设得更大时 KiloArc 会警告，长请求可能失败。服务同时处理多个请求时，每个请求都要占一份；`--max-num-seqs` × `--context` 放不下时启动时会警告。请求显存不够时返回 HTTP 503，错误码 `out_of_device_memory`，服务继续运行。

**友商的卡。** 与 Intel 原厂卡是同一颗 GPU（设备 ID 0xE223）、同样的显存，同一个安装包就能运行，但还没有实测。各家的功耗上限不同（160–310 W），速度可能有差别。
