<div align="center">

# KiloArc（千弧）

**专为 Intel Arc Pro B70 打造的 Qwen 大模型推理引擎。Qwen4-35B-A3B 约 140 token/s。**

[![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#环境要求)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B-615CED)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![PyTorch](https://img.shields.io/badge/torch-2.15.0%2Bxpu-EE4C2C?logo=pytorch&logoColor=white)](https://download.pytorch.org/whl/xpu)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · **简体中文**

</div>

---

KiloArc 是专为 Intel Arc Pro B70 运行 Qwen 大模型而设计的专用推理引擎，运行在 Linux 上，所有 GPU 内核都针对这张卡编写。目前支持 Qwen4-35B-A3B（350 亿参数的混合专家模型），在 B70 的 32 GB 显存上支持文本、图片和超过 10 万 token 的提示词。今后计划支持更多 Qwen 系列模型。

| | KiloArc | llama.cpp（Vulkan），相同权重 |
|---|---:|---:|
| 生成速度 | **140–143 token/s** | 55 token/s |
| 预填充速度（512 token 的提示词） | **3,679 token/s** | 1,073 token/s |

自带 **OpenAI 兼容的服务**（对话、补全和 Responses 接口，流式输出、工具调用、JSON 输出、思考模式），支持多人同时使用、对话的前几轮不重复计算、图片输入，以及可选的多 token 预测（`--mtp`，生成代码最多快到 1.7 倍，输出不变）。

## 多 token 预测（`--mtp`）

开 `--mtp` 后每步先猜几个 token，再一次核对，输出和不开时完全相同。好猜的文本（比如代码）快得多；常猜不中的文本（比如中文文章）提升很小。

| 生成速度，token/s | 不开 | `--mtp 1` | `--mtp 2` | `--mtp 3`（默认） |
|---|---:|---:|---:|---:|
| 代码 | 140.6 | 189.6 | 217.3 | **245.4** |
| 英文文章 | 140.4 | 177.5 | 196.5 | **204.1** |
| 中文文章 | 139.4 | 155.3 | 155.9 | **142.6** |

提示词越长，收益越小：用 `--mtp 3`，4,096 token 时代码从 129.1 提到 221.6 token/s，英文文章从 129.1 提到 173.4；16,384 token 时分别从 126.8 提到 145.0、从 126.7 提到 160.3；总结一篇 12.8 万 token 的文档时从 120.1 提到 142.9。提示词很长、又总是猜不中的文本，开 MTP 不会更快，还可能略慢。几个请求一起生成时 MTP 暂停，只剩一个请求时接着用。测法：官方 FP8 权重，贪心生成 256 token，五次请求取后四次的中位数。

## 为什么更快

两边用的是同一份权重，在基准测试上输出也相同，差别在于计算的做法。

- **只为一个模型、一张卡写。** 每个 GPU 内核都按这个模型的矩阵形状和 B70 的矩阵单元来写，并且预先编译成 B70 的机器码。
- **贴近显存带宽。** 每生成一个 token 要读约 3.4 GB 权重。内核让显存一直处于繁忙状态；专家层直接读 16 位激活，不多做一次转换。
- **每个 token 只提交一次。** 一步生成约有 670 个小内核。它们被录成一张 GPU 图，每步只提交一次重放；相关的步骤合并成一个内核。
- **预填充成批计算。** 提示词里送往同一个专家的 token 放在一起算，循环层用专门的预填充内核。

## 环境要求

- Linux，一张 **Intel Arc Pro B70**（32 GB，Intel 原厂或友商版均可），驱动为 `xe`
- 内存建议 **64 GB**（最少 32 GB）
- 默认权重约占 **65 GB** 磁盘（[支持的权重](#支持的权重)里的 4 位权重约 50 GB）
- **Python 3.13**

## 快速开始

```bash
# 1. 安装（约 2 分钟）。先装 Intel 显卡版的 PyTorch，
#    否则 pip 会装成 CUDA 版。
python3 -m venv kiloarc-env && . kiloarc-env/bin/activate
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
pip install kiloarc
# xgrammar 会带进 CUDA 版的 Triton，覆盖 PyTorch 自己的那份：换回来。
pip uninstall -y triton
pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu

# 2. 检查是否一切正常。第一次运行会下载权重（60 GB）。
kiloarc-check Qwen/Qwen4-35B-A3B-FP8
```

第 2 步最后应输出 `PASS: 65 tokens match the reference`。安装包里已经带有为 B70 编译好的 GPU 内核，不需要编译器。权重下载到 Hugging Face 的缓存目录（`~/.cache/huggingface`）；想放到别处，可以先运行 `hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir DIR`，再把 `DIR` 传给命令代替模型名。

**在终端里对话**

```bash
kiloarc Qwen/Qwen4-35B-A3B-FP8 --interactive
```

**启动 HTTP 服务**

```bash
kiloarc Qwen/Qwen4-35B-A3B-FP8 --serve 127.0.0.1:8080
```

任何 OpenAI 客户端都能直接用，模型名是 `Qwen4-35B-A3B`：

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="none")
reply = client.chat.completions.create(
    model="Qwen4-35B-A3B",
    messages=[{"role": "user", "content": "你好！"}],
)
print(reply.choices[0].message.content)
```

<details>
<summary><b>更多选项</b></summary>

- `--context 131072`：单个请求最长多少 token（提示词加回答，默认 2,048）。启动日志会打印按你的显存最多能设到多少，B70 约 18.7 万。
- `--kv-cache-dtype fp8` 或 `nvfp4`：注意力缓存用 8 位或 4 位存，不用 16 位（名称与 vLLM 一致；Qwen4 训练时就针对 NVFP4 做过适配）。B70 上单个请求最长可到约 31.8 万（fp8）或 50.9 万（nvfp4）token。生成速度基本不变，12.8 万 token 提示词的预填充慢 12%（fp8）或 16%（nvfp4）。回答会有细微变化：在 30 篇 1,024 token 的文档上，平均损失分别升高 0.4%（fp8）和 0.6%（nvfp4）。
- `--max-num-seqs 2`：同时处理多少个 HTTP 请求（默认 4），其余的排队等待；长请求和进行中的请求一起放不进显存时，也会等待。
- `--api-key KEY`：每个请求都要带 `Authorization: Bearer KEY`。
- `--reasoning-effort high`：默认先思考再回答。请求里也可以设 `reasoning_effort`，思考内容放在 `reasoning_content` 里返回。
- `--mtp [N]`：生成更快，输出和不加时相同（贪心，或采样时用同一个种子）；每步猜 `N`（1 到 3，默认 3）个 token，代码这类好猜的文本受益最大。提示词很长时收益变小，总是猜不中的文本还可能略慢。MTP 自己也占显存，所以开了之后单个请求能到的长度变短：B70 上约 14.5 万 token（fp8 约 23.9 万，nvfp4 约 36 万）。
- `--temperature 0.7 --seed 1`：采样生成，而不是贪心。
- `--image photo.jpg`：针对一张图片提问（配合 `--chat --text '...'`）。
- `kiloarc --help` 列出全部选项。

服务实现了 `/v1/chat/completions`、`/v1/completions`、`/v1/responses` 和 `/v1/models`，包括流式输出、`n`、`stop`、`seed`、`logprobs`、`logit_bias`、重复惩罚、工具调用和 `tool_choice`、带 JSON schema 的 `response_format`、以链接或 data URI 传图片，以及 `previous_response_id`。不支持的参数会返回 OpenAI 格式的错误。新请求的开头和之前某个请求相同时（比如对话的下一轮），服务直接复用这一段，不再重算，并在 `usage` 里用 `cached_tokens` 报告。

</details>

## 支持的权重

权重格式从文件里识别，不用加参数，传 Hugging Face 名称或下载好的目录即可。默认用 Qwen 官方的 FP8 版；它的专家层在加载时转成 4 位，加载并不比 4 位权重慢（约 11 秒）。在我们的两组测试文本上，五份权重的回答质量差别都在测量误差以内；GPTQ 例外，在一百篇短文档上平均损失高 0.8%。

| 权重 | 下载大小 | 生成速度，token/s | 单个请求最长，tokens |
|---|---:|---:|---:|
| [Qwen/Qwen4-35B-A3B-FP8](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8)（默认） | 60 GB | 143.3 | 187,392 |
| [Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) | 46 GB | 143.1 | 187,392 |
| [RadixArk/Qwen4-35B-A3B-NVFP4](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4) | 47 GB | 141.4 | 187,392 |
| [intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound](https://huggingface.co/intel-ai/Qwen4-35B-A3B-MXFP4-AutoRound) | 47 GB | 142.0 | 187,392 |
| [palmfuture/Qwen4-35B-A3B-GPTQ-Int4](https://huggingface.co/palmfuture/Qwen4-35B-A3B-GPTQ-Int4) | 67 GB | 143.3 | 187,392 |

Qwen 官方的 BF16 版 [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) 也能运行：它的专家层在加载时动态量化成 4 位，做法和 FP8 版相同。不建议用它：下载 121 GB，是 FP8 版的两倍，而实际运行的同样是 4 位的模型。

`kiloarc-check` 带有表中五份权重各自的参考输出。本文其余数字都是用官方 FP8 权重 Qwen/Qwen4-35B-A3B-FP8 测的。

## 局限

- 只用一张显卡；目前只支持 Qwen4-35B-A3B 一个模型，权重限于[支持的权重](#支持的权重)一节列出的几份。
- 在 Intel 原厂的 Arc Pro B70 上测过。友商的 B70 是同一颗 GPU（设备 ID 0xE223）、同样的显存，同一个安装包就能运行，但还没有实测；各家的功耗上限不同（160–310 W），速度可能有差别。
- 长提示词的预填充需要时间：12.8 万 token 的提示词，预填充速度约 4,500 token/s（约 29 秒）。生成速度从短提示词的约 141 token/s 降到 12.8 万时的约 120 token/s。
- 服务在预填充一个长提示词时，其他正在生成的请求会停下来等它做完，所以短请求可能要等上整段预填充的时间（12.8 万 token 的提示词约 29 秒）。
- 没有向量嵌入、语音和图像生成接口。
- 服务启动后的第一个请求，以及第一次遇到某个提示词长度的请求，会多花最多约 0.4 秒。

## 从源码构建

除上面的环境要求外，还需要 Intel oneAPI 编译器（`icpx`）。

```bash
git clone https://github.com/igerry/kiloarc.git && cd kiloarc
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
.venv/bin/pip install -r requirements.txt
.venv/bin/pip uninstall -y triton
.venv/bin/pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu
. /opt/intel/oneapi/setvars.sh
make                                    # 约一分半钟
scripts/smoke.sh Qwen/Qwen4-35B-A3B-FP8
```

在源码目录里，`./kiloarc` 的选项与 `kiloarc` 相同。测试、make 目标和源码结构见[构建与测试](docs/development.zh-CN.md)。

## 文档

- [安装与排错](docs/install.zh-CN.md)
- [命令行](docs/usage.zh-CN.md)
- [HTTP 接口](docs/http-api.zh-CN.md)：接口、参数、扩展字段、错误
- [长上下文](docs/long-context.zh-CN.md)：显存、速度、更小的注意力缓存
- [构建与测试](docs/development.zh-CN.md)

## 许可证

MIT。模型权重遵循其自身的许可证。KiloArc 是独立项目，与 Intel 和 Qwen 团队均无隶属关系。
