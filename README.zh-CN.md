<div align="center">

# KiloArc（千弧）

**用一张 Intel Arc Pro B70 跑 Qwen4-35B-A3B，每秒约 140 个 token。**

[![GPU](https://img.shields.io/badge/GPU-Intel%20Arc%20Pro%20B70-0071C5?logo=intel&logoColor=white)](#环境要求)
[![Model](https://img.shields.io/badge/model-Qwen4--35B--A3B-615CED)](https://huggingface.co/Qwen/Qwen4-35B-A3B)
[![PyTorch](https://img.shields.io/badge/torch-2.15.0%2Bxpu-EE4C2C?logo=pytorch&logoColor=white)](https://download.pytorch.org/whl/xpu)
[![License](https://img.shields.io/badge/license-MIT-green)](LICENSE)

[English](README.md) · **简体中文**

</div>

---

KiloArc 是一个 Linux 推理引擎，专门在一张卡上跑一个模型：用项目自己写的 GPU 内核，在 32 GB 的 Arc Pro B70 上运行 350 亿参数的 Qwen4 混合专家模型，支持文本、图片和超过 10 万 token 的提示。

| | KiloArc | llama.cpp（Vulkan），相同权重 |
|---|---:|---:|
| 生成速度 | **每秒 137–140 个 token** | 每秒 55 个 token |
| 读入 512 个 token 的提示 | **0.19 秒** | 0.48 秒 |

自带 **OpenAI 兼容的服务**（对话、补全和 Responses 接口，流式输出、工具调用、JSON 输出、思考模式），支持多人同时使用、多轮会话、图片输入，以及可选的多 token 预测（`--mtp`，生成快约 20%）。

## 环境要求

- Linux，一张 **Intel Arc Pro B70**（32 GB），驱动为 `xe`
- 内存建议 **64 GB**（最少 32 GB）
- 模型约占 **50 GB** 磁盘
- **Python 3.13** 和 **Intel oneAPI** 编译器（`icpx`）

## 快速开始

```bash
# 1. 获取代码，安装 Python 依赖
git clone https://github.com/igerry/kiloarc.git && cd kiloarc
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
.venv/bin/pip install -r requirements.txt

# 2. 编译 GPU 内核（约一分半钟）
. /opt/intel/oneapi/setvars.sh
make

# 3. 下载模型（43 GB）
hf download Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE --local-dir models/qwen4

# 4. 检查是否一切正常（约 30 秒）
scripts/smoke.sh models/qwen4
```

第 4 步最后应输出 `PASS: 65 tokens match the reference`。

**在终端里对话**

```bash
./kiloarc models/qwen4 --interactive
```

**启动 HTTP 服务**

```bash
./kiloarc models/qwen4 --serve 127.0.0.1:8080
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

- `--context 131072`：单个请求最长多少 token（提示加回答，默认 2,048）。启动日志会打印按你的显存最多能设到多少，B70 约 16 万。
- `--kv-cache-dtype fp8` 或 `nvfp4`：注意力缓存用 8 位或 4 位存，不用 16 位（名称与 vLLM 一致；Qwen4 训练时就针对 NVFP4 做过适配）。B70 上单个请求最长可到约 29 万（fp8）或 50 万（nvfp4）token，生成速度基本不变。回答会有细微变化：在 30 篇 1,024 token 的文档上，平均损失分别升高 0.4%（fp8）和 0.6%（nvfp4）。
- `--max-num-seqs 4`：同时处理多少个 HTTP 请求（默认 8），其余的排队等待。每个进行中的请求都要占一份上下文显存。
- `--api-key KEY`：每个请求都要带 `Authorization: Bearer KEY`。
- `--reasoning-effort high`：默认先思考再回答。请求里也可以设 `reasoning_effort`，思考内容放在 `reasoning_content` 里返回。
- `--mtp`：贪心生成纯文本时更快。输出可能和不加时略有不同。
- `--preset fidelity`：更接近原模型，生成慢一些。
- `--temperature 0.7 --seed 1`：采样生成，而不是贪心。
- `--image photo.jpg`：针对一张图片提问（配合 `--chat --text '...'`）。
- `./kiloarc --help` 列出全部选项。

服务实现了 `/v1/chat/completions`、`/v1/completions`、`/v1/responses` 和 `/v1/models`，包括流式输出、`n`、`stop`、`seed`、`logprobs`、`logit_bias`、重复惩罚、工具调用和 `tool_choice`、带 JSON schema 的 `response_format`、以链接或 data URI 传图片，以及 `previous_response_id`。不支持的参数会返回 OpenAI 格式的错误。请求里带 `session_id` 可以在多次请求之间保留对话的缓存。

</details>

## 局限

- 只支持一张显卡和一个模型：[Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE](https://huggingface.co/Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE) 这份检查点。
- 只在 Arc Pro B70 上测过。
- 读长提示需要时间：12.8 万 token 约 60 秒。生成速度从短提示的每秒约 137 个 token 降到 12.8 万时的约 84 个。
- 没有向量嵌入、语音和图像生成接口。
- 服务启动后的第一个请求，以及第一次遇到某个提示长度的请求，会多花最多约 0.4 秒。

## 许可证

MIT。模型权重遵循其自身的许可证。KiloArc 是独立项目，与 Intel 和 Qwen 团队均无隶属关系。
