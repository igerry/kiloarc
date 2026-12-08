# 构建与测试

[English](development.md) · **简体中文**

## 从源码构建

除[环境要求](install.zh-CN.md#需要什么)外，还需要 Intel oneAPI DPC++ 编译器（`icpx`）。

```bash
git clone https://github.com/igerry/kiloarc.git && cd kiloarc
python3 -m venv .venv
.venv/bin/pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/xpu
.venv/bin/pip install -r requirements.txt
.venv/bin/pip uninstall -y triton
.venv/bin/pip install --force-reinstall --no-deps triton-xpu==3.9.0 --index-url https://download.pytorch.org/whl/xpu
. /opt/intel/oneapi/setvars.sh
make                                    # 生成 build/b70/libkiloarc.so，约一分半钟
scripts/smoke.sh Qwen/Qwen4-35B-A3B-FP8
```

在源码目录里，`./kiloarc` 的选项与安装后的 `kiloarc` 命令相同。它使用 `.venv/bin/python`，或 `KILOARC_PYTHON` 指定的 Python。转换后的 8 位稠密层放在 `build/b70/dense-w8a16-g128`。

| make 目标 | 生成 |
|---|---|
| `make`、`make kiloarc-b70` | `build/b70/libkiloarc.so`，预先为 B70 编译；正式构建 |
| `make kiloarc-jit` | `build/libkiloarc.so`，第一次使用时才为 GPU 编译；第一个请求多花约 0.85 秒 |

`scripts/build_wheel.sh [PYTHON]` 构建内核库和带有它的 wheel，放在 `dist/`（所用的 Python 要装有 `build` 包）。

## 源码结构

| 路径 | |
|---|---|
| `python/` | 引擎：模型、权重格式、调度、OpenAI 接口（`qwen4_openai.py`、`qwen4_http.py`）、命令行（`qwen4_w4_decode.py`、`cli.py`） |
| `gpu/xe2/` | B70 的 SYCL 内核：各种权重格式的路由专家、8 位稠密层、注意力及其缓存、循环层 |
| `gpu/host/` | 主机端 C++：n-gram 表的读取和输入准备 |
| `tests/` | 测试，以及参考输出 `smoke-speed.json` |
| `scripts/` | `smoke.sh` 和 `build_wheel.sh` |

## 测试

```bash
.venv/bin/pip install pytest openai
.venv/bin/python -m pytest                                          # 本机能跑的全部
.venv/bin/python -m pytest tests/unit                               # 只用 CPU
KILOARC_MODEL=Qwen/Qwen4-35B-A3B-FP8 .venv/bin/python -m pytest tests/model
```

| 层级 | 需要 | 覆盖 |
|---|---|---|
| `tests/unit` | 只要 CPU；在 CI 里跑 | 接口请求校验、输出解析（思考、工具调用、停止串）、logit 控制、权重格式识别与解码、加载时的 4 位转换、n-gram 表读取、`kiloarc-check` |
| `tests/gpu` | 内核库和 B70 | 各权重格式的专家内核（与等价的 4 位权重逐位比对，并与 FP64 参考比对）、4 位转换内核、n-gram 读取、8 位和 4 位注意力缓存、注意力分组选择、解码注意力（缓存大小不同、稠密或稀疏布局，输出都相同） |
| `tests/model` | B70，以及 `KILOARC_MODEL` 指定的权重 | 参考输出；通过官方 OpenAI SDK 覆盖所有接口和参数；合批不改变输出；请求排队；会话复用 |

本机跑不了的测试会跳过，不算失败。`KILOARC_LIBRARY` 可以指定别的内核库。在 B70 上，GPU 测试约 6 分钟；模型测试整个过程只启动一个服务（32K 上下文），权重下载好之后约 2 分钟。

## 修改的规则

- **输出不能意外改变。** 改了 `python/` 或 `gpu/` 后，`scripts/smoke.sh` 必须通过。本意是不改变算术的修改，必须保持那 65 个参考 token 不变；有意改变它们的修改，要同时更新 `tests/smoke-speed.json` 并说明原因。
- **合批等提速手段不能改变请求的结果。** 贪心和固定种子的请求，单独跑和合批跑必须得到相同的 token。
- **数字来自实测。** 速度用 token/s，预热之后取多个完整请求的中位数。
