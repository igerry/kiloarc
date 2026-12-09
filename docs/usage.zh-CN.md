# 命令行

[English](usage.md) · **简体中文**

```
kiloarc WEIGHTS [KERNEL_LIBRARY] [选项]
```

`WEIGHTS` 是 Hugging Face 名称（如 `Qwen/Qwen4-35B-A3B-FP8`，第一次使用时下载）或本地目录。`KERNEL_LIBRARY` 只在测试自己构建的内核库时需要。`kiloarc --help` 列出全部选项。

## 运行方式

| 命令 | 作用 |
|---|---|
| `kiloarc W --interactive` | 在终端里对话。每一轮都保留对话的缓存，后面的轮次不再重读前面的内容。Ctrl-D 或 Ctrl-C 退出。 |
| `kiloarc W --chat --text "..."` | 套用对话模板问一个问题，打印回答。 |
| `kiloarc W --text "..."` | 不套对话模板，直接续写文本。 |
| `kiloarc W --serve 127.0.0.1:8080` | OpenAI 兼容的 HTTP 服务，见 [HTTP 接口](http-api.zh-CN.md)。 |

配合 `--text` 时，`--stream` 边生成边打印，`--json` 改为打印一条 JSON 记录，含文本、token ID 和耗时。

## 生成

| 选项 | 默认 | |
|---|---|---|
| `--tokens N` | 128 | 最多生成多少 token（别名 `--max-new-tokens`）。 |
| `--temperature T` | 0 | 0 为贪心生成，大于 0 为采样。配合 `--serve` 时，这四个选项是请求的默认值；不给时，请求使用权重自带的 `generation_config.json`。 |
| `--top-k K`、`--top-p P` | 0（不限）、1.0 | 采样的筛选。 |
| `--seed S` | 无 | 种子相同，采样结果相同。 |
| `--stop TEXT` | 无 | 遇到这段文字前停止；可重复给多个。 |
| `--ignore-eos` | 关 | 遇到回答结束的 token 也继续生成。 |
| `--image FILE` | 无 | 在第一条消息里附一张图片（可重复）；配合 `--chat` 或 `--interactive`。 |
| `--mtp [N]` | 关 | 多 token 预测：每步猜 `N`（1 到 3，默认 3）个 token，一起核对。输出和不加时相同：贪心请求如此，采样请求用同一个种子也如此，带不带图片都一样。文本越好猜，多猜越划算：生成代码时猜 1 个是 178 token/s，2 个 199，3 个 222，不开 MTP 是 136；普通文章猜不中，MTP 会自己关掉，速度和不开相差约 1% 以内。长提示词收益小：提示词 4,096 token 时代码快 31%、文章快 7%；16,384 token 时两者都慢 4–5%。几个请求一起解码时 MTP 暂停，只剩一个请求时再接着猜。只用于最多可生成至少 64 个 token 的请求，更短的请求照常运行。 |

命令行不做“先思考再回答”。需要思考时，用服务并在请求里设 `reasoning_effort`（见 [HTTP 接口](http-api.zh-CN.md)）。

## 显存与上下文

| 选项 | 默认 | |
|---|---|---|
| `--context N` | 2,048 | 单个请求最长多少 token（提示词加回答）。启动日志会打印显存能放下多少，B70 约 16 万。 |
| `--kv-cache-dtype D` | `auto`（BF16） | `fp8` 或 `nvfp4` 把注意力缓存存成 8 位或 4 位，见[长上下文](long-context.zh-CN.md)。 |
| `--dense-w8-dir DIR` | `~/.cache/kiloarc/dense-w8a16-g128` | 第一次运行时写入、之后复用的 8 位稠密层放在哪里。 |

## 服务

| 选项 | 默认 | |
|---|---|---|
| `--serve [HOST:PORT]` | | 监听 HTTP 请求。只接受本机连接时用 `127.0.0.1`。 |
| `--max-num-seqs N` | 8 | 同时处理多少个请求，其余的排队等待。每个请求都要占一份上下文显存。 |
| `--api-key KEY` | 无 | 要求请求带 `Authorization: Bearer KEY`。 |
| `--served-model-name NAME` | `Qwen4-35B-A3B` | 客户端要传的模型名。 |
| `--reasoning-effort E` | `off` | 对话请求没有设 `reasoning_effort` 时的思考程度：`off`、`low`、`high` 或 `xhigh`。 |
| `--no-batch-decode` | 默认合批 | 并发请求逐个解码，不合在一起。合批不会改变任何请求的输出。 |
| `--no-warmup` | 默认预热 | 启动后直接监听，不先预热推理路径；最初几个请求会慢一些。 |
