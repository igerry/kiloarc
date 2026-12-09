# 长上下文

[English](long-context.md) · **简体中文**

单个请求最长多少 token 由 `--context` 决定（提示词加回答，默认 2,048）。没有固定上限，取决于加载完权重后剩下的显存。启动时 KiloArc 会打印能放下多少：

```
KiloArc context: 131,072 tokens per request (--context); this GPU fits about 162,816 tokens for a single request
```

B70 在默认注意力缓存下，单个请求约 16 万 token。服务同时容纳 `--max-num-seqs` 个请求，每个都可能长到 `--context`，所以调大其中一个时要调小另一个。两者放不下时，服务启动时会警告。

## 速度

在 B70 上用 Tech2wild/Qwen4-35B-A3B-W4A16-FP8PLE 实测：

| | 短提示词 | 12.8 万 token 的提示词 |
|---|---:|---:|
| 预填充 | 2,663 token/s（512 token） | 约 2,200 token/s（约 60 秒） |
| 生成 | 约 137 token/s | 约 84 token/s |

多轮对话里用 `session_id`（HTTP）或 `--interactive`（命令行），每一轮只预填充新增的 token，不用把整段对话重新预填充一遍。

## 更小的注意力缓存

`--kv-cache-dtype` 选择注意力缓存的存储格式，名称与 vLLM 一致。

| 取值 | 存储 | B70 上单个请求最长 | 影响 |
|---|---|---:|---|
| `auto`、`bfloat16` | 16 位 | 约 16 万 token | 基准 |
| `fp8` | 8 位，每个向量一个缩放 | 约 29 万 token | 平均损失 +0.4% |
| `nvfp4` | 4 位，每 16 个值一个 8 位缩放（Qwen4 训练时就针对这种格式做过适配） | 约 50 万 token | 平均损失 +0.6% |

损失数字来自 30 篇 1,024 token 的文档。生成速度基本不变，长提示词的预填充最多慢 9%。
