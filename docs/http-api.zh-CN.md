# HTTP 接口

[English](http-api.md) · **简体中文**

`kiloarc WEIGHTS --serve 127.0.0.1:8080` 在 `http://127.0.0.1:8080/v1` 提供 OpenAI 接口。任何 OpenAI 客户端都能用，模型名是 `Qwen4-35B-A3B`（用 `--served-model-name` 修改）。

## 接口列表

| 方法和路径 | |
|---|---|
| `POST /v1/chat/completions` | Chat Completions |
| `POST /v1/completions` | Completions（旧版文本补全） |
| `POST /v1/responses` | Responses |
| `GET /v1/responses/{id}`、`GET /v1/responses/{id}/input_items`、`DELETE /v1/responses/{id}` | 已保存的 response（在内存里保留最近 256 个） |
| `GET /v1/models`、`GET /v1/models/{id}` | 模型 |
| `DELETE /sessions/{id}` | 结束用 `session_id` 保留的会话，释放它的缓存 |
| `GET /health` | 返回 `{"status": "ok"}`，不需要认证 |

启动时加了 `--api-key KEY`，所有 `/v1` 请求都要带 `Authorization: Bearer KEY`。CORS 全开（`Access-Control-Allow-Origin: *`），浏览器里的客户端可以直接调用。请求体最大 64 MB。

## 支持的参数

**Chat Completions：** `messages`（system、developer、user、assistant、tool；文本，以及 `image_url` 形式的图片，http(s) 链接或 data URL，最大 20 MB）、`max_tokens` / `max_completion_tokens`、`temperature`、`top_p`、`seed`、`n`（最多 16）、`stop`（最多 16 个字符串）、`stream` 及 `stream_options.include_usage`、`logprobs` 及 `top_logprobs`（最多 20）、`logit_bias`、`presence_penalty`、`frequency_penalty`、`response_format`（`text`、`json_object`、`json_schema`）、`tools`（函数）及 `tool_choice`、`parallel_tool_calls`、`reasoning_effort`。

**Completions：** `prompt`（字符串、字符串数组、token ID 或 token ID 数组的数组）、`max_tokens`、`temperature`、`top_p`、`seed`、`n`、`best_of`（最多 16，不能与 `stream` 同用）、`stop`、`stream`、`echo`、`logprobs`（0–5，不能与 `echo` 同用）、`logit_bias`、重复惩罚。

**Responses：** `input`（文本，或消息、函数调用结果等条目）、`instructions`、`previous_response_id`、`store`、`max_output_tokens`、`temperature`、`top_p`、`tools`（函数）及 `tool_choice`、`reasoning.effort`、`text.format`（JSON schema）、`stream`（Responses 事件流）。

服务做不到的参数不会被忽略，而是返回 OpenAI 格式的错误，错误码 `unsupported_parameter`。例如 `audio`、文本以外的 `modalities`、`prediction`、`web_search_options`、旧版 `functions`、`suffix`、网页搜索等内置工具、文件输入，以及 `background` 方式的 response。

## 默认行为

- 请求里没给的采样参数，取自权重的 `generation_config.json`，或服务启动时给的 `--temperature`、`--top-k`、`--top-p`、`--seed`。`temperature: 0` 为贪心生成。
- 默认不思考，除非请求要求（`reasoning_effort`：`none`/`minimal` 不思考，`low`，`medium`/`high`，`xhigh`），或服务启动时加了 `--reasoning-effort`。思考内容在 Chat Completions 里放在 `reasoning_content`，在 Responses 里是一个 reasoning 条目，并计入 `usage.completion_tokens_details.reasoning_tokens`。
- 请求没给 `max_tokens` 时，最多可以用完提示词之后剩下的全部上下文（`--context`）。
- 使用 `json_schema` 或 `strict` 工具时，输出在生成过程中就被约束为符合 schema。

## 前缀复用

新请求的开头和之前某个请求相同时（对话的下一轮、agent 的下一步、只改了结尾的重试），服务接着已经算好的部分往下算，不把整个提示词重新预填充一遍。不需要设置任何字段，输出和不复用时相同。`usage.prompt_tokens_details.cached_tokens` 显示复用了多少 token。

- 服务在固定位置保存提示词的状态：2,048 token 处一个，之后每 8,192 个一个。新请求从它和旧提示词相同的那一段里最后一个保存点接着算，所以相同部分最多有 8,191 个 token 要重算；不到 2,048 token 的提示词不保留。B70 上实测：2.5 万 token 的对话，下一轮 1.8 秒出第一个 token，不复用要 6.0 秒；12.7 万 token 的对话是 1.2 秒，不复用要 33 秒。
- 保留最近的两段对话。开了 `--mtp` 时，新的长对话会替换之前保留的那段。有请求需要显存时，保留的对话会被丢掉。
- 带图片的提示词，只有图片相同的请求才能复用。`n` 大于 1 时只有第一个回答参与。

## 扩展字段

下面这些字段不在 OpenAI 接口里，标准客户端用 `extra_body` 传。

- `session_id`（Chat Completions）：ID 相同的请求之间，把对话的缓存留在显存里，包括刚生成的回答，下一轮只需预填充新增的 token。不带它时，上面的前缀复用照样生效。`usage.prompt_tokens_details.cached_tokens` 显示复用了多少。服务保留的会话数等于 `--max-num-seqs`，新会话到来时丢掉最久没用的那个。
- `top_k`：采样筛选，和命令行相同。
- `chat_template_kwargs: {"enable_thinking": true}`：等同于设置 `reasoning_effort`。
- 每个响应都带一个 `kiloarc` 对象，给出每个回答的耗时：`prefill_s`、`decode_s`、`reused_tokens`、`batched_steps`，开了 `--mtp` 时还有 `mtp_verified`、`mtp_accepted` 和 `mtp_resumes`。

## 并发

最多同时处理 `--max-num-seqs` 个请求（默认 4），其余的排队等待，不会被拒绝。进行中的请求合在一起解码。合批不会改变任何请求的输出：贪心和固定种子的采样请求，单独跑和一起跑的结果相同。带 `logit_bias`、重复惩罚、JSON 约束或 log-probabilities 的请求单独解码。

超过 2,048 token 的请求要为整个 `--context` 预留注意力缓存。它和进行中的请求一起放不进显存时，会等其中一个结束。开了 `--mtp` 时，一起生成的请求不用 MTP；只剩一个请求时，它接着用 MTP。

## 错误

| 状态码 | 情形 |
|---|---|
| 400 | 参数无效或不支持（`param` 指出是哪个）；提示词加 `max_tokens` 超过 `--context`（错误码 `context_length_exceeded`） |
| 401 | 缺少 API key 或 key 不对（错误码 `invalid_api_key`） |
| 404 | 模型名不对（错误码 `model_not_found`）、路径不存在、已保存的 response 不存在 |
| 413 | 请求体超过 64 MB |
| 503 | 这个请求显存不够（错误码 `out_of_device_memory`），或保留的会话全都在用 |

流式输出中途出错时，错误作为流里的一个事件发出，因为状态行已经发出去了。
