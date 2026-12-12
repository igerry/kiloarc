# HTTP API

**English** · [简体中文](http-api.zh-CN.md)

`kiloarc WEIGHTS --serve 127.0.0.1:8080` serves the OpenAI API at `http://127.0.0.1:8080/v1`. Any OpenAI client works; the model ID is `Qwen4-35B-A3B` (change it with `--served-model-name`).

## Endpoints

| Method and path | |
|---|---|
| `POST /v1/chat/completions` | Chat Completions |
| `POST /v1/completions` | Completions (legacy text completion) |
| `POST /v1/responses` | Responses |
| `GET /v1/responses/{id}`, `GET /v1/responses/{id}/input_items`, `DELETE /v1/responses/{id}` | Stored responses (the latest 256 are kept, in memory) |
| `GET /v1/models`, `GET /v1/models/{id}` | Models |
| `DELETE /sessions/{id}` | End a session kept with `session_id` and free its cache |
| `GET /health` | `{"status": "ok"}`, without authentication |

With `--api-key KEY`, every `/v1` request needs `Authorization: Bearer KEY`. CORS is open (`Access-Control-Allow-Origin: *`), so browser clients can call the server directly. Request bodies are limited to 64 MB.

## Supported parameters

**Chat Completions:** `messages` (system, developer, user, assistant, tool; text and images as `image_url` with an http(s) or data URL up to 20 MB), `max_tokens` / `max_completion_tokens`, `temperature`, `top_p`, `seed`, `n` (up to 16), `stop` (up to 16 strings), `stream` with `stream_options.include_usage`, `logprobs` with `top_logprobs` (up to 20), `logit_bias`, `presence_penalty`, `frequency_penalty`, `response_format` (`text`, `json_object`, `json_schema`), `tools` (functions) with `tool_choice` and `parallel_tool_calls`, `reasoning_effort`.

**Completions:** `prompt` (string, list of strings, token IDs or lists of token IDs), `max_tokens`, `temperature`, `top_p`, `seed`, `n`, `best_of` (up to 16, not with `stream`), `stop`, `stream`, `echo`, `logprobs` (0–5; not with `echo`), `logit_bias`, penalties.

**Responses:** `input` (text or message and function-call-output items), `instructions`, `previous_response_id`, `store`, `max_output_tokens`, `temperature`, `top_p`, `tools` (functions) with `tool_choice`, `reasoning.effort`, `text.format` (JSON schema), `stream` with the Responses event stream.

Parameters the server cannot honour return an OpenAI-style error with code `unsupported_parameter` instead of being ignored: for example `audio`, `modalities` other than text, `prediction`, `web_search_options`, the legacy `functions`, `suffix`, built-in tools such as web search, file inputs, and `background` responses.

## Defaults

- Sampling fields a request leaves out come from the weights' `generation_config.json`, or from `--temperature`, `--top-k`, `--top-p` and `--seed` on the server command line. `temperature: 0` is greedy decoding.
- Thinking is off unless a request asks for it (`reasoning_effort`: `none`/`minimal` off, `low`, `medium`/`high`, `xhigh`) or the server was started with `--reasoning-effort`. The thinking text is returned as `reasoning_content` in Chat Completions and as a reasoning item in Responses, and is counted in `usage.completion_tokens_details.reasoning_tokens`.
- A request without `max_tokens` may use all of the context left after its prompt (`--context`).
- With `json_schema` or a `strict` tool, the output is constrained to the schema while it is generated.

## Prefix reuse

When a request begins with the same tokens as an earlier one (the next turn of a chat, the next step of an agent, a retry with a changed ending), the server continues from what it already computed instead of prefilling the whole prompt again. Nothing has to be set, and the output is the same as without reuse. `usage.prompt_tokens_details.cached_tokens` shows how many tokens were reused.

- The server keeps the state of a prompt at checkpoints: one at 2,048 tokens and then every 8,192. A request continues from the last checkpoint inside the part it shares with the earlier prompt, so up to 8,191 shared tokens are computed again, and prompts under 2,048 tokens are not kept. Measured on a B70: the next turn of a 25,000-token conversation gets its first token after 1.8 s instead of 6.0 s, of a 127,000-token conversation after 1.2 s instead of 33 s.
- The two most recent conversations are kept. With `--mtp`, a new long conversation replaces the one kept before. A kept conversation is dropped when a request needs its GPU memory.
- A prompt with images is reused only by a request with the same images. With `n` above 1, only the first choice takes part.

## Extensions

These fields are not in the OpenAI API; standard clients pass them with `extra_body`.

- `session_id` (Chat Completions): keeps the conversation's cache on the GPU between requests with the same ID, including the answer just generated, so the next turn prefills only its new tokens. Without it, prefix reuse (above) still applies. `usage.prompt_tokens_details.cached_tokens` shows how many were reused. The server keeps as many sessions as `--max-num-seqs`; the least recently used one is dropped when a new one arrives.
- `top_k`: sampling filter, as on the command line.
- `chat_template_kwargs: {"enable_thinking": true}`: the same as setting `reasoning_effort`.
- Every response carries a `kiloarc` object with timing per choice: `prefill_s`, `decode_s`, `reused_tokens`, `batched_steps` and, with `--mtp`, `mtp_verified`, `mtp_accepted` and `mtp_resumes`.

## Concurrency

Up to `--max-num-seqs` requests (default 4) run at once; later ones wait in a queue rather than being refused. Running requests share decode steps. This never changes a request's output: greedy and fixed-seed sampled requests give the same text alone and together. Requests with `logit_bias`, penalties, JSON constraints or log-probabilities run their own decode steps.

A request longer than 2,048 tokens reserves attention cache for the whole `--context`. When it does not fit in GPU memory beside the running requests, it waits for one of them to finish. With `--mtp`, requests that generate together do so without MTP; a request continues with MTP when it is the only one left.

## Errors

| Status | When |
|---|---|
| 400 | Invalid or unsupported parameter (`param` names it); prompt plus `max_tokens` longer than `--context` (code `context_length_exceeded`) |
| 401 | Missing or wrong API key (code `invalid_api_key`) |
| 404 | Unknown model (code `model_not_found`), unknown path, unknown stored response |
| 413 | Request body over 64 MB |
| 503 | The GPU ran out of memory for this request (code `out_of_device_memory`), or every retained session is in use |

During a stream, an error is sent as an event in the stream, because the status line has already been sent.
