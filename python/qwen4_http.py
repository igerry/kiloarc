"""OpenAI-compatible HTTP server: Chat Completions, Completions, Responses and Models."""
from collections import OrderedDict
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from threading import BoundedSemaphore, Lock
import time
from time import perf_counter
from urllib.parse import unquote, urlsplit

import torch

from qwen4_openai import (Api, ApiError, chat_message, chat_messages, chat_tools, field_value, new_id,
                          penalty_fields, reasoning_effort, sampling_fields, stop_field, text_of,
                          tool_choice_mode, unsupported, usage, fetch_image, parse_arguments)
import qwen4_prefix

# Conversations without a session_id whose long prompt is kept, so that the next request with the same prefix
# resumes from it (an agent resends its growing conversation with every request).
ANONYMOUS_CONVERSATIONS = 2


@dataclass
class Entry:
    session: object
    lock: Lock
    users: int = 0


class Sessions:
    def __init__(self, engine, capacity=8, anonymous=ANONYMOUS_CONVERSATIONS, host_bytes=qwen4_prefix.HOST_BYTES):
        self.engine = engine
        self.capacity = capacity
        self.entries = OrderedDict()
        # Retained anonymous conversations, least recently used first; an entry in use is not listed.
        self.conversations = []
        self.anonymous, self.host_bytes = anonymous, host_bytes
        self.lock = Lock()
        engine.release_hooks.append(self.release_idle)
        engine.claim_hooks.append(self.release_bound_holder)

    @contextmanager
    def open(self, name, prompt=None):
        """The session of a request: the named one (``session_id``), else, given the ``prompt``, a retained
        anonymous conversation it can resume or a new one that is retained afterwards, else a one-off session."""
        if name is None:
            with self._anonymous(prompt) as session:
                yield session
            return
        evicted = None
        with self.lock:
            entry = self.entries.get(name)
            if entry is None:
                if len(self.entries) >= self.capacity:
                    unused = next((key for key, item in self.entries.items() if not item.users), None)
                    if unused is None:
                        raise ApiError("all retained sessions are in use", HTTPStatus.SERVICE_UNAVAILABLE,
                                       type="server_error")
                    evicted = self.entries.pop(unused)
                entry = self.entries[name] = Entry(self.engine.session(), Lock())
                entry.session.managed = True
            self.entries.move_to_end(name)
            entry.users += 1
        try:
            if evicted is not None:
                self.discard(evicted)
            with entry.lock:
                try:
                    yield entry.session
                finally:
                    self.engine.finish_request(entry.session, keep=True)
        finally:
            with self.lock:
                entry.users -= 1
            self.engine.memory_released()

    @contextmanager
    def _anonymous(self, prompt):
        engine = self.engine
        if prompt is None or not engine.prefix_reuse:
            session = engine.session()
            session.managed = True
            try:
                yield session
            finally:
                # Free its buffers now rather than whenever the session object is collected.
                engine.finish_request(session)
                engine.memory_released()
            return
        with self.lock:
            # The idle conversation with the longest reusable prefix, the most recent on a tie. One in use is
            # not waited for: the request then starts a conversation of its own.
            entry, best = None, 0
            for item in reversed(self.conversations):
                length = item.session.reuse_length(prompt.ids, prompt.visual)
                if length > best:
                    entry, best = item, length
            if entry is None:
                entry = Entry(engine.session(), Lock())
                entry.session.managed = True
                entry.session.enable_prefix_reuse()
            else:
                self.conversations.remove(entry)
            entry.users += 1
        session = entry.session
        try:
            yield session
        finally:
            checkpoints = session.checkpoints
            keep = session.run is not None and checkpoints is not None and bool(checkpoints.states)
            evicted = []
            try:
                engine.finish_request(session, keep=keep)
                if keep:
                    # The next request replaces its decode graphs: batches need not hold its decoder.
                    self.discard(entry)
            finally:
                if checkpoints is not None:
                    checkpoints.release_spare()
                    # Copies of the last checkpoints still in the staging buffers reach host memory now, after the
                    # reply, rather than at the start of the next request.
                    qwen4_prefix.STAGING.settle()
                with self.lock:
                    entry.users -= 1
                    if keep:
                        self.conversations.append(entry)
                        evicted = self._trim()
                for item in evicted:
                    self.discard(item)
                    item.session.invalidate()
                engine.memory_released()

    def _trim(self):
        """Hold the lock. Keep at most ``anonymous`` conversations and their checkpoints within ``host_bytes``.
        Returns the conversations to discard."""
        evicted = []
        live = []
        for item in self.conversations:
            (live if item.session.run is not None and item.session.checkpoints.states else evicted).append(item)
        while len(live) > self.anonymous:
            evicted.append(live.pop(0))
        total = sum(item.session.checkpoints.host_bytes() for item in live)
        while total > self.host_bytes and live:
            # The least recently used conversation gives way first: its older checkpoints, then all of it; the
            # last one left keeps its newest checkpoints longest.
            checkpoints = live[0].session.checkpoints
            position = qwen4_prefix.thinning_choice(checkpoints.states)
            if position is None and len(live) > 1:
                total -= checkpoints.host_bytes()
                evicted.append(live.pop(0))
                continue
            if position is None:
                position = qwen4_prefix.thinning_choice(checkpoints.states, keep=1)
                if position is None:
                    break
            before = checkpoints.host_bytes()
            checkpoints.drop(position)
            total -= before - checkpoints.host_bytes()
        self.conversations = live
        return evicted

    def release_bound_holder(self):
        """Drop the idle anonymous conversations whose decoder uses the K/V bound to the MTP verification graph, for
        a new long MTP request about to take them over: without prefix reuse the previous request's decoder would
        have given them back when it ended. Their checkpoints go too (they need the decoder's K/V)."""
        speculative = self.engine.mtp_decoder
        rows = None if speculative is None else speculative.bound_rows
        if rows is None:
            return
        bound = {keys.data_ptr() for keys in rows.cache.keys.values()}

        def holds(item):
            run = item.session.run
            return run is not None and any(attention.keys.data_ptr() in bound
                                           for attention in getattr(run, "attention", {}).values())

        with self.lock:
            dropped = [item for item in self.conversations if holds(item)]
            self.conversations = [item for item in self.conversations if item not in dropped]
        for item in dropped:
            self.discard(item)
            item.session.invalidate()

    def release_idle(self):
        """Free the decoders of retained sessions not in use that hold K/V for the whole --context (anonymous
        conversations first); their next request prefills again. Called when a new long request does not fit in
        GPU memory."""
        with self.lock:
            dropped, self.conversations = self.conversations, []
        for item in dropped:
            self.discard(item)
            item.session.invalidate()
        budget = self.engine.dense_budget
        held = []
        with self.lock:
            for entry in self.entries.values():
                run = entry.session.run
                if (not entry.users and run is not None and run.slot_positions.numel() > budget
                        and entry.lock.acquire(blocking=False)):
                    held.append(entry)
        for entry in held:
            try:
                self.discard(entry)
                entry.session.invalidate()
            finally:
                entry.lock.release()

    def close(self, name):
        with self.lock:
            entry = self.entries.get(name)
            if entry and entry.users:
                raise ApiError("session is in use", HTTPStatus.CONFLICT)
            entry = self.entries.pop(name, None)
        if entry is not None:
            self.discard(entry)
        return entry is not None

    def discard(self, entry):
        worker = self.engine.batch_worker
        if worker is not None and entry.session.run is not None:
            worker.discard_graphs_for(entry.session.run)


class CompletionServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address, engine, *, batch_decode=False, model_name, api_key=None, effort="off",
                 defaults=None, max_tokens=None, max_num_seqs=4):
        self.engine = engine
        self.sessions = Sessions(engine, max_num_seqs)
        self.admission = BoundedSemaphore(max_num_seqs)
        self.api_key = api_key
        self.batch_worker = None
        super().__init__(address, CompletionHandler)
        self.api = Api(self, model_name=model_name, effort=effort, defaults=defaults, max_tokens=max_tokens)
        if batch_decode:
            from qwen4_batch import BatchWorker
            self.batch_worker = self.engine.batch_worker = BatchWorker(engine)

    @contextmanager
    def admit(self):
        # At most --max-num-seqs requests run at once; later ones wait here.
        self.admission.acquire()
        try:
            yield
        finally:
            self.admission.release()

    def server_close(self):
        try:
            super().server_close()
        finally:
            if self.batch_worker is not None:
                self.batch_worker.close()
                self.engine.batch_worker = self.batch_worker = None


def device_memory_exhausted(error):
    return isinstance(error, torch.OutOfMemoryError) or any(
        marker in str(error).lower() for marker in (
            "out of device memory", "device memory allocation failed",
            "ur_result_error_out_of_device_memory", "ze_result_error_out_of_device_memory",
        )
    )


class Stream:
    """Server-sent events; Responses events carry an ``event:`` line."""
    def __init__(self, handler, named=False):
        self.handler, self.named, self.sequence = handler, named, 0
        handler.stream = self
        handler.send_response(HTTPStatus.OK)
        handler.send_header("Content-Type", "text/event-stream; charset=utf-8")
        handler.send_header("Cache-Control", "no-cache")
        handler.send_header("Connection", "close")
        handler.cors()
        handler.end_headers()
        handler.close_connection = True

    def error(self, error):
        detail = error.body()["error"]
        if self.named:
            self.send({"type": "error", "code": detail["code"], "message": detail["message"], "param": detail["param"]})
        else:
            self.send({"error": detail})
            self.send("[DONE]")

    def send(self, data):
        if self.named:
            data = dict(data, sequence_number=self.sequence)
            self.sequence += 1
            body = f"event: {data['type']}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
        else:
            body = f"data: {data if isinstance(data, str) else json.dumps(data, ensure_ascii=False)}\n\n"
        self.handler.wfile.write(body.encode("utf-8"))
        self.handler.wfile.flush()


class CompletionHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "KiloArc"

    def log_message(self, fmt, *args):
        pass

    # ---------------------------------------------------------------- plumbing

    def cors(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Authorization, Content-Type, OpenAI-Beta, "
                         "OpenAI-Organization, OpenAI-Project, X-Stainless-Lang, X-Stainless-Package-Version, "
                         "X-Stainless-OS, X-Stainless-Arch, X-Stainless-Runtime, X-Stainless-Runtime-Version, "
                         "X-Stainless-Retry-Count, X-Stainless-Timeout")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")

    def reply(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.cors()
        self.end_headers()
        self.wfile.write(body)

    def fail(self, error):
        if not isinstance(error, ApiError):
            if device_memory_exhausted(error):
                error = ApiError("the GPU has insufficient memory for this request", HTTPStatus.SERVICE_UNAVAILABLE,
                                 type="server_error", code="out_of_device_memory")
            else:
                error = ApiError(str(error) or type(error).__name__, HTTPStatus.INTERNAL_SERVER_ERROR,
                                 type="server_error")
        stream = getattr(self, "stream", None)
        if stream is not None:
            # The status line is already sent; report the failure inside the stream.
            try:
                stream.error(error)
            except (BrokenPipeError, ConnectionResetError):
                pass
            return
        self.reply(error.status, error.body())

    def authorized(self):
        key = self.server.api_key
        if not key:
            return True
        header = self.headers.get("Authorization", "")
        if header == f"Bearer {key}":
            return True
        self.discard_body()
        self.reply(HTTPStatus.UNAUTHORIZED, ApiError(
            "Incorrect API key provided", HTTPStatus.UNAUTHORIZED, code="invalid_api_key").body())
        return False

    def discard_body(self):
        """Consume an unread request body, so the next request on a kept-alive connection parses cleanly."""
        try:
            size = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            size = -1
        if 0 <= size <= 64*1024*1024:
            self.rfile.read(size)
        else:
            self.close_connection = True

    def payload(self):
        try:
            size = int(self.headers.get("Content-Length", ""))
        except ValueError:
            self.close_connection = True
            raise ApiError("a valid Content-Length is required") from None
        if not 0 < size <= 64*1024*1024:
            self.close_connection = True
            raise ApiError("request body must be between 1 byte and 64 MB", HTTPStatus.REQUEST_ENTITY_TOO_LARGE)
        try:
            result = json.loads(self.rfile.read(size))
        except (json.JSONDecodeError, UnicodeDecodeError):
            raise ApiError("We could not parse the JSON body of your request.") from None
        if not isinstance(result, dict):
            raise ApiError("request body must be a JSON object")
        return result

    def not_found(self):
        self.reply(HTTPStatus.NOT_FOUND, ApiError(
            f"Unknown request URL: {self.command} {urlsplit(self.path).path}", HTTPStatus.NOT_FOUND,
            code="unknown_url").body())

    # ---------------------------------------------------------------- routing

    def do_OPTIONS(self):
        self.send_response(HTTPStatus.NO_CONTENT)
        self.cors()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self):
        path = urlsplit(self.path).path.rstrip("/")
        if path == "/health":
            self.reply(HTTPStatus.OK, {"status": "ok"})
            return
        if not self.authorized():
            return
        api = self.server.api
        try:
            if path == "/v1/models":
                self.reply(HTTPStatus.OK, api.models())
            elif path.startswith("/v1/models/"):
                name = unquote(path[len("/v1/models/"):])
                if name != api.model_name:
                    raise ApiError(f"The model `{name}` does not exist", HTTPStatus.NOT_FOUND,
                                   param="model", code="model_not_found")
                self.reply(HTTPStatus.OK, api.model_card())
            elif path.startswith("/v1/responses/") and path.endswith("/input_items"):
                response_id = unquote(path[len("/v1/responses/"):-len("/input_items")])
                _, messages, _ = api.stored(response_id)
                self.reply(HTTPStatus.OK, input_items_list(response_id, messages))
            elif path.startswith("/v1/responses/"):
                response, _, _ = api.stored(unquote(path[len("/v1/responses/"):]))
                self.reply(HTTPStatus.OK, response)
            else:
                self.not_found()
        except ApiError as error:
            self.fail(error)

    def do_DELETE(self):
        if not self.authorized():
            return
        path = urlsplit(self.path).path.rstrip("/")
        try:
            if path.startswith("/sessions/"):
                removed = self.server.sessions.close(unquote(path[len("/sessions/"):]))
                self.reply(HTTPStatus.OK, {"removed": removed})
            elif path.startswith("/v1/responses/"):
                self.reply(HTTPStatus.OK, self.server.api.delete(unquote(path[len("/v1/responses/"):])))
            else:
                self.not_found()
        except ApiError as error:
            self.fail(error)

    def do_POST(self):
        path = urlsplit(self.path).path.rstrip("/")
        routes = {"/v1/chat/completions": self.chat, "/v1/completions": self.completions,
                  "/v1/responses": self.create_response}
        if path not in routes:
            self.discard_body()
            self.not_found()
            return
        if not self.authorized():
            return
        self.stream = None
        try:
            payload = self.payload()
            with self.server.admit():
                routes[path](payload)
        except (BrokenPipeError, ConnectionResetError):
            return
        except ApiError as error:
            self.fail(error)
        except (ValueError, RuntimeError) as error:
            if isinstance(error, ValueError) and not device_memory_exhausted(error):
                self.fail(ApiError(str(error)))
            else:
                self.fail(error)

    # ---------------------------------------------------------------- chat completions

    def chat(self, payload):
        api, engine = self.server.api, self.server.engine
        api.check_model(payload)
        for name in ("audio", "prediction", "web_search_options", "functions", "function_call"):
            if payload.get(name) not in (None, [], {}):
                raise unsupported(name)
        modalities = payload.get("modalities")
        if modalities not in (None, ["text"]):
            raise unsupported("modalities", "only text output is supported")
        messages, images = chat_messages(payload.get("messages"))
        tools = chat_tools(payload.get("tools"))
        mode, forced = tool_choice_mode(payload.get("tool_choice"), tools)
        kwargs = payload.get("chat_template_kwargs") or {}
        effort = reasoning_effort(payload.get("reasoning_effort"), api.effort)
        if isinstance(kwargs, dict) and "enable_thinking" in kwargs:
            effort = (kwargs.get("reasoning_effort") or "high") if kwargs["enable_thinking"] else "off"
        sampling = sampling_fields(payload, api.defaults)
        bias, presence, frequency = penalty_fields(payload)
        stops = stop_field(payload)
        n = field_value(payload, "n", int, 1, check=lambda v: 1 <= v <= 16, message="n must be between 1 and 16")
        logprobs = field_value(payload, "logprobs", bool, False)
        top = field_value(payload, "top_logprobs", int, 0, check=lambda v: 0 <= v <= 20,
                          message="top_logprobs must be between 0 and 20")
        if top and not logprobs:
            raise ApiError("top_logprobs requires logprobs to be true", param="top_logprobs")
        stream = field_value(payload, "stream", bool, False)
        options = payload.get("stream_options") or {}
        include_usage = bool(options.get("include_usage")) if isinstance(options, dict) else False
        session_id = field_value(payload, "session_id", str, None, check=lambda v: 0 < len(v) <= 128)
        parallel = field_value(payload, "parallel_tool_calls", bool, True)
        prompt = api.chat_prompt(messages, images, tools=tools, mode=mode, name=forced, effort=effort)
        requested = payload.get("max_completion_tokens", payload.get("max_tokens"))
        if requested is not None and (isinstance(requested, bool) or not isinstance(requested, int) or requested < 1):
            raise ApiError("max_tokens must be a positive integer", param="max_tokens")
        limit = api.limit(requested, prompt.ids, "max_tokens")
        matcher_for = lambda: api.response_format(payload.get("response_format"))
        ident, created = new_id("chatcmpl-"), int(time.time())
        base = {"id": ident, "created": created, "model": api.model_name, "system_fingerprint": "kiloarc"}

        def run(index, on_event=None):
            choice_sampling = sampling if sampling.seed is None or index == 0 else \
                type(sampling)(sampling.temperature, sampling.top_k, sampling.top_p, sampling.seed + index)
            controls = api.controls(logit_bias=bias, presence=presence, frequency=frequency, matcher=matcher_for(),
                                    thinking=prompt.thinking, logprobs=logprobs,
                                    tool=api.tool_matcher(tools, mode, forced))
            name = session_id if index == 0 else None
            track = self.server.batch_worker.request() if self.server.batch_worker is not None else nullcontext()
            # Only the first choice resumes or keeps an anonymous conversation. The request counts as running until
            # its session is released or retained: a request waiting for memory then sees the retained decoder
            # and can have it released, instead of starting beside it.
            with engine.request(), self.server.sessions.open(name, prompt if index == 0 else None) as session, track:
                result = api.generate(session, prompt, limit, choice_sampling, controls=controls, stops=stops,
                                      parse_tools=mode != "none", on_event=on_event)
            if not parallel and len(result.parser.calls) > 1:
                del result.parser.calls[1:]
            return result

        if not stream:
            choices, completion, reasoning, cached, stats = [], 0, 0, 0, []
            for index in range(n):
                result = run(index)
                stats.append(engine_stats(result.record))
                choice = {"index": index, "message": chat_message(result.parser),
                          "logprobs": None, "finish_reason": result.finish_reason}
                if logprobs:
                    choice["logprobs"] = {"content": api.chat_logprobs(result.tokens, result.logprobs,
                                                                       range(len(result.tokens)), top),
                                          "refusal": None}
                choices.append(choice)
                completion += len(result.tokens)
                reasoning += result.parser.reasoning_tokens
                cached = cached or result.record["reused_tokens"]
            self.reply(HTTPStatus.OK, dict(base, object="chat.completion", choices=choices,
                                           usage=usage(len(prompt.ids), completion, cached, reasoning),
                                           kiloarc=stats))
            return

        out = Stream(self)
        chunk = lambda choices, **extra: out.send(dict(base, object="chat.completion.chunk", choices=choices, **extra))
        completion = reasoning = cached = 0
        for index in range(n):
            calls = []
            chunk([{"index": index, "delta": {"role": "assistant", "content": ""}, "logprobs": None,
                    "finish_reason": None}])

            def emit(kind, value, details, index=index, calls=calls):
                logs = ({"content": api.logprob_content(details, top), "refusal": None}
                        if details is not None else None)
                if kind == "tool_call":
                    delta = {"tool_calls": [{"index": len(calls), "id": value["id"], "type": "function",
                                             "function": {"name": value["name"], "arguments": value["arguments"]}}]}
                    calls.append(value)
                elif kind == "reasoning":
                    delta = {"reasoning_content": value}
                else:
                    delta = {"content": value}
                chunk([{"index": index, "delta": delta, "logprobs": logs, "finish_reason": None}])

            result = run(index, on_event=emit)
            chunk([{"index": index, "delta": {}, "logprobs": None, "finish_reason": result.finish_reason}])
            completion += len(result.tokens)
            reasoning += result.parser.reasoning_tokens
            cached = cached or result.record["reused_tokens"]
        if include_usage:
            out.send(dict(base, object="chat.completion.chunk", choices=[],
                          usage=usage(len(prompt.ids), completion, cached, reasoning)))
        out.send("[DONE]")

    # ---------------------------------------------------------------- completions

    def completions(self, payload):
        api, engine = self.server.api, self.server.engine
        api.check_model(payload)
        if payload.get("suffix"):
            raise unsupported("suffix")
        prompts = payload.get("prompt")
        if isinstance(prompts, str) or (isinstance(prompts, list) and prompts and all(isinstance(t, int) for t in prompts)):
            prompts = [prompts]
        if not isinstance(prompts, list) or not prompts or not all(
                isinstance(p, str) or (isinstance(p, list) and p and all(isinstance(t, int) for t in p))
                for p in prompts):
            raise ApiError("prompt must be a string, an array of strings, or token arrays", param="prompt")
        sampling = sampling_fields(payload, api.defaults)
        bias, presence, frequency = penalty_fields(payload)
        stops = stop_field(payload)
        n = field_value(payload, "n", int, 1, check=lambda v: 1 <= v <= 16)
        best_of = field_value(payload, "best_of", int, n, check=lambda v: n <= v <= 16,
                              message="best_of must be at least n and at most 16")
        top = payload.get("logprobs")
        if top is not None and (isinstance(top, bool) or not isinstance(top, int) or not 0 <= top <= 5):
            raise ApiError("logprobs must be an integer between 0 and 5", param="logprobs")
        echo = field_value(payload, "echo", bool, False)
        if echo and top is not None:
            raise unsupported("echo", "echo together with logprobs is not supported")
        stream = field_value(payload, "stream", bool, False)
        if stream and best_of > n:
            raise ApiError("best_of cannot be used with stream", param="best_of")
        options = payload.get("stream_options") or {}
        include_usage = bool(options.get("include_usage")) if isinstance(options, dict) else False
        requested = payload.get("max_tokens", 16)
        if requested is not None and (isinstance(requested, bool) or not isinstance(requested, int) or requested < 1):
            raise ApiError("max_tokens must be a positive integer", param="max_tokens")
        ident, created = new_id("cmpl-"), int(time.time())
        base = {"id": ident, "object": "text_completion", "created": created, "model": api.model_name,
                "system_fingerprint": "kiloarc"}
        from qwen4_openai import Prompt
        jobs = []
        for p in prompts:
            ids = engine.encode(p) if isinstance(p, str) else list(p)
            if not ids:
                raise ApiError("prompt must not be empty", param="prompt")
            jobs.append((p, ids, api.limit(requested, ids, "max_tokens")))
        out = Stream(self) if stream else None
        choices, prompt_total, completion, cached, stats = [], 0, 0, 0, []
        for p, ids, limit in jobs:
            prompt_total += len(ids)
            prefix_text = p if isinstance(p, str) else engine.tokenizer.decode(ids)
            candidates = []
            for k in range(best_of):
                index = len(choices) + (k if best_of == n else 0)
                choice_sampling = sampling if sampling.seed is None or k == 0 else \
                    type(sampling)(sampling.temperature, sampling.top_k, sampling.top_p, sampling.seed + k)
                want = top is not None or best_of > n
                controls = api.controls(logit_bias=bias, presence=presence, frequency=frequency, logprobs=want)

                def emit(kind, value, details, index=index):
                    if kind != "content":
                        return
                    out.send(dict(base, choices=[{"text": value, "index": index, "logprobs": None,
                                                  "finish_reason": None}]))
                if stream and echo:
                    out.send(dict(base, choices=[{"text": prefix_text, "index": index, "logprobs": None,
                                                  "finish_reason": None}]))
                track = self.server.batch_worker.request() if self.server.batch_worker is not None else nullcontext()
                prompt = Prompt(ids)
                with engine.request(), self.server.sessions.open(None, prompt if k == 0 else None) as session, track:
                    result = api.generate(session, prompt, limit, choice_sampling, controls=controls,
                                          stops=stops, parse_tools=False, on_event=emit if stream else None)
                completion += len(result.tokens)
                cached += result.record["reused_tokens"]
                stats.append(engine_stats(result.record))
                if stream:
                    out.send(dict(base, choices=[{"text": "", "index": index, "logprobs": None,
                                                  "finish_reason": result.finish_reason}]))
                candidates.append(result)
            if best_of > n:
                candidates.sort(key=lambda r: -sum(lp[0] for lp in r.logprobs))
            for result in candidates[:n]:
                text = (prefix_text if echo else "") + result.parser.content
                choice = {"text": text, "index": len(choices), "logprobs": None, "finish_reason": result.finish_reason}
                if top is not None:
                    choice["logprobs"] = self._legacy_logprobs(result, top, len(prefix_text) if echo else 0)
                choices.append(choice)
        if stream:
            if include_usage:
                out.send(dict(base, choices=[], usage=usage(prompt_total, completion, cached)))
            out.send("[DONE]")
            return
        self.reply(HTTPStatus.OK, dict(base, choices=choices, usage=usage(prompt_total, completion, cached),
                                       kiloarc=stats))

    def _legacy_logprobs(self, result, top, start):
        text = self.server.api.token_text
        tokens, token_logprobs, tops, offsets = [], [], [], []
        position = start
        for token, (lp, values, ids) in zip(result.tokens, result.logprobs or []):
            piece = text.text(token)
            tokens.append(piece)
            token_logprobs.append(lp)
            tops.append({text.text(t): v for t, v in zip(ids[:top], values[:top])} if top else None)
            offsets.append(position)
            position += len(piece)
        return {"tokens": tokens, "token_logprobs": token_logprobs, "top_logprobs": tops, "text_offset": offsets}

    # ---------------------------------------------------------------- responses

    def create_response(self, payload):
        api, engine = self.server.api, self.server.engine
        api.check_model(payload)
        for name in ("background", "conversation", "prompt"):
            if payload.get(name) not in (None, False):
                raise unsupported(name)
        previous = payload.get("previous_response_id")
        history, root = [], None
        if previous is not None:
            if not isinstance(previous, str):
                raise ApiError("previous_response_id must be a string", param="previous_response_id")
            _, history, root = api.stored(previous)
            history = [dict(m) for m in history]
        instructions = payload.get("instructions")
        if instructions is not None and not isinstance(instructions, str):
            raise ApiError("instructions must be a string", param="instructions")
        new_messages, images = response_input(payload.get("input"))
        messages = [m for m in history if m["role"] != "system"]
        if instructions:
            messages = [{"role": "system", "content": instructions}] + messages
        messages += new_messages
        if not messages:
            raise ApiError("input must not be empty", param="input")
        tools = response_tools(payload.get("tools"))
        mode, forced = tool_choice_mode(payload.get("tool_choice"), tools)
        reasoning = payload.get("reasoning") or {}
        effort = reasoning_effort(reasoning.get("effort") if isinstance(reasoning, dict) else None, api.effort,
                                  param="reasoning.effort")
        sampling = sampling_fields(payload, api.defaults)
        top = field_value(payload, "top_logprobs", int, 0, check=lambda v: 0 <= v <= 20)
        include = payload.get("include") or []
        logprobs = bool(top) or "message.output_text.logprobs" in include
        stream = field_value(payload, "stream", bool, False)
        store = field_value(payload, "store", bool, True)
        parallel = field_value(payload, "parallel_tool_calls", bool, True)
        text_format = (payload.get("text") or {}).get("format") if isinstance(payload.get("text"), dict) else None
        prompt = api.chat_prompt(messages, images, tools=tools, mode=mode, name=forced, effort=effort)
        requested = payload.get("max_output_tokens")
        if requested is not None and (isinstance(requested, bool) or not isinstance(requested, int) or requested < 1):
            raise ApiError("max_output_tokens must be a positive integer", param="max_output_tokens")
        limit = api.limit(requested, prompt.ids, "max_output_tokens")
        matcher = api.response_format(text_format, param="text.format")
        controls = api.controls(matcher=matcher, thinking=prompt.thinking, logprobs=logprobs,
                                tool=api.tool_matcher(tools, mode, forced))
        ident = new_id("resp_")
        root = root or ident
        created = int(time.time())
        response = {
            "id": ident, "object": "response", "created_at": created, "status": "in_progress",
            "background": False, "error": None, "incomplete_details": None, "instructions": instructions,
            "max_output_tokens": requested, "model": api.model_name, "output": [],
            "parallel_tool_calls": parallel, "previous_response_id": previous,
            "reasoning": {"effort": reasoning.get("effort") if isinstance(reasoning, dict) else None, "summary": None},
            "store": store, "temperature": sampling.temperature, "text": {"format": text_format or {"type": "text"}},
            "tool_choice": payload.get("tool_choice", "auto"), "tools": payload.get("tools") or [],
            "top_p": sampling.top_p, "truncation": payload.get("truncation") or "disabled",
            "usage": None, "user": payload.get("user"), "metadata": payload.get("metadata") or {},
        }
        out = Stream(self, named=True) if stream else None
        builder = OutputBuilder(out, top)
        if out is not None:
            out.send({"type": "response.created", "response": response})
            out.send({"type": "response.in_progress", "response": response})
        track = self.server.batch_worker.request() if self.server.batch_worker is not None else nullcontext()
        with engine.request(), self.server.sessions.open("response:" + root) as session, track:
            result = api.generate(session, prompt, limit, sampling, controls=controls, stops=(),
                                  parse_tools=mode != "none", on_event=builder.event)
        if not parallel and len(result.parser.calls) > 1:
            del result.parser.calls[1:]
        builder.finish(result, api, logprobs)
        complete = result.record["stop_reason"] != "length"
        response.update(status="completed" if complete else "incomplete",
                        incomplete_details=None if complete else {"reason": "max_output_tokens"},
                        output=builder.items,
                        usage={"input_tokens": len(prompt.ids),
                               "input_tokens_details": {"cached_tokens": result.record["reused_tokens"]},
                               "output_tokens": len(result.tokens),
                               "output_tokens_details": {"reasoning_tokens": result.parser.reasoning_tokens},
                               "total_tokens": len(prompt.ids) + len(result.tokens)})
        if store:
            reply = chat_message(result.parser)
            conversation = messages + [{"role": "assistant", "content": reply["content"] or "",
                                        **({"reasoning_content": reply["reasoning_content"]}
                                           if "reasoning_content" in reply else {}),
                                        **({"tool_calls": [{"id": c["id"], "type": "function",
                                                            "function": {"name": c["name"],
                                                                         "arguments": json.loads(c["arguments"])}}
                                                           for c in result.parser.calls]}
                                           if result.parser.calls else {})}]
            api.store(response, conversation, root)
        if out is not None:
            out.send({"type": "response.completed" if complete else "response.incomplete", "response": response})
        else:
            self.reply(HTTPStatus.OK, response)


def engine_stats(record):
    """Per-choice engine timing, returned beside the OpenAI fields under ``kiloarc``."""
    return {key: record[key] for key in ("prefill_s", "decode_s", "reused_tokens", "batched_steps",
                                         "prefill_batch_size", "mtp_verified", "mtp_accepted", "mtp_resumes")
            if key in record}


def response_input(value):
    """Convert Responses API input items to chat messages."""
    if value is None:
        return [], []
    if isinstance(value, str):
        return [{"role": "user", "content": value}], []
    if not isinstance(value, list):
        raise ApiError("input must be a string or an array of items", param="input")
    messages, images = [], []
    for i, item in enumerate(value):
        param = f"input[{i}]"
        if not isinstance(item, dict):
            raise ApiError("input items must be objects", param=param)
        kind = item.get("type", "message")
        if kind == "message":
            role = item.get("role")
            if role == "developer":
                role = "system"
            if role not in ("user", "assistant", "system"):
                raise ApiError("message role must be user, assistant, system or developer", param=param + ".role")
            content = item.get("content")
            if role == "user" and isinstance(content, list):
                parts = []
                for j, part in enumerate(content):
                    kind_j = part.get("type") if isinstance(part, dict) else None
                    if kind_j in ("input_text", "text"):
                        parts.append({"type": "text", "text": part.get("text", "")})
                    elif kind_j == "input_image":
                        url = part.get("image_url")
                        if url is None:
                            raise unsupported(f"{param}.content[{j}]", "file_id images are not supported")
                        images.append(fetch_image(url, f"{param}.content[{j}].image_url"))
                        parts.append({"type": "image"})
                    else:
                        raise unsupported(f"{param}.content[{j}]", f"{kind_j} content is not supported")
                messages.append({"role": "user", "content": parts})
            else:
                messages.append({"role": role, "content": text_of(content, param + ".content")})
        elif kind == "function_call":
            call = {"id": item.get("call_id"), "type": "function",
                    "function": {"name": item.get("name"),
                                 "arguments": parse_arguments(item.get("arguments"), param + ".arguments")}}
            if messages and messages[-1]["role"] == "assistant" and "tool_calls" in messages[-1]:
                messages[-1]["tool_calls"].append(call)
            elif messages and messages[-1]["role"] == "assistant" and not messages[-1].get("tool_calls"):
                messages[-1]["tool_calls"] = [call]
            else:
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        elif kind == "function_call_output":
            output = item.get("output")
            messages.append({"role": "tool", "tool_call_id": item.get("call_id"),
                             "content": output if isinstance(output, str) else json.dumps(output)})
        elif kind == "reasoning":
            text = "".join(c.get("text", "") for c in item.get("content") or [] if isinstance(c, dict))
            if text:
                messages.append({"role": "assistant", "content": "", "reasoning_content": text})
        else:
            raise unsupported(param, f"{kind} input items are not supported")
    # Merge reasoning-only assistant entries into the assistant message that follows.
    merged = []
    for message in messages:
        if (merged and merged[-1]["role"] == "assistant" and message["role"] == "assistant"
                and not merged[-1]["content"] and not merged[-1].get("tool_calls")):
            message = dict(message, reasoning_content=merged.pop().get("reasoning_content", ""))
        merged.append(message)
    return merged, images


def response_tools(tools):
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ApiError("tools must be an array", param="tools")
    converted = []
    for i, tool in enumerate(tools):
        if not isinstance(tool, dict) or tool.get("type") != "function":
            raise unsupported(f"tools[{i}]", "only function tools are supported")
        function = {k: tool[k] for k in ("name", "description", "parameters") if k in tool}
        # Function tools in the Responses API are strict unless they opt out.
        function["strict"] = tool.get("strict", True) is not False
        converted.append({"type": "function", "function": function})
    return chat_tools(converted)


def input_items_list(response_id, messages):
    items = []
    for message in messages:
        if message["role"] in ("user", "system"):
            content = message["content"]
            parts = ([{"type": "input_text", "text": content}] if isinstance(content, str) else
                     [{"type": "input_text", "text": p["text"]} if p["type"] == "text" else {"type": "input_image"}
                      for p in content])
            items.append({"id": new_id("msg_"), "type": "message", "role": message["role"], "content": parts})
    return {"object": "list", "data": items, "first_id": items[0]["id"] if items else None,
            "last_id": items[-1]["id"] if items else None, "has_more": False}


class OutputBuilder:
    """Assemble Responses output items and emit their streaming events."""
    def __init__(self, stream, top):
        self.stream, self.top = stream, top
        self.items, self.current = [], None

    def _send(self, data):
        if self.stream is not None:
            self.stream.send(data)

    def _open(self, kind):
        if self.current is not None and self.current["type"] == kind and kind != "function_call":
            return self.current
        self._close()
        index = len(self.items)
        if kind == "reasoning":
            item = {"id": new_id("rs_"), "type": "reasoning", "summary": [],
                    "content": [{"type": "reasoning_text", "text": ""}], "status": "in_progress"}
            self._send({"type": "response.output_item.added", "output_index": index,
                        "item": dict(item, content=[])})
            self._send({"type": "response.content_part.added", "item_id": item["id"], "output_index": index,
                        "content_index": 0, "part": {"type": "reasoning_text", "text": ""}})
        else:
            item = {"id": new_id("msg_"), "type": "message", "status": "in_progress", "role": "assistant",
                    "content": [{"type": "output_text", "text": "", "annotations": [], "logprobs": []}]}
            self._send({"type": "response.output_item.added", "output_index": index,
                        "item": dict(item, content=[])})
            self._send({"type": "response.content_part.added", "item_id": item["id"], "output_index": index,
                        "content_index": 0, "part": {"type": "output_text", "text": "", "annotations": []}})
        self.items.append(item)
        self.current = item
        return item

    def _close(self):
        item, self.current = self.current, None
        if item is None:
            return
        index = self.items.index(item)
        item["status"] = "completed"
        part = item["content"][0]
        if item["type"] == "reasoning":
            self._send({"type": "response.reasoning_text.done", "item_id": item["id"], "output_index": index,
                        "content_index": 0, "text": part["text"]})
        else:
            self._send({"type": "response.output_text.done", "item_id": item["id"], "output_index": index,
                        "content_index": 0, "text": part["text"], "logprobs": []})
        self._send({"type": "response.content_part.done", "item_id": item["id"], "output_index": index,
                    "content_index": 0, "part": part})
        self._send({"type": "response.output_item.done", "output_index": index, "item": item})

    def event(self, kind, value, details):
        if kind == "tool_call":
            self._close()
            index = len(self.items)
            item = {"id": new_id("fc_"), "type": "function_call", "status": "in_progress",
                    "arguments": "", "call_id": value["id"], "name": value["name"]}
            self.items.append(item)
            self._send({"type": "response.output_item.added", "output_index": index, "item": dict(item)})
            self._send({"type": "response.function_call_arguments.delta", "item_id": item["id"],
                        "output_index": index, "delta": value["arguments"]})
            item.update(arguments=value["arguments"], status="completed")
            self._send({"type": "response.function_call_arguments.done", "item_id": item["id"],
                        "output_index": index, "arguments": value["arguments"]})
            self._send({"type": "response.output_item.done", "output_index": index, "item": item})
            return
        item = self._open("reasoning" if kind == "reasoning" else "message")
        item["content"][0]["text"] += value
        index = self.items.index(item)
        delta = ("response.reasoning_text.delta" if kind == "reasoning" else "response.output_text.delta")
        self._send({"type": delta, "item_id": item["id"], "output_index": index, "content_index": 0,
                    "delta": value, **({} if kind == "reasoning" else {"logprobs": []})})

    def finish(self, result, api, logprobs):
        self._close()
        if logprobs:
            entries = api.chat_logprobs(result.tokens, result.logprobs, range(len(result.tokens)), self.top)
            for item in self.items:
                if item["type"] == "message":
                    item["content"][0]["logprobs"] = entries


def report_concurrency(engine, max_num_seqs, limit=None):
    import sys
    print(f"KiloArc concurrency: up to {max_num_seqs} requests at once (--max-num-seqs); later requests wait",
          file=sys.stderr, flush=True)
    if engine.sparse:
        fit = max(1, (engine.context_limit() if limit is None else limit) // engine.capacity)
        if fit < max_num_seqs:
            print(f"KiloArc: a request past {engine.dense_budget:,} tokens keeps K/V for the whole --context "
                  f"({engine.capacity:,} tokens); about {fit} such request{'s' if fit > 1 else ''} fit in GPU "
                  f"memory at once, others wait for one to finish", file=sys.stderr, flush=True)


def serve(engine, address, *, batch_decode=False, warmup=True, model_name, api_key=None, effort="off",
          defaults=None, max_tokens=None, max_num_seqs=4):
    host, sep, port = address.rpartition(":")
    if not sep or not host or not port.isdecimal() or not 0 <= int(port) <= 65535:
        raise ValueError("--serve expects HOST:PORT")
    if warmup:
        started = perf_counter()
        engine.warmup()
        print(f"KiloArc warmup completed in {perf_counter() - started:.2f}s", flush=True)
    # After warm-up: the estimate counts the graphs it captured.
    limit = engine.report_context()
    report_concurrency(engine, max_num_seqs, limit)
    with CompletionServer((host, int(port)), engine, batch_decode=batch_decode, model_name=model_name,
                          api_key=api_key, effort=effort, defaults=defaults, max_tokens=max_tokens,
                          max_num_seqs=max_num_seqs) as server:
        print(f"KiloArc serving model {model_name!r} at http://{host}:{server.server_port}/v1", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
