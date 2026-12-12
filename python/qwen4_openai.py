"""OpenAI API semantics: request parsing, prompt building, output parsing and response objects.

Covers Chat Completions, Completions, Responses and Models. Behaviour follows the
OpenAI API reference; unsupported parameters are rejected with an OpenAI-style
error instead of being silently ignored.
"""
from base64 import b64decode
from binascii import Error as Base64Error
from collections import OrderedDict
from dataclasses import dataclass, field
from http import HTTPStatus
import json
import re
from threading import Lock
import time
from urllib.request import Request, urlopen
from uuid import uuid4

from qwen4_controls import LogitControls
from qwen4_runtime import Sampling

THINK_OPEN, THINK_CLOSE = "<think>", "</think>"
TOOL_OPEN, TOOL_CLOSE = "<tool_call>", "</tool_call>"
TOOL_CALL = re.compile(r"<tool_call>\r?\n<function=(?P<name>.*?)>\r?\n(?P<body>.*?)</function>\r?\n</tool_call>",
                       re.DOTALL)
PARAMETER = re.compile(r"(?:^|\r?\n)<parameter=(?P<key>.*?)>\r?\n(?P<value>.*?)\r?\n</parameter>", re.DOTALL)
EFFORTS = {"none": "off", "minimal": "off", "low": "low", "medium": "high", "high": "high", "xhigh": "xhigh"}
MAX_IMAGE_BYTES = 20 * 2**20


class ApiError(ValueError):
    def __init__(self, message, status=HTTPStatus.BAD_REQUEST, *, type="invalid_request_error",
                 param=None, code=None):
        super().__init__(message)
        self.status, self.type, self.param, self.code = status, type, param, code

    def body(self):
        return {"error": {"message": str(self), "type": self.type, "param": self.param, "code": self.code}}


def unsupported(param, detail=None):
    return ApiError(detail or f"{param} is not supported by this server", param=param, code="unsupported_parameter")


def new_id(prefix):
    return f"{prefix}{uuid4().hex}"


# ---------------------------------------------------------------- field checks

def field_value(payload, name, kinds, default=None, *, check=None, message=None):
    value = payload.get(name, default)
    if value is None:
        return default
    if isinstance(value, bool) and bool not in (kinds if isinstance(kinds, tuple) else (kinds,)):
        raise ApiError(f"{name} has an invalid type", param=name, code="invalid_type")
    if not isinstance(value, kinds):
        raise ApiError(f"{name} has an invalid type", param=name, code="invalid_type")
    if check is not None and not check(value):
        raise ApiError(message or f"{name} is out of range", param=name, code="invalid_value")
    return value


NUMBER = (int, float)


def sampling_fields(payload, defaults, *, top_logprobs_limit=20):
    temperature = field_value(payload, "temperature", NUMBER, defaults.temperature,
                              check=lambda v: 0 <= v <= 2, message="temperature must be between 0 and 2")
    top_p = field_value(payload, "top_p", NUMBER, defaults.top_p,
                        check=lambda v: 0 < v <= 1, message="top_p must be greater than 0 and at most 1")
    top_k = field_value(payload, "top_k", int, defaults.top_k, check=lambda v: v >= -1)
    seed = field_value(payload, "seed", int, defaults.seed)
    return Sampling(float(temperature), 0 if top_k == -1 else top_k, float(top_p), seed)


def penalty_fields(payload):
    values = {}
    for name in ("presence_penalty", "frequency_penalty"):
        values[name] = float(field_value(payload, name, NUMBER, 0.0, check=lambda v: -2 <= v <= 2,
                                         message=f"{name} must be between -2 and 2"))
    bias = payload.get("logit_bias") or {}
    if not isinstance(bias, dict):
        raise ApiError("logit_bias must be an object", param="logit_bias", code="invalid_type")
    parsed = {}
    for key, value in bias.items():
        try:
            token = int(key)
        except (TypeError, ValueError):
            raise ApiError("logit_bias keys must be token IDs", param="logit_bias") from None
        if isinstance(value, bool) or not isinstance(value, NUMBER) or not -100 <= value <= 100:
            raise ApiError("logit_bias values must be between -100 and 100", param="logit_bias")
        parsed[token] = float(value)
    return parsed, values["presence_penalty"], values["frequency_penalty"]


def stop_field(payload):
    stops = payload.get("stop")
    if stops is None:
        return []
    if isinstance(stops, str):
        stops = [stops]
    if not isinstance(stops, list) or any(not isinstance(s, str) for s in stops) or len(stops) > 16:
        raise ApiError("stop must be a string or a list of up to 16 strings", param="stop")
    return [s for s in stops if s]


# ---------------------------------------------------------------- images and messages

def fetch_image(url, param):
    if not isinstance(url, str):
        raise ApiError("image URL must be a string", param=param)
    if url.startswith("data:"):
        header, comma, data = url.partition(",")
        if not comma or not header.startswith("data:image/") or not header.endswith(";base64"):
            raise ApiError("image data URLs must be base64-encoded images", param=param)
        try:
            return b64decode(data, validate=True)
        except (ValueError, Base64Error):
            raise ApiError("invalid base64 image data", param=param) from None
    if url.startswith(("http://", "https://")):
        try:
            with urlopen(Request(url, headers={"User-Agent": "kiloarc"}), timeout=20) as response:
                data = response.read(MAX_IMAGE_BYTES + 1)
        except OSError as error:
            raise ApiError(f"cannot download image: {error}", param=param, code="invalid_image_url") from None
        if len(data) > MAX_IMAGE_BYTES:
            raise ApiError("image is larger than 20 MB", param=param)
        return data
    raise ApiError("image URL must be a data URL or an http(s) URL", param=param)


def text_of(content, param):
    """Flatten text-only content (tool results, system prompts) to a string."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, dict) and part.get("type") in ("text", "input_text", "output_text") \
                    and isinstance(part.get("text"), str):
                parts.append(part["text"])
            else:
                raise ApiError("only text content is supported here", param=param)
        return "".join(parts)
    if content is None:
        return ""
    raise ApiError("message content must be a string or an array of parts", param=param)


def parse_arguments(arguments, param):
    if isinstance(arguments, dict):
        return arguments
    if isinstance(arguments, str):
        try:
            value = json.loads(arguments) if arguments.strip() else {}
        except json.JSONDecodeError:
            raise ApiError("tool call arguments must be a JSON object", param=param) from None
        if isinstance(value, dict):
            return value
    raise ApiError("tool call arguments must be a JSON object", param=param)


def chat_messages(messages):
    """Normalise OpenAI chat messages for the checkpoint template; return messages and image bytes."""
    if not isinstance(messages, list) or not messages:
        raise ApiError("messages must be a non-empty array", param="messages")
    normalized, images = [], []
    for i, message in enumerate(messages):
        param = f"messages[{i}]"
        if not isinstance(message, dict):
            raise ApiError("each message must be an object", param=param)
        role = message.get("role")
        if role == "developer":
            role = "system"
        content = message.get("content")
        if role in ("system", "tool"):
            entry = {"role": role, "content": text_of(content, param + ".content")}
            if role == "tool":
                call_id = message.get("tool_call_id")
                if not isinstance(call_id, str):
                    raise ApiError("tool messages need a tool_call_id", param=param + ".tool_call_id")
                entry["tool_call_id"] = call_id
        elif role == "user":
            if isinstance(content, list):
                parts = []
                for j, part in enumerate(content):
                    kind = part.get("type") if isinstance(part, dict) else None
                    if kind == "text" and isinstance(part.get("text"), str):
                        parts.append({"type": "text", "text": part["text"]})
                    elif kind == "image_url":
                        image = part.get("image_url")
                        url = image.get("url") if isinstance(image, dict) else image
                        images.append(fetch_image(url, f"{param}.content[{j}].image_url"))
                        parts.append({"type": "image"})
                    elif kind in ("input_audio", "file", "video_url"):
                        raise unsupported(f"{param}.content[{j}]", f"{kind} content is not supported")
                    else:
                        raise ApiError("unknown content part", param=f"{param}.content[{j}]")
                entry = {"role": "user", "content": parts}
            else:
                entry = {"role": "user", "content": text_of(content, param + ".content")}
        elif role == "assistant":
            if isinstance(content, list):
                content = "".join(p.get("text", "") if p.get("type") in ("text", "output_text") else
                                  p.get("refusal", "") for p in content if isinstance(p, dict))
            entry = {"role": "assistant", "content": content or ""}
            reasoning = message.get("reasoning_content", message.get("reasoning"))
            if isinstance(reasoning, str) and reasoning:
                entry["reasoning_content"] = reasoning
            calls = message.get("tool_calls")
            if calls:
                if not isinstance(calls, list):
                    raise ApiError("tool_calls must be an array", param=param + ".tool_calls")
                entry["tool_calls"] = []
                for j, call in enumerate(calls):
                    function = call.get("function") if isinstance(call, dict) else None
                    if not isinstance(function, dict) or not isinstance(function.get("name"), str):
                        raise ApiError("each tool call needs a function name", param=f"{param}.tool_calls[{j}]")
                    entry["tool_calls"].append({
                        "id": call.get("id"), "type": "function",
                        "function": {"name": function["name"],
                                     "arguments": parse_arguments(function.get("arguments"),
                                                                  f"{param}.tool_calls[{j}].function.arguments")}})
        elif role == "function":
            raise unsupported(param + ".role", "the legacy function role is not supported; use tool")
        else:
            raise ApiError("unknown message role", param=param + ".role")
        normalized.append(entry)
    return normalized, images


def chat_tools(tools, param="tools"):
    if tools is None:
        return None
    if not isinstance(tools, list):
        raise ApiError("tools must be an array", param=param)
    result = []
    for i, tool in enumerate(tools):
        function = tool.get("function") if isinstance(tool, dict) else None
        if not isinstance(tool, dict) or tool.get("type") != "function" or not isinstance(function, dict):
            raise unsupported(f"{param}[{i}]", "only function tools are supported")
        name = function.get("name")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z0-9_.\-]{1,64}", name):
            raise ApiError("tool names must be 1-64 letters, digits, underscores, dots or dashes",
                           param=f"{param}[{i}].function.name")
        entry = {"name": name}
        if isinstance(function.get("description"), str):
            entry["description"] = function["description"]
        parameters = function.get("parameters")
        entry["parameters"] = parameters if isinstance(parameters, dict) else {"type": "object", "properties": {}}
        if function.get("strict") is True:
            entry["strict"] = True
        result.append({"type": "function", "function": entry})
    return result or None


def tool_choice_mode(choice, tools, param="tool_choice"):
    """Return (mode, name) where mode is none, auto, required or function."""
    if choice is None:
        return ("auto" if tools else "none"), None
    if isinstance(choice, str):
        if choice not in ("none", "auto", "required"):
            raise ApiError("tool_choice must be none, auto, required or a function", param=param)
        if choice != "none" and not tools:
            raise ApiError("tool_choice requires tools", param=param)
        return choice, None
    if isinstance(choice, dict):
        name = (choice.get("function") or {}).get("name") if "function" in choice else choice.get("name")
        if choice.get("type") != "function" or not isinstance(name, str):
            raise ApiError("tool_choice must name a function", param=param)
        if not tools or name not in {t["function"]["name"] for t in tools}:
            raise ApiError(f"tool_choice names an unknown function {name!r}", param=param)
        return "function", name
    raise ApiError("invalid tool_choice", param=param)


def reasoning_effort(value, default, param="reasoning_effort"):
    if value is None:
        return default
    if value not in EFFORTS:
        raise ApiError("reasoning effort must be none, minimal, low, medium, high or xhigh", param=param)
    return EFFORTS[value]


# ---------------------------------------------------------------- output parsing

class TokenText:
    """Token strings and UTF-8 bytes for log-probability reports."""
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        visible = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
        codes = visible[:]
        extra = 0
        for b in range(256):
            if b not in visible:
                visible.append(b)
                codes.append(256 + extra)
                extra += 1
        self.byte_of = {chr(c): b for b, c in zip(visible, codes)}
        self.special = set(tokenizer.all_special_ids)

    def bytes(self, token):
        piece = self.tokenizer.convert_ids_to_tokens(token)
        if piece is None:
            return b""
        if token in self.special or any(ch not in self.byte_of for ch in piece):
            return piece.encode("utf-8")
        return bytes(self.byte_of[ch] for ch in piece)

    def text(self, token):
        return self.bytes(token).decode("utf-8", errors="replace")


# Tokens whose text can still change with the next token: a character split over tokens spans a few of them.
SETTLE_TOKENS = 32
SETTLE_TRIES = 8


class AssistantParser:
    """Split generated IDs into reasoning, content and tool calls as they arrive."""
    def __init__(self, tokenizer, *, thinking, tools, stops=(), prefix=()):
        self.tokenizer = tokenizer
        ids = lambda tag: tokenizer.convert_tokens_to_ids(tag)
        self.think_close, self.tool_open, self.tool_close = ids(THINK_CLOSE), ids(TOOL_OPEN), ids(TOOL_CLOSE)
        self.think_open = ids(THINK_OPEN)
        self.state = "reasoning" if thinking else "content"
        self.tools = tools
        self.stops = tuple(stops)
        # A stop string may begin up to this many characters before the text decoded at a step.
        self.reach = max((len(stop) for stop in self.stops), default=1) - 1
        self.segment, self.emitted = [], ""
        self.settled, self.before = 0, ""
        self.parts = {"reasoning": [], "content": []}
        self.calls = []
        self.reasoning_tokens = 0
        self.stopped = False
        self.tool_ids = []
        for token in prefix:
            self.feed(token)

    def _decode(self, ids, special=False):
        return self.tokenizer.decode(ids, skip_special_tokens=not special, clean_up_tokenization_spaces=False)

    @property
    def reasoning(self):
        return self._joined("reasoning")

    @property
    def content(self):
        return self._joined("content")

    def _joined(self, kind):
        parts = self.parts[kind]
        if len(parts) > 1:
            parts[:] = ["".join(parts)]
        return parts[0] if parts else ""

    def _settle(self):
        """Fix the text of all but the last SETTLE_TOKENS tokens of the segment, so that a step decodes a bounded
        number of tokens however long the segment grows. Only text that was already emitted is fixed, and only at
        a point where decoding the two sides separately gives the same text."""
        tail = self.segment[self.settled:]
        if len(tail) < 2 * SETTLE_TOKENS or len(tail) % SETTLE_TOKENS:
            return
        whole = self._decode(tail)
        # A character split over tokens ends within a few tokens: try the points just before as well.
        for count in range(len(tail) - SETTLE_TOKENS, len(tail) - SETTLE_TOKENS - SETTLE_TRIES, -1):
            head = self._decode(tail[:count])
            if (not head.endswith("�") and self.emitted.startswith(head)
                    and head + self._decode(tail[count:]) == whole):
                self.settled += count
                self.emitted = self.emitted[len(head):]
                if self.reach:
                    self.before = (self.before + head)[-self.reach:]
                return

    def _delta(self, final=False):
        if not final:
            self._settle()
        # ``text`` is what follows the settled tokens; ``before`` is the end of their text.
        text = self._decode(self.segment[self.settled:])
        stops = self.stops if self.state == "content" else ()
        if stops:
            whole = self.before + text
            cut = min((p for s in stops if (p := whole.find(s)) >= 0), default=-1)
            if cut >= 0:
                self.stopped, final = True, True
                if cut < len(self.before):
                    return ""
                text = text[:cut - len(self.before)]
        if not final:
            text = text.rstrip("�")
            if stops:
                whole = self.before + text
                keep = max((n for s in stops for n in range(1, min(len(s), len(whole)+1))
                            if whole.endswith(s[:n])), default=0)
                if keep > len(text):
                    return ""
                if keep:
                    text = text[:-keep]
        if not text.startswith(self.emitted):
            return ""
        part, self.emitted = text[len(self.emitted):], text
        return part

    def _close_segment(self):
        events = []
        part = self._delta(final=True)
        if part:
            events.append((self.state, part))
            self._store(self.state, part)
        self.segment, self.emitted = [], ""
        self.settled, self.before = 0, ""
        return events

    def _store(self, kind, text):
        self.parts[kind].append(text)

    def feed(self, token):
        if self.stopped:
            return []
        if self.state == "reasoning":
            self.reasoning_tokens += 1
            if token == self.think_close:
                events = self._close_segment()
                self.state = "content"
                return events
            self.segment.append(token)
        elif self.state == "content":
            if token == self.tool_open and self.tools:
                events = self._close_segment()
                self.state, self.tool_ids = "tool", []
                return events
            if token == self.think_open and not self.segment and not self.parts["content"]:
                return []
            self.segment.append(token)
        elif self.state == "tool":
            if token == self.tool_close:
                self.state = "after_tool"
                return self._finish_call()
            self.tool_ids.append(token)
            return []
        elif self.state == "after_tool":
            if token == self.tool_open:
                self.state, self.tool_ids = "tool", []
            return []
        part = self._delta()
        if part:
            self._store(self.state, part)
            return [(self.state, part)]
        return []

    def _finish_call(self):
        raw = TOOL_OPEN + self._decode(self.tool_ids, special=True) + TOOL_CLOSE
        match = TOOL_CALL.fullmatch(raw)
        if match is None:
            self._store("content", raw)
            return [("content", raw)]
        arguments = {}
        for parameter in PARAMETER.finditer(match.group("body")):
            try:
                arguments[parameter.group("key")] = json.loads(parameter.group("value"))
            except (json.JSONDecodeError, ValueError):
                arguments[parameter.group("key")] = parameter.group("value")
        call = {"id": new_id("call_")[:29], "name": match.group("name"),
                "arguments": json.dumps(arguments, ensure_ascii=False)}
        self.calls.append(call)
        return [("tool_call", call)]

    def finish(self):
        if self.state in ("reasoning", "content"):
            return self._close_segment()
        if self.state == "tool":
            raw = TOOL_OPEN + self._decode(self.tool_ids, special=True)
            self._store("content", raw)
            return [("content", raw)]
        return []


# ---------------------------------------------------------------- generation

@dataclass
class Prompt:
    ids: list
    visual: object = None
    thinking: bool = False
    tools: list | None = None
    prefix: list = field(default_factory=list)


@dataclass
class Generated:
    parser: AssistantParser
    tokens: list
    logprobs: list | None
    record: dict

    @property
    def finish_reason(self):
        if self.parser.calls:
            return "tool_calls"
        return "length" if self.record["stop_reason"] == "length" else "stop"


class Api:
    """Shared state for the OpenAI endpoints of one server."""
    def __init__(self, server, *, model_name, effort="off", defaults=None, max_tokens=None):
        self.server = server
        self.engine = server.engine
        self.model_name = model_name
        self.created = int(time.time())
        self.effort = effort
        self.defaults = defaults or self._generation_defaults()
        self.max_tokens = max_tokens
        self.token_text = TokenText(self.engine.tokenizer)
        self.grammar = None
        self.tool_compiler = None
        self.grammar_lock = Lock()
        self.grammars = OrderedDict()
        self.responses = OrderedDict()
        self.responses_lock = Lock()

    def _generation_defaults(self):
        path = self.engine.source.root / "generation_config.json"
        config = json.loads(path.read_text()) if path.is_file() else {}
        return Sampling(float(config.get("temperature", 1.0)), int(config.get("top_k", 0) or 0),
                        float(config.get("top_p", 1.0)))

    # ---- models

    def model_card(self):
        return {"id": self.model_name, "object": "model", "created": self.created, "owned_by": "kiloarc",
                "max_model_len": self.engine.capacity}

    def models(self):
        return {"object": "list", "data": [self.model_card()]}

    def check_model(self, payload, required=True):
        name = payload.get("model")
        if name is None and not required:
            return
        if not isinstance(name, str):
            raise ApiError("you must provide a model parameter", param="model", code="missing_model")
        if name != self.model_name:
            raise ApiError(f"The model `{name}` does not exist", HTTPStatus.NOT_FOUND,
                           type="invalid_request_error", param="model", code="model_not_found")

    # ---- grammars

    def _compiler(self):
        with self.grammar_lock:
            if self.grammar is None:
                try:
                    import xgrammar
                except ImportError:
                    raise ApiError("structured output needs the xgrammar package (pip install xgrammar)",
                                   HTTPStatus.NOT_IMPLEMENTED, type="server_error") from None
                info = xgrammar.TokenizerInfo.from_huggingface(
                    self.engine.tokenizer, vocab_size=self.engine.model.config.vocab_size,
                    stop_token_ids=sorted(self.engine.eos))
                self.grammar = (xgrammar, xgrammar.GrammarCompiler(info))
            return self.grammar

    def matcher(self, kind, schema=None, strict=True, param="response_format"):
        xgrammar, compiler = self._compiler()
        key = json.dumps([kind, schema, strict], sort_keys=True)
        with self.grammar_lock:
            compiled = self.grammars.get(key)
        if compiled is None:
            try:
                compiled = (compiler.compile_builtin_json_grammar() if kind == "json_object" else
                            compiler.compile_json_schema(json.dumps(schema), strict_mode=bool(strict)))
            except Exception as error:  # xgrammar raises several error types
                raise ApiError(f"invalid JSON schema: {error}", param=param) from None
            with self.grammar_lock:
                self.grammars[key] = compiled
                while len(self.grammars) > 64:
                    self.grammars.popitem(last=False)
        return xgrammar.GrammarMatcher(compiled)

    def tool_matcher(self, tools, mode, name):
        """Constrain a tool call to the template markup and each function's parameter schema.

        Forced calls (required or a named function) are always constrained; with auto, only
        functions declared ``strict``. The grammar ends at ``</tool_call>``.
        """
        if not tools or mode == "none":
            return None, None
        if mode == "auto":
            tools = [t for t in tools if t["function"].get("strict")]
            if not tools:
                return None, None
        xgrammar, _ = self._compiler()
        Grammar = xgrammar.Grammar
        tokenizer = self.engine.tokenizer
        with self.grammar_lock:
            if self.tool_compiler is None:
                info = xgrammar.TokenizerInfo.from_huggingface(
                    tokenizer, vocab_size=self.engine.model.config.vocab_size,
                    stop_token_ids=[tokenizer.convert_tokens_to_ids(TOOL_CLOSE)])
                self.tool_compiler = xgrammar.GrammarCompiler(info)
        literal = lambda text: Grammar.from_ebnf("root ::= " + json.dumps(text, ensure_ascii=False))
        empty = Grammar.from_ebnf('root ::= ""')

        def value(spec):
            spec = spec if isinstance(spec, dict) else {}
            if spec.get("type") == "string" and "enum" not in spec:
                return Grammar.from_ebnf("root ::= [^\\n]*")
            if spec.get("type") == "string":
                return Grammar.union(*(literal(str(v)) for v in spec["enum"]))
            return Grammar.from_json_schema(json.dumps(spec), any_whitespace=False)

        def call(tool, named):
            schema = tool["function"].get("parameters") or {}
            props = schema.get("properties") or {}
            required = [k for k in schema.get("required") or [] if k in props]
            parts = [literal(tool["function"]["name"] + ">\n")] if named else []
            for key in required + [k for k in props if k not in required]:
                part = Grammar.concat(literal(f"<parameter={key}>\n"), value(props[key]), literal("\n</parameter>\n"))
                parts.append(part if key in required else Grammar.union(part, empty))
            parts.append(literal("</function>\n"))
            return Grammar.concat(*parts) if len(parts) > 1 else parts[0]

        if mode == "function":
            grammar = call(next(t for t in tools if t["function"]["name"] == name), False)
        else:
            choices = [call(t, True) for t in tools]
            grammar = choices[0] if len(choices) == 1 else Grammar.union(*choices)
            if mode == "auto":
                grammar = Grammar.concat(literal("\n<function="), grammar)
        try:
            compiled = self.tool_compiler.compile_grammar(grammar)
        except Exception as error:
            raise ApiError(f"cannot build a grammar for the tool schemas: {error}", param="tools") from None
        wait = tokenizer.convert_tokens_to_ids(TOOL_OPEN) if mode == "auto" else None
        return xgrammar.GrammarMatcher(compiled), wait

    def response_format(self, value, param="response_format"):
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ApiError("response_format must be an object", param=param)
        kind = value.get("type")
        if kind == "text":
            return None
        if kind == "json_object":
            return self.matcher("json_object", param=param)
        if kind == "json_schema":
            spec = value.get("json_schema", value)
            schema = spec.get("schema") if isinstance(spec, dict) else None
            if not isinstance(schema, dict):
                raise ApiError("json_schema.schema must be an object", param=param)
            return self.matcher("json_schema", schema, spec.get("strict", True), param=param)
        raise ApiError("response_format.type must be text, json_object or json_schema", param=param)

    # ---- prompts

    def chat_prompt(self, messages, images, *, tools, mode, name, effort):
        tokenizer = self.engine.tokenizer
        prefix = []
        if mode in ("required", "function"):
            # Forcing the call keeps the template's protocol: the reply starts inside a tool call.
            effort = "off"
            text = TOOL_OPEN + "\n<function=" + (f"{name}>\n" if mode == "function" else "")
            prefix = tokenizer.encode(text, add_special_tokens=False)
        prompt_tools = tools if mode != "none" else None
        try:
            if images:
                visual = self.engine.vision_prompt(messages, images, tools=prompt_tools, effort=effort, suffix=prefix)
                ids = visual.ids
            else:
                visual = None
                ids = self.engine.chat(messages, tools=prompt_tools, effort=effort, suffix=prefix)
        except ApiError:
            raise
        except Exception as error:
            raise ApiError(f"cannot render the conversation: {error}", param="messages") from None
        return Prompt(ids, visual, effort not in (None, "off"), prompt_tools, prefix)

    def limit(self, requested, prompt_ids, param, default=None):
        room = self.engine.capacity - len(prompt_ids) + 1
        if room < 1:
            raise ApiError(f"This model's maximum context length is {self.engine.capacity} tokens, but the "
                           f"prompt has {len(prompt_ids)} tokens", param="messages", code="context_length_exceeded")
        if requested is None:
            requested = default if default is not None else (self.max_tokens or room)
        if requested > room:
            raise ApiError(f"This model's maximum context length is {self.engine.capacity} tokens. The prompt has "
                           f"{len(prompt_ids)} tokens and {param} is {requested}", param=param,
                           code="context_length_exceeded")
        return min(requested, room)

    # ---- running one choice

    def generate(self, session, prompt, limit, sampling, *, controls, stops, parse_tools, on_event=None):
        """Run one completion; ``on_event(kind, value, logprobs)`` streams parser events.

        ``logprobs`` lists (token, (logprob, top values, top IDs)) for the tokens behind the event,
        or None when the request did not ask for log-probabilities.
        """
        parser = AssistantParser(self.engine.tokenizer, thinking=prompt.thinking, tools=parse_tools,
                                 stops=stops, prefix=prompt.prefix)
        tokens = []
        pending = []
        live = session.token_logprobs if controls is not None and controls.logprobs else None

        def details():
            nonlocal pending
            if live is None:
                pending = []
                return None
            result = [(tokens[i], live[i]) for i in pending if i < len(live)]
            pending = []
            return result

        generator = session.generate(prompt.ids, limit, sampling, visual=prompt.visual, controls=controls,
                                     raw=True, stop_check=lambda _: parser.stopped)
        while True:
            try:
                token = next(generator)
            except StopIteration as finished:
                record = finished.value
                break
            tokens.append(token)
            pending.append(len(tokens) - 1)
            live = session.token_logprobs if live is not None else None
            events = parser.feed(token)
            if on_event is not None and events:
                for kind, value in events:
                    on_event(kind, value, details())
        if parser.stopped:
            record["stop_reason"] = "stop"
        events = parser.finish()
        if on_event is not None:
            for kind, value in events:
                on_event(kind, value, details())
        return Generated(parser, tokens, record.get("logprobs"), record)

    def controls(self, *, logit_bias=None, presence=0.0, frequency=0.0, matcher=None, thinking=False,
                 logprobs=False, tool=(None, None)):
        tool_matcher, tool_wait = tool
        if tool_matcher is not None and (matcher is None or tool_wait is None):
            # A forced tool call replaces any response format; with auto the response format wins.
            return LogitControls(logit_bias or {}, presence, frequency, tool_matcher, tool_wait, logprobs)
        wait = self.engine.tokenizer.convert_tokens_to_ids(THINK_CLOSE) if thinking and matcher is not None else None
        return LogitControls(logit_bias or {}, presence, frequency, matcher, wait, logprobs)

    # ---- log-probabilities

    def chat_logprobs(self, tokens, logprobs, indices, top):
        return self.logprob_content([(tokens[i], logprobs[i]) for i in indices], top)

    def logprob_content(self, pairs, top):
        content = []
        for token, (lp, values, ids) in pairs:
            content.append({"token": self.token_text.text(token), "logprob": lp,
                            "bytes": list(self.token_text.bytes(token)),
                            "top_logprobs": [{"token": self.token_text.text(t), "logprob": v,
                                              "bytes": list(self.token_text.bytes(t))}
                                             for t, v in zip(ids[:top], values[:top])]})
        return content

    # ---- responses store

    def store(self, response, messages, root):
        with self.responses_lock:
            self.responses[response["id"]] = (response, messages, root)
            while len(self.responses) > 256:
                self.responses.popitem(last=False)

    def stored(self, response_id):
        with self.responses_lock:
            item = self.responses.get(response_id)
        if item is None:
            raise ApiError(f"No response found with id '{response_id}'", HTTPStatus.NOT_FOUND,
                           param="response_id", code="not_found")
        return item

    def delete(self, response_id):
        with self.responses_lock:
            if self.responses.pop(response_id, None) is None:
                raise ApiError(f"No response found with id '{response_id}'", HTTPStatus.NOT_FOUND,
                               param="response_id", code="not_found")
        return {"id": response_id, "object": "response", "deleted": True}


def usage(prompt_tokens, completion_tokens, cached=0, reasoning=0):
    return {"prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached},
            "completion_tokens_details": {"reasoning_tokens": reasoning}}


def chat_message(parser):
    message = {"role": "assistant", "content": parser.content if parser.content or not parser.calls else None}
    if parser.reasoning:
        message["reasoning_content"] = parser.reasoning
    if parser.calls:
        message["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": c["arguments"]}}
                                 for c in parser.calls]
    return message
