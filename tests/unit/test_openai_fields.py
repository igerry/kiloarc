"""Request validation of the OpenAI-compatible API (no model needed)."""
import base64

import pytest

import qwen4_openai as api
from qwen4_runtime import Sampling

DEFAULTS = Sampling(0.6, 20, 0.95, None)


def error_of(call, *args, **kwargs):
    with pytest.raises(api.ApiError) as caught:
        call(*args, **kwargs)
    return caught.value


def test_error_body_has_the_openai_shape():
    body = api.unsupported("audio").body()
    assert body == {"error": {"message": "audio is not supported by this server",
                              "type": "invalid_request_error", "param": "audio",
                              "code": "unsupported_parameter"}}


def test_sampling_uses_the_defaults_for_missing_fields():
    assert api.sampling_fields({}, DEFAULTS) == DEFAULTS
    assert api.sampling_fields({"temperature": None}, DEFAULTS).temperature == 0.6


def test_sampling_reads_fields_and_maps_top_k_minus_one_to_off():
    got = api.sampling_fields({"temperature": 0, "top_p": 0.5, "top_k": -1, "seed": 7}, DEFAULTS)
    assert got == Sampling(0.0, 0, 0.5, 7)


@pytest.mark.parametrize("payload, param", [
    ({"temperature": 2.5}, "temperature"),
    ({"temperature": "hot"}, "temperature"),
    ({"temperature": True}, "temperature"),
    ({"top_p": 0}, "top_p"),
    ({"top_k": -2}, "top_k"),
    ({"seed": 1.5}, "seed"),
])
def test_sampling_rejects_bad_values(payload, param):
    assert error_of(api.sampling_fields, payload, DEFAULTS).param == param


def test_penalties_and_logit_bias():
    bias, presence, frequency = api.penalty_fields(
        {"logit_bias": {"42": -100, "7": 5.5}, "presence_penalty": 1, "frequency_penalty": -0.5})
    assert bias == {42: -100.0, 7: 5.5} and presence == 1.0 and frequency == -0.5
    assert api.penalty_fields({}) == ({}, 0.0, 0.0)


@pytest.mark.parametrize("payload, param", [
    ({"presence_penalty": 3}, "presence_penalty"),
    ({"frequency_penalty": -2.1}, "frequency_penalty"),
    ({"logit_bias": [1, 2]}, "logit_bias"),
    ({"logit_bias": {"token": 1}}, "logit_bias"),
    ({"logit_bias": {"1": 101}}, "logit_bias"),
    ({"logit_bias": {"1": True}}, "logit_bias"),
])
def test_penalties_reject_bad_values(payload, param):
    assert error_of(api.penalty_fields, payload).param == param


def test_stop_accepts_a_string_or_a_list_and_drops_empty_strings():
    assert api.stop_field({}) == []
    assert api.stop_field({"stop": "END"}) == ["END"]
    assert api.stop_field({"stop": ["a", "", "b"]}) == ["a", "b"]


@pytest.mark.parametrize("stop", [5, ["a", 1], ["x"] * 17])
def test_stop_rejects_bad_values(stop):
    assert error_of(api.stop_field, {"stop": stop}).param == "stop"


def test_images_from_data_urls():
    data = b"\x89PNG not really"
    url = "data:image/png;base64," + base64.b64encode(data).decode()
    assert api.fetch_image(url, "p") == data


@pytest.mark.parametrize("url", [
    "data:text/plain;base64,aGk=",
    "data:image/png,raw",
    "data:image/png;base64,***",
    "ftp://example.com/a.png",
    42,
])
def test_images_reject_other_urls(url):
    assert error_of(api.fetch_image, url, "image").param == "image"


def test_messages_are_normalised_for_the_template():
    png = "data:image/png;base64," + base64.b64encode(b"img").decode()
    messages, images = api.chat_messages([
        {"role": "developer", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "What is this?"},
                                     {"type": "image_url", "image_url": {"url": png}}]},
        {"role": "assistant", "content": None, "reasoning_content": "hm",
         "tool_calls": [{"id": "c1", "type": "function",
                         "function": {"name": "look", "arguments": '{"zoom": 2}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": [{"type": "text", "text": "a cat"}]},
    ])
    assert images == [b"img"]
    assert messages == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": [{"type": "text", "text": "What is this?"}, {"type": "image"}]},
        {"role": "assistant", "content": "", "reasoning_content": "hm",
         "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "look", "arguments": {"zoom": 2}}}]},
        {"role": "tool", "content": "a cat", "tool_call_id": "c1"},
    ]


@pytest.mark.parametrize("messages, param, code", [
    ([], "messages", None),
    ([{"role": "tool", "content": "x"}], "messages[0].tool_call_id", None),
    ([{"role": "function", "content": "x"}], "messages[0].role", "unsupported_parameter"),
    ([{"role": "robot", "content": "x"}], "messages[0].role", None),
    ([{"role": "user", "content": [{"type": "input_audio"}]}], "messages[0].content[0]", "unsupported_parameter"),
    ([{"role": "assistant", "tool_calls": [{"function": {"name": "f", "arguments": "[1]"}}]}],
     "messages[0].tool_calls[0].function.arguments", None),
])
def test_messages_reject_what_the_api_does_not_allow(messages, param, code):
    error = error_of(api.chat_messages, messages)
    assert (error.param, error.code) == (param, code)


def test_tools_and_tool_choice():
    tools = api.chat_tools([{"type": "function", "function": {"name": "get_weather", "strict": True}}])
    assert tools == [{"type": "function", "function": {
        "name": "get_weather", "parameters": {"type": "object", "properties": {}}, "strict": True}}]
    assert api.chat_tools(None) is None
    assert api.tool_choice_mode(None, tools) == ("auto", None)
    assert api.tool_choice_mode(None, None) == ("none", None)
    assert api.tool_choice_mode("required", tools) == ("required", None)
    assert api.tool_choice_mode({"type": "function", "function": {"name": "get_weather"}}, tools) \
        == ("function", "get_weather")
    assert api.tool_choice_mode({"type": "function", "name": "get_weather"}, tools) == ("function", "get_weather")


@pytest.mark.parametrize("call, args", [
    (api.chat_tools, ([{"type": "web_search"}],)),
    (api.chat_tools, ([{"type": "function", "function": {"name": "bad name"}}],)),
    (api.tool_choice_mode, ("always", [])),
    (api.tool_choice_mode, ("required", None)),
    (api.tool_choice_mode, ({"type": "function", "function": {"name": "other"}}, [])),
])
def test_tools_reject_bad_values(call, args):
    error_of(call, *args)


def test_reasoning_effort_levels():
    assert api.reasoning_effort(None, "off") == "off"
    assert [api.reasoning_effort(v, "off") for v in ("none", "minimal", "low", "medium", "high", "xhigh")] \
        == ["off", "off", "low", "high", "high", "xhigh"]
    assert error_of(api.reasoning_effort, "max", "off").param == "reasoning_effort"


def test_usage_object():
    assert api.usage(10, 5, cached=4, reasoning=2) == {
        "prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15,
        "prompt_tokens_details": {"cached_tokens": 4},
        "completion_tokens_details": {"reasoning_tokens": 2}}
