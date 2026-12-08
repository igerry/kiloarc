"""The HTTP server through the official OpenAI Python SDK: every endpoint and parameter we support."""
import base64
import io
import json

import pytest

openai = pytest.importorskip("openai")

WEATHER = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
ASK = [{"role": "user", "content": "What is the weather in Paris right now? Use the tool."}]


@pytest.fixture(scope="module")
def client(server):
    return openai.OpenAI(base_url=server.url, api_key="none", max_retries=0, timeout=600)


@pytest.fixture(scope="module")
def model(client):
    return client.models.list().data[0].id


@pytest.fixture(scope="module")
def tokenizer(weights, server):
    from transformers import AutoTokenizer
    from conftest import weights_root
    root = weights_root(weights)
    compatible = root / "tokenizer-compat"
    return AutoTokenizer.from_pretrained(compatible if (compatible / "tokenizer.json").is_file() else root)


def test_models(client, model):
    assert model == "Qwen4-35B-A3B" and client.models.retrieve(model).id == model


def test_chat_greedy(client, model):
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Reply with exactly: hello"}],
                                       temperature=0, max_tokens=8)
    c = r.choices[0]
    assert c.message.role == "assistant" and c.message.content and r.usage.total_tokens > 0
    assert r.object == "chat.completion" and r.id.startswith("chatcmpl-")


def test_chat_default_sampling_with_system_and_developer_messages(client, model):
    r = client.chat.completions.create(model=model, max_completion_tokens=16, messages=[
        {"role": "system", "content": "You are terse."}, {"role": "developer", "content": "Answer in French."},
        {"role": "user", "content": "Say good morning."}])
    assert r.choices[0].message.content


def test_chat_stream_with_usage(client, model):
    chunks = list(client.chat.completions.create(
        model=model, messages=[{"role": "user", "content": "Count to five."}], temperature=0, max_tokens=24,
        stream=True, stream_options={"include_usage": True}))
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[-1].usage is not None and chunks[-1].choices == []
    assert "".join(ch.choices[0].delta.content or "" for ch in chunks if ch.choices)


def test_chat_n_with_seed(client, model):
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Name a colour."}],
                                       n=2, temperature=1.0, seed=5, max_tokens=8)
    again = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Name a colour."}],
                                           n=2, temperature=1.0, seed=5, max_tokens=8)
    assert [c.index for c in r.choices] == [0, 1]
    assert [c.message.content for c in r.choices] == [c.message.content for c in again.choices]


def test_chat_stop(client, model):
    r = client.chat.completions.create(model=model, temperature=0, max_tokens=40, stop=["5"],
                                       messages=[{"role": "user", "content": "Count from 1 to 10, comma separated."}])
    assert "5" not in r.choices[0].message.content and r.choices[0].finish_reason == "stop"


def test_chat_logprobs(client, model):
    r = client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say yes."}],
                                       temperature=0, max_tokens=4, logprobs=True, top_logprobs=3)
    content = r.choices[0].logprobs.content
    assert content and len(content[0].top_logprobs) == 3 and content[0].logprob <= 0
    chunks = list(client.chat.completions.create(model=model, messages=[{"role": "user", "content": "Say yes."}],
                                                 temperature=0, max_tokens=4, logprobs=True, top_logprobs=2,
                                                 stream=True))
    assert any(ch.choices and ch.choices[0].logprobs for ch in chunks)


def test_chat_logit_bias_and_penalties(client, model, tokenizer):
    question = [{"role": "user", "content": "Is water wet? Answer yes or no, in lowercase."}]
    plain = client.chat.completions.create(model=model, messages=question, temperature=0, max_tokens=4)
    first = tokenizer.encode(plain.choices[0].message.content, add_special_tokens=False)[0]
    banned = client.chat.completions.create(model=model, messages=question, temperature=0, max_tokens=4,
                                            logit_bias={str(first): -100})
    assert tokenizer.encode(banned.choices[0].message.content, add_special_tokens=False)[0] != first
    repeat = [{"role": "user", "content": "Repeat the word cat twenty times, separated by spaces."}]
    a = client.chat.completions.create(model=model, messages=repeat, temperature=0, max_tokens=40)
    b = client.chat.completions.create(model=model, messages=repeat, temperature=0, max_tokens=40,
                                       frequency_penalty=2.0)
    assert a.choices[0].message.content != b.choices[0].message.content


def test_chat_json_schema(client, model):
    schema = {"type": "object", "properties": {"city": {"type": "string"}, "population": {"type": "integer"}},
              "required": ["city", "population"], "additionalProperties": False}
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=64,
        messages=[{"role": "user", "content": "Give the largest city in Japan and its population."}],
        response_format={"type": "json_schema", "json_schema": {"name": "city", "schema": schema, "strict": True}})
    value = json.loads(r.choices[0].message.content)
    assert set(value) == {"city", "population"} and isinstance(value["population"], int)
    r = client.chat.completions.create(
        model=model, temperature=0, max_tokens=48, response_format={"type": "json_object"},
        messages=[{"role": "user", "content": "Return a JSON object with keys a and b set to 1 and 2."}])
    assert isinstance(json.loads(r.choices[0].message.content), dict)


def test_chat_structured_output_parse(client, model):
    from pydantic import BaseModel

    class Answer(BaseModel):
        country: str
        capital: str
    r = client.beta.chat.completions.parse(model=model, temperature=0, max_tokens=48, response_format=Answer,
                                           messages=[{"role": "user", "content": "What is the capital of Italy?"}])
    assert isinstance(r.choices[0].message.parsed, Answer)


def test_chat_tool_round_trip(client, model):
    r = client.chat.completions.create(model=model, messages=ASK, tools=WEATHER, temperature=0, max_tokens=128)
    message = r.choices[0].message
    assert r.choices[0].finish_reason == "tool_calls" and message.tool_calls
    call = message.tool_calls[0]
    assert call.function.name == "get_weather" and "city" in json.loads(call.function.arguments)
    follow = ASK + [message.model_dump(exclude_none=True),
                    {"role": "tool", "tool_call_id": call.id, "content": json.dumps({"temp_c": 21, "sky": "sunny"})}]
    final = client.chat.completions.create(model=model, messages=follow, tools=WEATHER, temperature=0, max_tokens=64)
    assert final.choices[0].message.content


@pytest.mark.parametrize("choice", ["required", "auto"])
def test_chat_strict_tool_calls_follow_the_schema(client, model, choice):
    tools = [{"type": "function", "function": {
        "name": "book_table", "description": "Book a restaurant table", "strict": True,
        "parameters": {"type": "object", "properties": {
            "restaurant": {"type": "string"}, "people": {"type": "integer"},
            "time": {"type": "string", "enum": ["18:00", "19:00", "20:00"]}},
            "required": ["restaurant", "people", "time"], "additionalProperties": False}}}]
    r = client.chat.completions.create(model=model, tools=tools, tool_choice=choice, temperature=0, max_tokens=96,
                                       messages=[{"role": "user", "content": "Book Luigi's for four people at 7pm."}])
    args = json.loads(r.choices[0].message.tool_calls[0].function.arguments)
    assert set(args) == {"restaurant", "people", "time"} and isinstance(args["people"], int)
    assert args["time"] in ("18:00", "19:00", "20:00")


def test_chat_tool_choice(client, model):
    hello = [{"role": "user", "content": "Hi there!"}]
    required = client.chat.completions.create(model=model, messages=hello, tools=WEATHER, tool_choice="required",
                                              temperature=0, max_tokens=64)
    named = client.chat.completions.create(model=model, messages=hello, tools=WEATHER, temperature=0, max_tokens=64,
                                           tool_choice={"type": "function", "function": {"name": "get_weather"}})
    none = client.chat.completions.create(model=model, messages=ASK, tools=WEATHER, tool_choice="none",
                                          temperature=0, max_tokens=32)
    assert set(json.loads(required.choices[0].message.tool_calls[0].function.arguments)) == {"city"}
    assert named.choices[0].message.tool_calls[0].function.name == "get_weather"
    assert not none.choices[0].message.tool_calls


def test_chat_stream_tools(client, model):
    chunks = list(client.chat.completions.create(model=model, messages=ASK, tools=WEATHER, temperature=0,
                                                 max_tokens=128, stream=True))
    calls = [tc for ch in chunks if ch.choices for tc in (ch.choices[0].delta.tool_calls or [])]
    finish = [ch.choices[0].finish_reason for ch in chunks if ch.choices and ch.choices[0].finish_reason]
    assert calls and calls[0].function.name == "get_weather" and finish == ["tool_calls"]


def test_chat_reasoning(client, model):
    r = client.chat.completions.create(model=model, temperature=0, max_tokens=1024, reasoning_effort="low",
                                       messages=[{"role": "user", "content": "What is 17*23? Answer with the number."}])
    message = r.choices[0].message
    reasoning = getattr(message, "reasoning_content", None) or (message.model_extra or {}).get("reasoning_content")
    assert reasoning and "391" in (message.content or "")
    assert r.usage.completion_tokens_details.reasoning_tokens > 0


def test_chat_image(client, model):
    PIL = pytest.importorskip("PIL")
    from PIL import Image, ImageDraw
    image = Image.new("RGB", (448, 448), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((40, 40, 200, 200), fill="red")
    draw.ellipse((240, 240, 410, 410), fill="blue")
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    url = "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()
    r = client.chat.completions.create(model=model, temperature=0, max_tokens=96, messages=[{"role": "user", "content": [
        {"type": "text", "text": "What colours are the two shapes in this picture?"},
        {"type": "image_url", "image_url": {"url": url}}]}])
    answer = r.choices[0].message.content.lower()
    assert "red" in answer and "blue" in answer, answer


def test_completions(client, model):
    r = client.completions.create(model=model, prompt="The capital of France is", max_tokens=6, temperature=0)
    echo = client.completions.create(model=model, prompt="The capital of France is", max_tokens=4, temperature=0,
                                     echo=True)
    lp = client.completions.create(model=model, prompt="1, 2, 3,", max_tokens=4, temperature=0, logprobs=2)
    many = client.completions.create(model=model, prompt=["Red,", "Blue,"], max_tokens=4, temperature=0.8, n=2, seed=1)
    best = client.completions.create(model=model, prompt="Once upon a time", max_tokens=6, temperature=1.0, best_of=3)
    ids = client.completions.create(model=model, prompt=[9707, 11, 1879, 30], max_tokens=4, temperature=0)
    assert r.choices[0].text and best.choices[0].text and ids.choices[0].text
    assert echo.choices[0].text.startswith("The capital of France is")
    assert lp.choices[0].logprobs.tokens and len(lp.choices[0].logprobs.top_logprobs[0]) == 2
    assert len(many.choices) == 4


def test_completions_stream(client, model):
    chunks = list(client.completions.create(model=model, prompt="Once upon a time", max_tokens=12, temperature=0,
                                            stream=True, stream_options={"include_usage": True}))
    assert "".join(c.choices[0].text for c in chunks if c.choices) and chunks[-1].usage.total_tokens > 0


def test_responses_stored(client, model):
    r = client.responses.create(model=model, input="Say hi in one word.", instructions="Be brief.", temperature=0)
    assert r.output_text and r.status == "completed"
    assert client.responses.retrieve(r.id).id == r.id
    assert client.responses.input_items.list(r.id).data
    client.responses.delete(r.id)
    with pytest.raises(openai.NotFoundError):
        client.responses.retrieve(r.id)


def test_responses_stream(client, model):
    kinds = []
    with client.responses.stream(model=model, input="Count to three.", temperature=0, max_output_tokens=24) as stream:
        kinds = [event.type for event in stream]
        final = stream.get_final_response()
    assert kinds[0] == "response.created" and kinds[-1] in ("response.completed", "response.incomplete")
    assert final.output_text


def test_responses_tool_round_trip(client, model):
    tools = [{"type": "function", "name": "get_weather", "description": "Get the current weather for a city",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
    r = client.responses.create(model=model, input="What is the weather in Tokyo? Use the tool.", tools=tools,
                                temperature=0)
    calls = [o for o in r.output if o.type == "function_call"]
    assert calls
    follow = client.responses.create(model=model, previous_response_id=r.id, tools=tools, temperature=0, input=[
        {"type": "function_call_output", "call_id": calls[0].call_id, "output": json.dumps({"temp_c": 18})}])
    assert follow.output_text and follow.usage.input_tokens_details.cached_tokens > 0


def test_responses_json_schema_with_reasoning(client, model):
    schema = {"type": "object", "properties": {"answer": {"type": "integer"}}, "required": ["answer"],
              "additionalProperties": False}
    r = client.responses.create(model=model, input="What is 12*12?", temperature=0, reasoning={"effort": "low"},
                                text={"format": {"type": "json_schema", "name": "math", "schema": schema, "strict": True}})
    assert json.loads(r.output_text) == {"answer": 144}


def test_errors(client, model):
    one = [{"role": "user", "content": "x"}]
    with pytest.raises(openai.NotFoundError):
        client.chat.completions.create(model="gpt-4o", messages=one)
    with pytest.raises(openai.BadRequestError) as caught:
        client.chat.completions.create(model=model, messages=one, temperature=5)
    assert caught.value.param == "temperature"
    with pytest.raises(openai.BadRequestError):
        client.chat.completions.create(model=model, messages=one, max_tokens=10**7)
    with pytest.raises(openai.BadRequestError) as caught:
        client.chat.completions.create(model=model, messages=one, audio={"voice": "alloy", "format": "wav"},
                                       modalities=["text", "audio"])
    assert caught.value.code == "unsupported_parameter"
    with pytest.raises(openai.NotFoundError):
        client.embeddings.create(model=model, input="x")


def test_connection_survives_an_unknown_url(server):
    # A refused request must not leave its body on a kept-alive connection.
    from http.client import HTTPConnection
    from urllib.parse import urlsplit
    url = urlsplit(server.url)
    connection = HTTPConnection(url.hostname, url.port, timeout=600)
    body = json.dumps({"model": "Qwen4-35B-A3B", "input": "x"})
    connection.request("POST", "/v1/embeddings", body, {"Content-Type": "application/json"})
    first = connection.getresponse()
    first.read()
    body = json.dumps({"model": "Qwen4-35B-A3B", "max_tokens": 2, "temperature": 0,
                       "messages": [{"role": "user", "content": "hi"}]})
    connection.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    second = connection.getresponse()
    assert (first.status, second.status) == (404, 200), second.read()[:200]
    connection.close()


def test_session_keeps_the_cache(client, model):
    first = [{"role": "user", "content": "Remember the number 4711. Reply with OK."}]
    a = client.chat.completions.create(model=model, messages=first, temperature=0, max_tokens=8,
                                       extra_body={"session_id": "pytest-session"})
    follow = first + [{"role": "assistant", "content": a.choices[0].message.content},
                      {"role": "user", "content": "Which number did I ask you to remember?"}]
    b = client.chat.completions.create(model=model, messages=follow, temperature=0, max_tokens=16,
                                       extra_body={"session_id": "pytest-session"})
    assert b.usage.prompt_tokens_details.cached_tokens > 0
    assert "4711" in b.choices[0].message.content
