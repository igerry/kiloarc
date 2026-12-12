"""Splitting generated tokens into reasoning, content and tool calls (no model needed)."""
import json

from fakes import CharTokenizer
from qwen4_openai import AssistantParser, chat_message

TOK = CharTokenizer()
CALL = ("<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
        "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")


def run(text, **options):
    options = {"thinking": False, "tools": None, **options}
    parser = AssistantParser(TOK, **options)
    events = []
    for token in TOK.encode(text):
        events += parser.feed(token)
    events += parser.finish()
    return parser, events


def streamed(events, kind):
    return "".join(part for k, part in events if k == kind)


def test_plain_content():
    parser, events = run("Hello, world.")
    assert parser.content == "Hello, world." == streamed(events, "content")
    assert parser.reasoning == "" and parser.calls == []


def test_reasoning_then_content():
    parser, events = run("Let me think.</think>\n\nThe answer is 4.", thinking=True)
    assert parser.reasoning == "Let me think." == streamed(events, "reasoning")
    assert parser.content == "\n\nThe answer is 4." == streamed(events, "content")
    assert parser.reasoning_tokens == len("Let me think.") + 1


def test_reasoning_without_an_end_stays_reasoning():
    parser, _ = run("still thinking", thinking=True)
    assert parser.reasoning == "still thinking" and parser.content == ""


def test_a_leading_think_tag_in_content_is_dropped():
    parser, _ = run("<think>Hi")
    assert parser.content == "Hi"


def test_stop_strings_cut_the_content_and_are_never_streamed_in_part():
    parser, events = run("Hello STOP and more", stops=["STOP"])
    assert parser.content == "Hello " and parser.stopped
    assert streamed(events, "content") == "Hello "
    assert all("S" not in part for kind, part in events)


def test_a_prefix_of_a_stop_string_is_released_when_it_does_not_complete():
    parser, events = run("one ST two", stops=["STOP"])
    assert parser.content == "one ST two" == streamed(events, "content") and not parser.stopped


def test_tool_calls_are_parsed_into_json_arguments():
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    parser, events = run("Checking.\n" + CALL + "\n" + CALL.replace("Paris", "Oslo"), tools=tools)
    assert parser.content == "Checking.\n"
    assert [json.loads(c["arguments"]) for c in parser.calls] == [{"city": "Paris", "days": 3},
                                                                  {"city": "Oslo", "days": 3}]
    assert [e[1]["name"] for e in events if e[0] == "tool_call"] == ["get_weather"] * 2
    assert all(c["id"].startswith("call_") for c in parser.calls)
    message = chat_message(parser)
    assert message["content"] == "Checking.\n" and len(message["tool_calls"]) == 2


def test_a_malformed_tool_call_is_returned_as_content():
    tools = [{"type": "function", "function": {"name": "f"}}]
    parser, _ = run("<tool_call>not a call</tool_call>", tools=tools)
    assert parser.calls == [] and parser.content == "<tool_call>not a call</tool_call>"


def test_an_unfinished_tool_call_is_returned_as_content():
    tools = [{"type": "function", "function": {"name": "f"}}]
    parser, _ = run("<tool_call>\n<function=f>", tools=tools)
    assert parser.calls == [] and parser.content == "<tool_call>\n<function=f>"


def test_without_tools_the_tags_are_not_parsed():
    parser, _ = run(CALL)
    assert parser.calls == []


def test_a_message_with_only_tool_calls_has_null_content():
    tools = [{"type": "function", "function": {"name": "get_weather"}}]
    parser, _ = run(CALL, tools=tools)
    assert chat_message(parser)["content"] is None


# Long outputs: a step decodes a bounded number of tokens, with the same text as decoding everything again.

class ByteTokenizer(CharTokenizer):
    """Tokens are byte strings, so a character can be split over tokens (as with byte-level BPE)."""
    def __init__(self):
        super().__init__()
        self.pieces, self.calls, self.decoded = [], 0, 0

    def piece(self, data):
        self.pieces.append(data)
        return self.BASE + len(self.pieces) - 1

    def decode(self, ids, skip_special_tokens=False, clean_up_tokenization_spaces=False):
        self.calls += 1
        self.decoded += len(ids)
        names = {i: t for t, i in self.special.items()}
        data = b"".join(b"" if i in names and skip_special_tokens else names[i].encode() if i in names
                        else self.pieces[i - self.BASE] for i in ids)
        return data.decode("utf-8", errors="replace")


class WholeSegment(AssistantParser):
    """The reference: every step decodes the whole segment."""
    def _settle(self):
        pass


def pieces_of(tokenizer, random, text, sizes=(1, 2, 3, 5)):
    data, ids, i = text.encode(), [], 0
    while i < len(data):
        n = random.choice(sizes)
        ids.append(tokenizer.piece(data[i:i+n]))
        i += n
    return ids


def test_long_segments_give_the_same_text_as_decoding_everything():
    import random as random_module
    random = random_module.Random(7)
    alphabet = ["a", "b", "S", "T", "O", "P", " ", "é", "中", "文", "🙂", "\n", "�"]
    for case in range(40):
        tokenizer = ByteTokenizer()
        thinking = case % 2 == 0
        stops = [["STOP"], ["ab", "中文 "], ["S"], []][case % 4]
        text = "".join(random.choice(alphabet) for _ in range(random.randrange(300, 900)))
        ids = pieces_of(tokenizer, random, text)
        if thinking:
            cut = random.randrange(len(ids))
            ids = ids[:cut] + [tokenizer.special["</think>"]] + ids[cut:]
        if case % 5 == 0:
            ids = [tokenizer.piece(b"")] * 150 + ids  # tokens without text
        if case % 7 == 0:
            ids.append(tokenizer.piece("中".encode()[:2]))  # ends inside a character
        results = []
        for cls in (AssistantParser, WholeSegment):
            parser = cls(tokenizer, thinking=thinking, tools=None, stops=stops)
            events = []
            for token in ids:
                events.append(tuple(parser.feed(token)))
                if parser.stopped:
                    break
            events.append(tuple(parser.finish()))
            results.append((events, parser.reasoning, parser.content, parser.stopped, parser.reasoning_tokens))
        assert results[0] == results[1], case


def test_a_step_of_a_long_segment_decodes_a_bounded_number_of_tokens():
    import random as random_module
    from qwen4_openai import SETTLE_TOKENS
    tokenizer = ByteTokenizer()
    ids = pieces_of(tokenizer, random_module.Random(3), "思考 thinking… " * 4000)
    parser = AssistantParser(tokenizer, thinking=True, tools=None)
    most = 0
    for token in ids:
        before = tokenizer.decoded
        parser.feed(token)
        most = max(most, tokenizer.decoded - before)
    assert len(ids) > 20000 and most <= 24 * SETTLE_TOKENS and tokenizer.decoded <= 4 * SETTLE_TOKENS * len(ids)
    assert parser.reasoning == ("思考 thinking… " * 4000)
