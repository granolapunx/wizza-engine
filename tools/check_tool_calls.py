"""Issue #21: exercise the native tool parser and the HTTP handlers without weights."""
import json
import sys
import threading
import unittest
from http.client import HTTPConnection
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "server"))
import wizza_server as server
from wizza_tokenizer import parse_qwen4_tool_calls


def tool(name="write", **properties):
    props = {k: {"type": v} if isinstance(v, str) else v for k, v in properties.items()}
    return {"type": "function", "function": {
        "name": name, "parameters": {"type": "object", "properties": props}}}


def xml(value, name="write"):
    return (f"<tool_call>\n<function={name}>\n"
            "<parameter=path>benchmark_artifacts/answer.json</parameter>\n"
            f"<parameter=content>\n{value}\n</parameter>\n</function>\n</tool_call>")


def parsed(text, tools=None):
    _, calls = parse_qwen4_tool_calls(text, tools)
    return [json.loads(c["function"]["arguments"])["content"] for c in calls]


TEXT = tool(content="string", path="string")
JSON_TEXT = '{"answer":"C"}'


class SchemaTests(unittest.TestCase):
    def test_strings_and_undeclared_fields_retain_original_bytes(self):
        for raw in (JSON_TEXT, "[1,2]", '"hi"', "123", "-0.5", "false", "true", "null",
                    "00123", "123abc", "", "  def f():\n    return 1  ", "\n\nไทย 📝\n", "{bad}"):
            for tools in ([TEXT], None, [tool("other", content="number")],
                          [tool(path="string")], [tool(content={})]):
                with self.subTest(raw=raw, tools=tools):
                    self.assertEqual(parsed(xml(raw), tools), [raw])

    def test_inline_and_crlf_framing(self):
        for s in ["  hello  ", "\r\n  hello  \r\n"]:
            self.assertEqual(parsed(xml("").replace("\n\n</parameter>", s + "</parameter>"),
                                    [TEXT]), ["  hello  "])

    def test_typed_values(self):
        for kind, raw, expected in [
            ("integer", "42", 42), ("number", "2.5", 2.5), ("number", "7", 7),
            ("boolean", "false", False), ("null", "null", None),
            ("object", JSON_TEXT, {"answer": "C"}), ("array", "[1,true]", [1, True]),
            ("integer", "true", "true"), ("number", "1e999", "1e999"),
            ("integer", "1.5", "1.5"), ("object", "[]", "[]"), ("array", "{bad}", "{bad}"),
            ("boolean", "yes", "yes"), ("object", '{"x": NaN}', '{"x": NaN}'),
        ]:
            with self.subTest(kind=kind, raw=raw):
                result, = parsed(xml(raw), [tool(content=kind)])
                self.assertIs(type(result), type(expected))
                self.assertEqual(result, expected)

    def test_python_style_boolean_only_for_boolean_fields(self):
        for raw, expected in [("True", True), (" FALSE ", False)]:
            self.assertIs(parsed(xml(raw), [tool(content="boolean")])[0], expected)
            self.assertEqual(parsed(xml(raw), [TEXT]), [raw])
            self.assertEqual(parsed(xml(raw)), [raw])

    def test_nested_schemas_and_local_references(self):
        t = tool(content={"$ref": "#/$defs/Record"})
        t["function"]["parameters"]["$defs"] = {"Record": {"type": "object", "properties": {
            "notes": {"type": "array", "items": {"type": "string"}},
            "count": {"type": "integer"}}}}
        raw = '{"notes":[{"answer":"C"},123],"count":"7","other":"true"}'
        self.assertEqual(parsed(xml(raw), [t]), [
            {"notes": [JSON_TEXT, "123"], "count": 7, "other": "true"}])
        t["function"]["parameters"]["$defs"]["Record"] = {"$ref": "#/$defs/Record"}
        self.assertEqual(parsed(xml(raw), [t]), [raw])

    def test_unions(self):
        for s, expected in [({"type": ["string", "null"]}, "123"),
                            ({"anyOf": [{"type": "integer"}, {"type": "null"}]}, 123),
                            ({"oneOf": [{"type": "string"}, {"type": "integer"}]}, "123")]:
            self.assertEqual(parsed(xml("123"), [tool(content=s)]), [expected])

    def test_json_fallback_both_envelopes(self):
        for value, expected in [({"answer":"C"}, JSON_TEXT), ([1,2], "[1,2]"),
                                (True, "true"), (None, "null"), (JSON_TEXT, JSON_TEXT),
                                ("<function=write>ok</function>", "<function=write>ok</function>")]:
            args = {"content": value}
            for envelope in (args, json.dumps(args)):
                text = "<tool_call>" + json.dumps({"name":"write","arguments":envelope}) + "</tool_call>"
                self.assertEqual(parsed(text, [TEXT]), [expected])
                self.assertEqual(parsed(text), [value])

    def test_function_isolation(self):
        other = tool("record", content="integer")
        text = "intro " + xml("123") + xml("123", "record") + "end"
        cleaned, calls = parse_qwen4_tool_calls(text, [TEXT, other])
        self.assertEqual(cleaned, "intro end")
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual(parsed(text, [TEXT, other]), ["123", 123])
        self.assertEqual(parsed(xml("123"), [tool(content="integer")]), [123])
        self.assertEqual(parsed(xml("123"), [TEXT]), ["123"])
        self.assertEqual(parse_qwen4_tool_calls("no tools here"), ("no tools here", []))


class ApiTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Only replace inference and tokenization. Split all tags across byte boundaries.
        rt = server._WizzaServerRuntime.__new__(server._WizzaServerRuntime)
        rt.api_key, rt.model, rt.aliases = "", "test", []
        rt.engine_kind, rt.default_effort, rt.loop_recovery = "native", "none", False
        rt.tok = SimpleNamespace(
            render_chat_prompt=lambda *a, **kw: ("test", [1], False),
            decode=lambda *a, **kw: "test", eos_ids={256}, think_end_id=257,
            special_id_set=set(), token_to_bytes=lambda tid, **kw: bytes([tid]))
        rt.engine = SimpleNamespace(max_context=8192, last_done={},
            generate=lambda *a, **kw: (i for i in [*cls.response.encode(), 256]))
        cls.http = server._WizzaHTTPServer(("127.0.0.1", 0), server.WizzaHTTPHandler, rt)
        cls.thread = threading.Thread(target=cls.http.serve_forever, args=(0.05,), daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.http.shutdown()
        cls.http.server_close()
        cls.thread.join(2)

    def request(self, stream, tools, path="/v1/chat/completions"):
        body = {"model": "test", "messages": [{"role": "user", "content": "test"}],
                "max_tokens": 2048, "stream": stream, "tools": tools}
        conn = HTTPConnection(*self.http.server_address, timeout=5)
        try:
            conn.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = conn.getresponse()
            data = r.read().decode()
            self.assertEqual(r.status, 200, data)
        finally:
            conn.close()
        if stream:
            return [json.loads(s[6:]) for s in data.splitlines()
                    if s.startswith("data: ") and s != "data: [DONE]"]
        return json.loads(data)

    def test_openai(self):
        for stream in (False, True):
            for raw, tools, expected in [(JSON_TEXT, [TEXT], JSON_TEXT),
                                        ("123", [tool(content="integer")], 123),
                                        ("123", [TEXT], "123")]:
                type(self).response = xml(raw)
                result = self.request(stream, tools)
                if stream:
                    choices = [c for chunk in result for c in chunk["choices"]]
                    self.assertEqual(choices[-1]["finish_reason"], "tool_calls")
                    calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
                else:
                    choice = result["choices"][0]
                    self.assertEqual(choice["finish_reason"], "tool_calls")
                    calls = choice["message"]["tool_calls"]
                self.assertEqual(len(calls), 1)
                self.assertEqual(json.loads(calls[0]["function"]["arguments"])["content"], expected)

    def test_anthropic(self):
        type(self).response = xml(JSON_TEXT)
        tools = [{"name": "write", "input_schema": TEXT["function"]["parameters"]}]
        r = self.request(False, tools, "/v1/messages")
        self.assertEqual(r["content"][0]["input"]["content"], JSON_TEXT)
        chunks = self.request(True, tools, "/v1/messages")
        raw = "".join(c.get("delta", {}).get("partial_json", "") for c in chunks)
        self.assertEqual(json.loads(raw)["content"], JSON_TEXT)

    def test_no_tools(self):
        type(self).response = xml(JSON_TEXT)
        r = self.request(False, [])
        self.assertEqual(r["choices"][0]["message"]["content"], self.response)


if __name__ == "__main__":
    unittest.main()

