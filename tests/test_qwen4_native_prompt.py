"""Native prompt boundaries and optional local website length check. CPU only."""
import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "native-v2/qwen4"))
sys.path.insert(0, str(ROOT / "server"))
from wizza_library import library
from qwen4_native_decoder import Qwen4Tokenizer, format_qwen4_chat, load_pack_tokenizer_data


class TestQwenNativePrompt(unittest.TestCase):
    def render(self, family, effort="high", **kwargs):
        return format_qwen4_chat(
            [{"role": "user", "content": "Hello"}], family=family,
            reasoning_effort=effort, direct_answer=effort == "off", **kwargs
        )

    def test_qwen4_boundaries(self):
        self.assertEqual(self.render("qwen4"),
                         "<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n"
                         "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>")
        self.assertTrue(self.render("qwen4", "off").endswith("<think></think>"))

    def test_flash_thinking(self):
        high = self.render("flashnext")
        self.assertIn("Reasoning effort is set to xhigh.", high)
        self.assertTrue(high.endswith("<think>\n"))
        self.assertEqual(high, self.render("flashnext", "xhigh"))
        self.assertIn("Reasoning effort is set to low.", self.render("flashnext", "low"))
        self.assertNotIn("Reasoning effort", self.render("flashnext", "medium"))
        self.assertEqual(self.render("flashnext", "off"),
                         "<|im_start|>user\nHello<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n")

    def test_tools_system_and_prefill(self):
        msgs = [{"role": "system", "content": "Be clear"},
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hello"}]
        for family in ("qwen4", "flashnext"):
            out = format_qwen4_chat(msgs, family=family, add_generation_prompt=False,
                                    tools=[{"name": "query"}])
            self.assertIn("Be clear", out)
            self.assertIn('"name": "query"', out)
            self.assertTrue(out.endswith("<|im_start|>assistant\nHello"))

    def test_native_calls_accept_xml_and_json(self):
        from qwen4_native_bridge import _parse_qwen4_tools
        schema = {"type": "object", "properties": {"steps": {"type": "array"}}}
        tools = [{"type": "function", "function": {"name": "update_plan", "parameters": schema}}]
        text = ('<tool_call>{"name":"other","arguments":{}}</tool_call>'
                '<tool_call><function=update_plan><parameter=steps>["งาน"]</parameter></function></tool_call>'
                '<tool_call>{"name":"update_plan","arguments":{"steps":["done"]}}</tool_call>')
        _, calls = _parse_qwen4_tools(text, tools)
        self.assertEqual([c["index"] for c in calls], [0, 1])
        self.assertEqual([json.loads(c["function"]["arguments"])["steps"] for c in calls],
                         [["งาน"], ["done"]])

    def test_assistant_history_keeps_tool_arguments(self):
        for family in ("qwen4", "flashnext"):
            args = {"steps": [{"title": "ตรวจ", "status": "pending"}]}
            for value in (args, json.dumps(args)):
                messages = [
                    {"role": "user", "content": "Plan"},
                    {"role": "assistant", "content": None, "tool_calls": [
                        {"function": {"name": "update_plan", "arguments": value}}]},
                    {"role": "tool", "content": "Recorded"},
                ]
                text = format_qwen4_chat(messages, family=family, tools=[{"name": "update_plan"}])
                block = text.split("<|im_start|>assistant\n")[1]
                call = block.split("<tool_call>\n")[1].split("\n</tool_call>")[0]
                self.assertEqual(json.loads(call), {"name": "update_plan", "arguments": args})
                self.assertIn("<tool_response>\nRecorded", block)

    def test_local_website_prompt_lengths(self):
        folder = ROOT.parents[1] / "wizza-landing/artifacts/flash-20261220/full"
        files = [folder / f"{i}.json" for i in range(1, 8)]
        if not all(p.is_file() for p in files):
            self.skipTest("Local benchmark fixtures unavailable")
        messages = [json.loads(p.read_bytes())["request"]["messages"] for p in files]
        for family, model, expected in (
            ("qwen4", "qwen4-35b-a3b-iq4-xs-atomic", [90, 158, 172, 128, 80, 68, 15901]),
            ("flashnext", "flash-sc117-iq2_xs-ef24ae017eff", [80, 148, 162, 118, 70, 58, 15891]),
        ):
            data = load_pack_tokenizer_data(library(ROOT) / model / "pack")
            if not data:
                self.skipTest("Local tokenizer unavailable")
            meta, toks, merges, types = data
            tok = Qwen4Tokenizer(toks, merges, types, meta)
            direct = family == "flashnext"
            actual = [len(tok.encode(format_qwen4_chat(
                msg, family=family, reasoning_effort="off" if direct else "high",
                direct_answer=direct))) for msg in messages]
            self.assertEqual(expected, actual)
