"""Phase 1-2: tool-call parsing, safe repairs, text recovery and fenced-block handles."""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.harness import protocol as P  # noqa: E402

SCHEMAS = {
    "write_file": {"type": "object", "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                   "required": ["path", "content"]},
    "save_block": {"type": "object", "properties": {"path": {"type": "string"}, "block": {"type": "integer"}},
                   "required": ["path", "block"]},
    "run": {"type": "object", "properties": {"timeout": {"type": "number"}, "verbose": {"type": "boolean"},
                                             "mode": {"type": "string", "enum": ["fast", "full"]},
                                             "files": {"type": "array"}}},
}


def server_call(name, arguments, cid="c1"):
    return {"id": cid, "type": "function", "function": {"name": name, "arguments": arguments}}


class ArgumentRepairTests(unittest.TestCase):
    def test_valid_json_needs_no_repair(self):
        args, repairs, err = P.parse_arguments('{"path": "a.js", "content": "x"}')
        self.assertEqual((args, repairs, err), ({"path": "a.js", "content": "x"}, [], None))

    def test_meaning_preserving_repairs(self):
        args, repairs, _ = P.parse_arguments('```json\n{"path": "a", "block": 1,}\n```')
        self.assertEqual(args, {"path": "a", "block": 1})
        self.assertEqual(repairs, ["removed code fence", "removed trailing comma"])
        args, repairs, _ = P.parse_arguments('{"content": "line1\nline2"}')  # raw newline inside a string
        self.assertEqual(args["content"], "line1\nline2")
        self.assertIn("allowed raw control characters", repairs)

    def test_commas_inside_strings_are_untouched(self):
        args, _, _ = P.parse_arguments('{"content": "a,}b,]", "x": [1,],}')
        self.assertEqual(args, {"content": "a,}b,]", "x": [1]})

    def test_unrepairable_and_non_object_arguments_are_errors(self):
        for raw in ('{"path": "a"', '[1, 2]', "'single'", 7):
            self.assertIsNotNone(P.parse_arguments(raw)[2], raw)
        self.assertIsNotNone(P.parse_arguments("x" * (P.MAX_ARGUMENT_CHARS + 1))[2])


class ParseReplyTests(unittest.TestCase):
    def test_server_parsed_call_with_type_coercion(self):
        res = P.parse_reply([server_call("save_block", json.dumps({"path": "t.js", "block": "2"}))], "", "", SCHEMAS)
        self.assertTrue(res.ok)
        self.assertEqual(res.calls[0].arguments, {"path": "t.js", "block": 2})
        self.assertIn("block: converted text to integer", res.calls[0].repaired)

    def test_schema_errors_are_short_and_actionable(self):
        res = P.parse_reply([server_call("save_block", json.dumps({"pth": "t.js", "block": True}))], "", "", SCHEMAS)
        self.assertFalse(res.ok)
        text = res.feedback()
        self.assertIn("missing required parameter 'path'", text)
        self.assertIn("unknown parameter 'pth'", text)
        self.assertIn("'block' must be integer", text)
        res = P.parse_reply([server_call("run", json.dumps({"mode": "slow", "verbose": "yes"}))], "", "", SCHEMAS)
        self.assertIn("must be one of ['fast', 'full']", res.feedback())
        self.assertIn("'verbose' must be boolean", res.feedback())
        res = P.parse_reply([server_call("delete_everything", "{}")], "", "", SCHEMAS)
        self.assertIn("unknown tool 'delete_everything'", res.feedback())

    def test_xml_call_written_as_text_is_recovered(self):
        code = 'const s = "a \\"quoted\\" \\\\ path";\nconsole.log(`x ${s}`);'
        content = ("Saving now.\n<tool_call>\n<function=write_file>\n<parameter=path>\ndemo.js\n</parameter>\n"
                   f"<parameter=content>\n{code}\n</parameter>\n</function>\n</tool_call>")
        res = P.parse_reply([], content, "", SCHEMAS)
        self.assertTrue(res.ok, res.errors)
        call = res.calls[0]
        self.assertEqual((call.name, call.source), ("write_file", "text"))
        self.assertEqual(call.arguments, {"path": "demo.js", "content": code})
        self.assertIn("recovered call written as text", call.repaired)

    def test_json_in_tags_and_xml_array_parameters(self):
        content = '<tool_call>{"name": "run", "arguments": {"timeout": "2.5"}}</tool_call>'
        res = P.parse_reply([], content, "", SCHEMAS)
        self.assertEqual(res.calls[0].arguments, {"timeout": 2.5})
        content = "<tool_call>\n<function=run>\n<parameter=files>\n[\"a\", \"b\"]\n</parameter>\n</function>\n</tool_call>"
        self.assertEqual(P.parse_reply([], content, "", SCHEMAS).calls[0].arguments, {"files": ["a", "b"]})

    def test_call_only_in_thinking_is_never_executed(self):
        reasoning = "Plan: <tool_call>\n<function=write_file>\n<parameter=path>\nx\n</parameter>\n</function>\n</tool_call>"
        res = P.parse_reply([], "I will save it.", reasoning, SCHEMAS)
        self.assertEqual(res.calls, [])
        self.assertIn("only inside your thinking", res.feedback())

    def test_broken_text_call_is_reported_and_max_calls_enforced(self):
        res = P.parse_reply([], "<tool_call>\n<function=write_file>\noops", "", SCHEMAS)
        self.assertIn("could not be read", res.feedback())
        two = [server_call("run", "{}", "a"), server_call("run", "{}", "b")]
        res = P.parse_reply(two, "", "", SCHEMAS, max_calls=1)
        self.assertEqual([call.call_id for call in res.calls], ["a"])
        self.assertEqual([call.call_id for call in res.skipped], ["b"])
        self.assertTrue(res.ok)
        self.assertEqual(len(P.parse_reply(two, "", "", SCHEMAS).calls), 2)

    def test_plain_answer_is_not_an_error(self):
        res = P.parse_reply([], "The answer is 42.", "thinking about <tags>", SCHEMAS)
        self.assertTrue(res.ok)
        self.assertEqual(res.calls, [])


class FencedBlockTests(unittest.TestCase):
    def test_blocks_are_numbered_from_one(self):
        text = "Intro\n```html\n<p>a</p>\n```\nmore\n```js\nlet x = '```';\n```\n"
        self.assertEqual(P.fenced_blocks(text), [("html", "<p>a</p>\n"), ("js", "let x = '```';\n")])
        self.assertEqual(P.resolve_block(text, 2), ("let x = '```';\n", None))
        self.assertIn("does not exist", P.resolve_block(text, 3)[1])
        self.assertIn("no fenced code block", P.resolve_block("plain", 1)[1])
        self.assertIn("integer", P.resolve_block(text, True)[1])


if __name__ == "__main__":
    unittest.main()
