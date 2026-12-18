import hashlib
import io
import json
import struct
import tempfile
import unittest
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

from src.backend.chat_template import preserved_reasoning_template
from src.core.deepconf import DeepConfClient


def _string(data):
    return struct.pack("<Q", len(data)) + data


def _model(template):
    metadata = [
        _string(b"tokenizer.ggml.tokens") + struct.pack("<IIQ", 9, 8, 2) + _string(b"a") + _string(b"bc"),
        _string(b"tokenizer.ggml.scores") + struct.pack("<IIQff", 9, 6, 2, 0.5, 1.0),
        _string(b"tokenizer.chat_template") + struct.pack("<I", 8) + _string(template),
    ]
    return b"GGUF" + struct.pack("<IQQ", 3, 0, len(metadata)) + b"".join(metadata)


class ReasoningTemplateTests(unittest.TestCase):
    def test_only_openai_assistant_reasoning_loses_trim(self):
        reasoning = b"render_reasoning(message['reasoning_content'])"
        suffix = b" -%}\n{%- set content = render_content(message.get('content')) | trim -%}"
        source = b"{%- set reasoning = " + reasoning + b" | trim" + suffix
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "known.gguf"
            path.write_bytes(_model(source))
            with patch("src.backend.chat_template._TEMPLATE_SHA256", hashlib.sha256(source).hexdigest()):
                self.assertEqual(preserved_reasoning_template(path), b"{%- set reasoning = " + reasoning + suffix)

    def test_unknown_template_is_never_rewritten(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "other.gguf"
            path.write_bytes(_model(b"other chat template"))
            with self.assertRaisesRegex(ValueError, "differs from the tested Qwen4 template"):
                preserved_reasoning_template(path)

    def test_stream_keeps_whitespace_before_split_reasoning_close_and_tool_call(self):
        call = {"index": 0, "id": "call_0", "type": "function",
                "function": {"name": "read_file", "arguments": '{"path":"agreed.txt"}'}}

        @contextmanager
        def stream(path, body, *_):
            self.assertEqual(path, "/v1/chat/completions")
            self.assertEqual(body["reasoning_format"], "none")
            deltas = [{"content": "<thi"}, {"content": "nk>Plan < 3.\n\n</thi"},
                      {"content": "nk>"}, {"tool_calls": [call]}]
            events = [{"choices": [{"delta": delta}]} for delta in deltas]
            events.append({"choices": [{"finish_reason": "tool_calls"}], "usage": {"completion_tokens": 10}})
            payload = b"".join(b"data: " + json.dumps(event).encode() + b"\n\n" for event in events)
            yield io.BytesIO(payload + b"data: [DONE]\n\n")

        client = DeepConfClient("http://127.0.0.1:9", {}, preserve_reasoning_whitespace=True)
        client._response = stream
        messages = [{"role": "user", "content": "Read the agreed file"}]
        specs = [{"type": "function", "function": {"name": "read_file"}}]
        result = client.generate_trajectory(messages, tools=specs, logprobs=False)
        self.assertEqual(result.reasoning, "Plan < 3.\n\n")
        self.assertEqual(result.content, "")
        self.assertEqual(result.tool_calls[0]["function"], call["function"])
