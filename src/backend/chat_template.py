"""Apply a small, opt-in change to the tested Qwen4 model's embedded template."""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import BinaryIO

_TEMPLATE_SHA256 = "50383841da44f207c2963a785171af043576cd160e905140878537cf72dd4e78"
_REASONING = b"render_reasoning(message['reasoning_content'])"
_SCALAR_BYTES = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def _number(model: BinaryIO, size: int) -> int:
    data = model.read(size)
    if len(data) != size:
        raise ValueError("Incomplete GGUF metadata")
    return int.from_bytes(data, "little")


def _string(model: BinaryIO) -> bytes:
    size = _number(model, 8)
    if size > 1024 * 1024:
        raise ValueError("Unexpectedly large GGUF metadata string")
    data = model.read(size)
    if len(data) != size:
        raise ValueError("Incomplete GGUF metadata string")
    return data


def _skip_values(model: BinaryIO, kind: int, count: int = 1) -> None:
    if kind in _SCALAR_BYTES:
        model.seek(_SCALAR_BYTES[kind] * count, 1)
    elif kind == 8:  # string
        for _ in range(count):
            model.seek(_number(model, 8), 1)
    elif kind == 9 and count == 1:  # array of scalars or strings
        subtype, length = _number(model, 4), _number(model, 8)
        if subtype == 9:
            raise ValueError("Unexpected nested GGUF metadata array")
        _skip_values(model, subtype, length)
    else:
        raise ValueError(f"Unsupported GGUF metadata type: {kind}")


def preserved_reasoning_template(path: Path) -> bytes:
    """Preserve the model's emitted reasoning whitespace before </think> in its own history."""
    with path.open("rb") as model:
        if model.read(4) != b"GGUF" or _number(model, 4) != 3:
            raise ValueError("Preserved reasoning requires the tested GGUF version 3 model")
        _number(model, 8)  # tensor count
        for _ in range(_number(model, 8)):
            name, kind = _string(model), _number(model, 4)
            if name != b"tokenizer.chat_template":
                _skip_values(model, kind)
                continue
            if kind != 8:
                break
            template = _string(model)
            if hashlib.sha256(template).hexdigest() != _TEMPLATE_SHA256:
                raise ValueError("The embedded chat template differs from the tested Qwen4 template")
            return template.replace(_REASONING + b" | trim", _REASONING, 1)
    raise ValueError("The GGUF is missing its embedded chat template")
