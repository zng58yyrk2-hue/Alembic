"""Machine-specific paths, read from an optional local JSON file instead of being fixed in code.

Defaults reproduce the substrate every recorded benchmark used. To point at a newer LM Studio backend or a
different quantization, copy ``configs/runtime.example.json`` to ``configs/runtime.local.json`` (git-ignored)
and edit only the keys that differ. Unknown keys or non-string values are rejected so that a typo never falls
back silently to a default.

The process marker used to detect a running Qwen4 server (``watchdog.find_qwen4_servers``) deliberately stays
in code: a wrong value there would disable the anti-double-load check.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Dict, Optional

ROOT = Path(__file__).resolve().parents[2]
LOCAL_CONFIG_PATH = ROOT / "configs" / "runtime.local.json"
CONFIG_ENV = "QWEN4_MAX_RUNTIME_CONFIG"

DEFAULTS: Dict[str, str] = {
    "llama_server_bin": (
        "~/.lmstudio/extensions/backends/llama.cpp-mac-arm64-apple-metal-advsimd-2.86.1/llama-server"
    ),
    "model_path": "~/.lmstudio/models/unsloth/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    # Empty means "mmproj-F16.gguf next to model_path", or mmproj-F32.gguf when the F16 file is absent.
    "mmproj_path": "",
    # Empty means "models/dflash2-Qwen4-35B-A3B-Q4_K_M.gguf" under the repo root (used only when a draft spec mode is active).
    "draft_model_path": "",
    "lms_bin": "~/.lmstudio/bin/lms",
}


def _expand(value: str) -> str:
    return os.path.expanduser(value)


def load_runtime_config(path: Optional[Path] = None) -> Dict[str, str]:
    """Return DEFAULTS overlaid with the local file (``$QWEN4_MAX_RUNTIME_CONFIG`` or runtime.local.json)."""
    if path is None:
        env = os.environ.get(CONFIG_ENV)
        path = Path(env) if env else LOCAL_CONFIG_PATH
    config = dict(DEFAULTS)
    if not path.exists():
        return config
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"RUNTIME_CONFIG_INVALID: cannot read {path}: {type(exc).__name__}: {exc}") from exc
    if not isinstance(data, dict):
        raise RuntimeError(f"RUNTIME_CONFIG_INVALID: {path} must contain a JSON object")
    unknown = sorted(set(data) - set(DEFAULTS) - {"_comment"})
    if unknown:
        raise RuntimeError(f"RUNTIME_CONFIG_INVALID: unknown key(s) {unknown} in {path}; allowed: {sorted(DEFAULTS)}")
    for key, value in data.items():
        if key == "_comment":
            continue
        if not isinstance(value, str):
            raise RuntimeError(f"RUNTIME_CONFIG_INVALID: {key!r} in {path} must be a string")
        config[key] = value
    return config


def default_mmproj(model: Path) -> Path:
    """The half-size F16 vision projector when it is next to the model, else the F32 one. 12-12: on the same
    octopus screenshot the two found the same defects; F16 saves 0.85 GB."""
    f16 = model.with_name("mmproj-F16.gguf")
    return f16 if f16.is_file() else model.with_name("mmproj-F32.gguf")


def resolved_paths(config: Optional[Dict[str, str]] = None) -> Dict[str, Path]:
    config = load_runtime_config() if config is None else config
    model = Path(_expand(config["model_path"]))
    mmproj = Path(_expand(config["mmproj_path"])) if config["mmproj_path"] else default_mmproj(model)
    draft = (
        Path(_expand(config["draft_model_path"]))
        if config["draft_model_path"]
        else ROOT / "models" / "dflash2-Qwen4-35B-A3B-Q4_K_M.gguf"
    )
    return {
        "llama_server_bin": Path(_expand(config["llama_server_bin"])),
        "model_path": model,
        "mmproj_path": mmproj,
        "draft_model_path": draft,
        "lms_bin": Path(_expand(config["lms_bin"])),
    }
