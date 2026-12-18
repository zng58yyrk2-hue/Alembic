"""Download the roadmap's stage 4/5 test models from Hugging Face, resumably, and verify each file.

Stage 4: mlx-community/Qwen4-35B-A3B-oQ4e-mtp (oMLX format, with vision and MTP head).
Stage 5 (smaller unsloth quants) was dropped on 2026-12-12; the iq3 jobs stay for a later decision only.
Only part 1 of a GGUF quant is fetched: part 2 is the same file for every unsloth quant (same SHA-256).

Usage: python3 -I scripts/fetch_models.py [oq4e] [iq3s] [iq3xxs]   (no argument = oq4e only)
Do not run while a real-model benchmark is running: 70 GB of writes squeeze the page cache.
"""
import hashlib
import json
import os
import subprocess
import sys
import urllib.request
from pathlib import Path

HF = "https://huggingface.co"
LMS = Path.home() / ".lmstudio" / "models"
GGUF_DIR = LMS / "unsloth" / "Qwen4-35B-A3B-GGUF"
PART2 = GGUF_DIR / "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
PART2_SHA = "419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4"


def tree(repo):
    with urllib.request.urlopen(f"{HF}/api/models/{repo}/tree/main?recursive=true", timeout=30) as r:
        return [f for f in json.load(r) if f.get("type") == "file"]


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(repo, entry, dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    size, oid = entry.get("size", 0), (entry.get("lfs") or {}).get("oid")
    if dest.exists() and dest.stat().st_size == size and (not oid or sha256(dest) == oid):
        print(f"ok (already) {dest.name}")
        return
    url = f"{HF}/{repo}/resolve/main/{entry['path']}"
    subprocess.run(["curl", "-fL", "--retry", "5", "-C", "-", "-o", str(dest), url], check=True)
    if dest.stat().st_size != size:
        raise SystemExit(f"size mismatch: {dest}")
    if oid and sha256(dest) != oid:
        raise SystemExit(f"sha256 mismatch: {dest}")
    print(f"ok {dest.name} ({size / 1e9:.2f} GB)")


def mlx(repo, folder):
    for entry in tree(repo):
        fetch(repo, entry, LMS / folder / entry["path"])


def gguf(quant):
    repo = "unsloth/Qwen4-35B-A3B-GGUF"
    name = f"Qwen4-35B-A3B-{quant}-00001-of-00002.gguf"
    entry = next(f for f in tree(repo) if f["path"] == f"{quant}/{name}")
    fetch(repo, entry, GGUF_DIR / name)
    link = GGUF_DIR / f"Qwen4-35B-A3B-{quant}-00002-of-00002.gguf"
    if not link.exists():
        if sha256(PART2) != PART2_SHA:
            raise SystemExit("existing part 2 does not match the published checksum")
        os.link(PART2, link)  # hard link: same bytes, no extra disk space
    print(f"ready {quant}")


JOBS = {
    "oq4e": lambda: mlx("mlx-community/Qwen4-35B-A3B-oQ4e-mtp", "mlx-community/Qwen4-35B-A3B-oQ4e-mtp"),
    "iq3s": lambda: gguf("UD-IQ3_S"),
    "iq3xxs": lambda: gguf("UD-IQ3_XXS"),
}

if __name__ == "__main__":
    for job in sys.argv[1:] or ["oq4e"]:
        JOBS[job]()
