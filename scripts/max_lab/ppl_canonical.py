"""Teacher-forced NLL of fixed reference texts on their canonical tokenization, per server config.

For each position the server decodes one token with a +100 logit bias on the reference token; with
post_sampling_probs=false the reported log-probability of that token comes from the raw logits, i.e. the
model's own probability of the reference token. cache_prompt makes each step process one new token.
Run from the repository root: python3 -I ppl_canonical.py OUT.json config...
"""
import http.client
import json
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from src.backend.server_manager import IsolatedLlamaServer, LMStudioCoordinator  # noqa: E402
from src.backend.watchdog import LiveResourceMonitor, SafetyWatchdog  # noqa: E402

ENGRAM = ROOT / "models/Qwen4-35B-A3B-engram-Q8_0.gguf_file"
CONFIGS = {
    "q8kv_iq4ple": dict(kv_type="q8_0", ple_path=None),
    "q8kv_q8ple": dict(kv_type="q8_0", ple_path=ENGRAM),
    "f16kv_iq4ple": dict(kv_type="f16", ple_path=None),
    "f16kv_q8ple": dict(kv_type="f16", ple_path=ENGRAM),
}
MAX_TOKENS_PER_TEXT = 700


def corpus():
    py_root = Path("/Library/Developer/CommandLineTools/Library/Frameworks/Python3.framework/Versions/3.9/lib/python3.9")
    return {"python_code": (py_root / "fractions.py").read_text()[2000:5200],
            "english_docstrings": (py_root / "textwrap.py").read_text()[200:2600],
            "chinese_prose": (ROOT / "docs/HOW_WE_BUILT_QWEN4_MAX.md").read_text()[600:1800],
            "math_reasoning": ("Let n be a positive integer. The sum of the first n odd numbers is 1 + 3 + ... + (2n - 1). "
             "Pair the first and last terms: 1 + (2n - 1) = 2n, and there are n/2 such pairs when n is even, "
             "giving n * n. When n is odd, the middle term is n and the remaining (n - 1)/2 pairs each sum to 2n, "
             "so the total is n + (n - 1) * n = n^2. Alternatively, by induction: the claim holds for n = 1, and "
             "if 1 + 3 + ... + (2k - 1) = k^2 then adding 2k + 1 gives k^2 + 2k + 1 = (k + 1)^2. A third proof "
             "arranges dots in a k by k square and adds an L-shaped border of 2k + 1 dots to obtain a square of "
             "side k + 1. Therefore the identity holds for every positive integer n.")}


def call(url, headers, path, payload):
    conn = http.client.HTTPConnection(url.hostname, url.port, timeout=300)
    conn.request("POST", path, body=json.dumps(payload), headers=headers)
    data = json.loads(conn.getresponse().read())
    conn.close()
    return data


def score(base_url, headers, text):
    url = urlparse(base_url)
    prefix = call(url, headers, "/tokenize", {"content": "Reference text follows.\n\n", "add_special": True})["tokens"]
    ref = call(url, headers, "/tokenize", {"content": text, "add_special": False})["tokens"][:MAX_TOKENS_PER_TEXT]
    total, mismatches = 0.0, 0
    for i, token in enumerate(ref):
        data = call(url, headers, "/completion", {
            "prompt": prefix + ref[:i], "n_predict": 1, "n_probs": 1, "post_sampling_probs": False,
            "logit_bias": [[token, 100.0]], "temperature": 0.0, "cache_prompt": True, "seed": 1})
        item = (data.get("completion_probabilities") or [{}])[0]
        if item.get("id") != token:
            mismatches += 1
            continue
        total -= item["logprob"]
    scored = len(ref) - mismatches
    return dict(tokens=len(ref), scored=scored, nll=round(total / max(1, scored), 5))


def main():
    out = Path(sys.argv[1])
    names = sys.argv[2:] or list(CONFIGS)
    results = json.loads(out.read_text()) if out.exists() else {}
    texts = corpus()
    with LMStudioCoordinator() as coord:
        wd = SafetyWatchdog(min_free_pct=8, max_swap_used_mib=4096.0, max_swap_delta_mib=3072.0)
        for name in names:
            try:
                with IsolatedLlamaServer(ctx_size=8192, parallel=1, no_mmproj=True, cpu_ple=True, lazy_mode="on",
                                         kv_unified=True, ctx_checkpoints=8, watchdog=wd, gpu_lock=coord.gpu_lock,
                                         log_path=out.parent / f"ppl2_{name}.log", **CONFIGS[name]) as srv:
                    with LiveResourceMonitor(wd, srv.proc.pid, interval_s=3.0):
                        res = {}
                        for key, text in texts.items():
                            started = time.monotonic()
                            res[key] = score(srv.base_url, srv.headers, text)
                            res[key]["seconds"] = round(time.monotonic() - started, 1)
                            print(name, key, res[key], flush=True)
            except Exception as exc:  # recorded per config
                res = dict(error=f"{type(exc).__name__}: {exc}")
            results[name] = res
            out.write_text(json.dumps(results, indent=1))
            time.sleep(4)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
