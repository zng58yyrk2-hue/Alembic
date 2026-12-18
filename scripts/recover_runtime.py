"""Clean up after a crashed run without starting a model.

Stops a llama-server that this project started under a now-dead owner (matched by recorded PID *and* port;
any other process is left alone) and reloads the LM Studio Qwen4 instance that owner had unloaded.
Refuses to act while another project process holds the GPU lock. Run from the repository root:

    python3 -I scripts/recover_runtime.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.backend.server_manager import LMStudioCoordinator  # noqa: E402


def main() -> int:
    try:
        reclaimed = LMStudioCoordinator().recover()
    except RuntimeError as exc:
        print(f"RECOVER FAILED: {exc}", flush=True)
        return 1
    print(f"RECOVERED: stopped orphaned server(s) {reclaimed or 'none'}; LM Studio restore verified", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
